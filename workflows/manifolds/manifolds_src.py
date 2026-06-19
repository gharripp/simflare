#!/usr/bin/env python3
"""Compute driver for the src-based X-point manifold engine.

Thin orchestration over the refactored modules:
  analysis.manifold_monodromy  (classify the X-point),
  analysis.manifold_tracing    (grow legs + interior + cross-sections + fixed pts),
  analysis.manifold_io         (grouped run-dir layout).

Writes grouped subfolders under --out (default: the JSON's parent dir) and reads
the MANIFOLD_* env knobs. MPI: compute_fieldlines distributes seeds; rank 0 writes.

Archive layouts handled:
  * modern 5-element  [boozers, iotaGs, axes, xpoints, sdf]  (axes/xpoints are
    PeriodicFieldLine, vessel SDF present);
  * older   4-element [boozers, iotaGs, axes, xpoints]       (no SDF; axes/xpoints
    are bare CurveRZFourier) — bundles several configs, select with --index.

Vessel (for the plot's wall outline): --vessel
  auto (default)  use the JSON SDF if present, else no wall (no error);
  json            force the JSON SDF (warns + skips if absent);
  none            no wall;
  <stem>          data/boundries/<stem>_vessel.kisslinger;
  <path>          a Kisslinger wall file (R/Z in --vessel-units, default cm).

Usage:
    python workflows/manifolds/manifolds_src.py <design.json> \\
        [--index 0] [--vessel extended|/path/to/wall.kisslinger] [--out DIR]
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
from simsopt._core import load
from simsopt.util import proc0_print, comm_world

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
DATA_DIR = os.path.join(os.path.dirname(REPO_ROOT), 'data')
sys.path.insert(0, os.path.join(REPO_ROOT, 'src'))

from analysis.manifold_io import ManifoldPaths
from analysis.manifold_monodromy import (classify_xpoint, fit_xpoint_curve,
                                          print_fixed_point_info)
from analysis.manifold_tracing import (build_surface_classifier, write_meta,
                                        surface_cross_sections, extract_vessel_cross_sections,
                                        write_vessel_cross_from_file,
                                        save_fixed_points, trace_manifolds, trace_interior)

# ── args ──────────────────────────────────────────────────────────────────────
ap = argparse.ArgumentParser(description=__doc__,
                             formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("data_file", help="path to the design json (4- or 5-element archive)")
ap.add_argument("--parabolic-tol", type=float, default=0.1,
                help="parabolic classification tolerance, RELATIVE in percent (default 0.1)")
ap.add_argument("--out", default=None, help="run dir (default: the JSON's parent dir)")
ap.add_argument("--index", type=int, default=0,
                help="which bundled config to use for multi-config archives (default 0)")
ap.add_argument("--vessel", default="auto",
                help="auto | json | none | <boundary-stem> | <path-to-kisslinger> (default auto)")
ap.add_argument("--vessel-units", default="cm", choices=("cm", "m"),
                help="units of an external --vessel file (default cm, the Kisslinger convention)")
args = ap.parse_args()
CLASSIFY_TOL = 2.0 * args.parabolic_tol / 100.0

# ── tuning knobs (env-overridable; same defaults as the vendored engine) ─────
BUDGET          = int(os.environ.get("MANIFOLD_BUDGET", 6))
TARGET_LEN      = float(os.environ.get("MANIFOLD_TARGET_LEN", 0.5))
MAX_GENERATIONS = int(os.environ.get("MANIFOLD_MAX_GENERATIONS", 100))
TMAX_FL         = float(os.environ.get("MANIFOLD_TMAX_FL", 2e5))
NSEEDS          = int(os.environ.get("MANIFOLD_NSEEDS", 30))
NSEEDS_HYPER    = int(os.environ.get("MANIFOLD_NSEEDS_HYPER", NSEEDS))

p = Path(args.data_file)
out = Path(args.out) if args.out else p.parent
paths = ManifoldPaths(out).ensure()

# ── load archive (4- or 5-element) ────────────────────────────────────────────
dat = load(p)
boozer_surfaces, iota_Gs, axes, xpoints = dat[0], dat[1], dat[2], dat[3]
sdf = dat[4] if len(dat) >= 5 else None       # older 4-element archives carry no SDF
idx = args.index
boozer_surface = boozer_surfaces[idx]
axis_obj, xpoint_obj = axes[idx], xpoints[idx]
# Normalize to a curve regardless of wrapper: modern PeriodicFieldLine has .curve;
# older archives store a bare CurveRZFourier directly.
axis_curve = axis_obj.curve if hasattr(axis_obj, 'curve') else axis_obj
xp_curve   = xpoint_obj.curve if hasattr(xpoint_obj, 'curve') else xpoint_obj
nfp = int(xp_curve.nfp)

# DN (stellsym) -> half period [0, 0.25]; SN -> full period [0, 0.5]. NPHI fixed
# at 9 (3x3 plot grid). is_sn drops the (wrong) Z-mirror bottom X-point.
PHI_MAX = 0.25 if boozer_surface.surface.stellsym else 0.5
NPHI = 9
PHIS = np.linspace(0, PHI_MAX, NPHI)
# Andrew's fix: the seeds sit exactly on phi=0, so recording a Poincare plane at
# *exactly* phi=0 makes each seed's first hit coincide with the seed itself,
# corrupting the per-return s-parameter / re-seeding bookkeeping in grow_manifold.
# Nudge plane 0 off the seed plane (1e-10 still prints as phi/2pi=0.0000).
PHIS[0] = PHIS[0] + 1e-10
PHIS_RAD = PHIS * 2 * np.pi
is_sn = not boozer_surface.surface.stellsym

# ── classify the X-point ──────────────────────────────────────────────────────
xpoint_RZ = fit_xpoint_curve(xp_curve, order=16, nfp=nfp, stellsym=False)
res = classify_xpoint(xpoint_RZ, boozer_surface.biotsavart, tol=CLASSIFY_TOL)

g0 = xp_curve.gamma()[0]
field = boozer_surface.biotsavart


def _write_vessel():
    """Dispatch the --vessel choice to the right cross-section writer (rank 0)."""
    v = args.vessel
    if v == 'none':
        proc0_print("  vessel: none (no wall outline)")
        return
    if v == 'json':
        if sdf is None:
            proc0_print("  --vessel json but archive has no SDF; skipping wall")
        else:
            extract_vessel_cross_sections(sdf, PHIS, paths)
        return
    if v == 'auto':
        if sdf is not None:
            extract_vessel_cross_sections(sdf, PHIS, paths)
        else:
            proc0_print("  no SDF in archive; pass --vessel <path|stem> for a wall. Skipping.")
        return
    # explicit path or named boundary stem
    if os.path.isfile(v):
        vf = v
    else:
        vf = os.path.join(DATA_DIR, 'boundries', f'{v}_vessel.kisslinger')
        if not os.path.isfile(vf):
            raise FileNotFoundError(
                f"--vessel '{v}' is neither a file nor data/boundries/{v}_vessel.kisslinger")
    proc0_print(f"  vessel from {vf} (units={args.vessel_units})")
    write_vessel_cross_from_file(vf, args.vessel_units, PHIS, paths)


# ── rank-0 metadata + geometry ────────────────────────────────────────────────
if comm_world is None or comm_world.rank == 0:
    print_fixed_point_info("X-point", res)
    write_meta(res, PHIS, g0, paths)
    surface_cross_sections(boozer_surface.surface, PHIS, paths)
    _write_vessel()
    save_fixed_points(axis_curve, xp_curve, PHIS, is_sn, paths)

proc0_print("running the integration now...")
surface_classifier = build_surface_classifier(boozer_surface, axis_curve)

# ── tracing (all ranks; compute_fieldlines distributes seeds) ────────────────
trace_manifolds(field, g0, res, nfp=nfp, phis_rad=PHIS_RAD, nphi=NPHI,
                is_sn=is_sn, paths=paths, nseeds=NSEEDS, nseeds_hyper=NSEEDS_HYPER,
                budget=BUDGET, target_len=TARGET_LEN, max_generations=MAX_GENERATIONS,
                tmax_fl=TMAX_FL)
trace_interior(field, axis_curve.gamma()[0], g0, phis_rad=PHIS_RAD, nphi=NPHI,
               surface_classifier=surface_classifier, paths=paths, tmax_fl=TMAX_FL)

proc0_print(f"Done. Outputs in {out}")
