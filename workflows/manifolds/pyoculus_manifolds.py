#!/usr/bin/env python3
"""Flux surfaces + X-point manifold legs over the half period, as a 3x3 grid.

Works straight from the ``BiotSavart`` field in a simsopt design JSON (no HINT /
mgrid) using pyoculus + simsopt.  For ``--n_phi`` toroidal planes spanning the
half field period it:

  1. traces flux-surface field lines (simsopt ``compute_fieldlines``) along three
     seed lines — axis -> X-point (interior), axis -> origin (core), and X-point
     -> beyond (separatrix / SOL band, ``--r_extend``) — recording punctures at
     every plane;
  2. grows the stable/unstable manifold legs of the upper & lower X-points with
     pyoculus (``FixedPoint`` + ``Manifold``);
  3. saves the data into per-kind subfolders and assembles a square grid with
     identical axes and vessel + LCFS overlaid.

Layout under the run dir (default ``runs/manifolds/<config>/``):
    manifolds_3x3.png / .pdf        ← plots at the top level
    flux_punctures/flux_punctures_<i>.txt
    manifold_top/manifold_top_<±>_<stable|unstable>_<i>.txt
    manifold_bot/manifold_bot_<±>_<stable|unstable>_<i>.txt

Example:
    python workflows/manifolds/manifolds_3x3.py \\
        --json /data/common/raffael.wendlinger/data/pf_star_flake/design_tmp.json \\
        --vessel json --n_phi 9 --n_surf 12 --r_extend 1.6
"""

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
DATA_DIR = os.path.join(os.path.dirname(REPO_ROOT), 'data')

p = argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--json', required=True, help='simsopt design JSON (magnetic field + X-points)')
p.add_argument('--vessel', default='extended',
               help="vessel boundary stem, or 'json' for the design SDF (default: extended)")
p.add_argument('--outdir', default=None,
               help='output dir (default: <repo>/runs/manifolds/<config>, config from the JSON folder)')
p.add_argument('--n_phi', type=int, default=9, help='toroidal planes / subplots (default 9)')
p.add_argument('--n_surf', type=int, default=40, help='flux-surface field lines per seed line (default 40)')
p.add_argument('--r_extend', type=float, default=2.0,
               help='outer seed reach as a multiple of the axis->X-point distance, to map '
                    'the separatrix / SOL band (1.0 = stop at the X-point; default 2.0)')
p.add_argument('--tmax', type=float, default=2e4, help='max field-line tracing length (default 2e4)')
p.add_argument('--ftol', type=float, default=1e-9, help='field-line integration tolerance (default 1e-9)')
p.add_argument('--eps', type=float, default=1e-3, help='manifold linear-regime epsilon (default 1e-3)')
p.add_argument('--nint', type=int, default=12, help='manifold map iterations — leg length/lobes (default 12)')
p.add_argument('--neps', type=int, default=200, help='manifold points in the seed segment — detail (default 200)')
p.add_argument('--manifold_step', type=float, default=None,
               help='break manifold curves at jumps larger than this [m] (default: auto ~8%% of span)')
p.add_argument('--no_inward', action='store_true', help='skip the axis->origin (core) seed line')
p.add_argument('--no_outer', action='store_true', help='skip the X-point->beyond (SOL) seed line')
args = p.parse_args()

config = os.path.basename(os.path.dirname(os.path.abspath(args.json))) or 'design'
outdir = os.path.abspath(args.outdir or
                         os.path.join(REPO_ROOT, 'runs', 'manifolds', config))
flux_dir = os.path.join(outdir, 'flux_punctures')
os.makedirs(flux_dir, exist_ok=True)

sys.path.insert(0, os.path.join(REPO_ROOT, 'src'))
from preprocessing.simsopt_io import load_design
from preprocessing.flare_model import resolve_vessel_file, lcfs_rz_closed
from preprocessing.kisslinger import rzslice_symmetric
from analysis.manifolds import (axis_and_xpoint_curves, curve_rz_at_phi,
                                 half_period_planes, trace_flux_surfaces,
                                 compute_manifold_legs)
from plotting.manifolds import plot_manifold_grid
from moose.geometry.surfaces.torosurf import Torosurf

# ── load design ──────────────────────────────────────────────────────────────
design = load_design(args.json)
bs, surf, nfp = design.bs, design.surf, design.nfp
axis_curve, xpoint_curve = axis_and_xpoint_curves(design.raw)
print(f'  config={config}  nfp={nfp}')

phis = half_period_planes(nfp, args.n_phi)            # turns
section_phis_deg = [float(a * 360.0) for a in phis]

# launch-plane (phi0) geometry: axis and X-point, and the extended SOL endpoint
arz0, _ = curve_rz_at_phi(axis_curve, phis[0])
xrz0, _ = curve_rz_at_phi(xpoint_curve, phis[0])
ext_rz = arz0 + args.r_extend * (xrz0 - arz0)         # beyond the X-point

# ── flux surfaces: interior + core + SOL band ────────────────────────────────
print('  tracing flux surfaces (axis -> X-point) ...')
punctures = trace_flux_surfaces(bs, axis_curve, surf, phis, target_rz=xrz0,
                                n_surf=args.n_surf, tmax=args.tmax, tol=args.ftol)
if not args.no_inward:
    print('  tracing flux surfaces (axis -> origin) ...')
    core = trace_flux_surfaces(bs, axis_curve, surf, phis, target_rz=None,
                               n_surf=args.n_surf, tmax=args.tmax, tol=args.ftol)
    punctures = [np.vstack([a, b]) for a, b in zip(punctures, core)]
if not args.no_outer and args.r_extend > 1.0:
    print(f'  tracing flux surfaces (X-point -> {args.r_extend}x, SOL band) ...')
    sol = trace_flux_surfaces(bs, axis_curve, surf, phis, start_rz=xrz0, target_rz=ext_rz,
                              n_surf=args.n_surf, tmax=args.tmax, tol=args.ftol)
    punctures = [np.vstack([a, b]) for a, b in zip(punctures, sol)]

for i, pts in enumerate(punctures):
    np.savetxt(os.path.join(flux_dir, f'flux_punctures_{i}.txt'), pts,
               header='R[m] Z[m]', comments='')

# ── manifold legs per plane (saved under manifold_<top|bot>/) ────────────────
manifolds = []
fixed_points = []
for i, alpha in enumerate(phis):
    arz, ok_a = curve_rz_at_phi(axis_curve, alpha)
    xtop, ok_t = curve_rz_at_phi(xpoint_curve, alpha)
    xbot, ok_b = curve_rz_at_phi(xpoint_curve, -alpha)
    if not ok_a:
        print(f'  [plane {i}] axis geometry failed — skipping manifolds')
        manifolds.append({}); fixed_points.append({}); continue
    xpoint_rzs = {}
    if ok_t:
        xpoint_rzs['top'] = xtop
    if ok_b:
        xpoint_rzs['bot'] = np.array([xbot[0], -xbot[1]])   # lower X-point by stell-sym
    print(f'  [plane {i}] φ={section_phis_deg[i]:.1f}°  manifolds for {list(xpoint_rzs)} ...')
    pm = compute_manifold_legs(bs, nfp, alpha, arz, xpoint_rzs,
                               eps=args.eps, nint=args.nint, neps=args.neps)
    for leg_label, leg in pm.legs.items():
        xlabel = leg_label.split('_')[0]                    # 'top' / 'bot'
        sub = os.path.join(outdir, f'manifold_{xlabel}')
        os.makedirs(sub, exist_ok=True)
        np.savetxt(os.path.join(sub, f'manifold_{leg_label}_{i}.txt'), leg,
                   header='R[m] Z[m]', comments='')
    manifolds.append(pm.legs)
    fixed_points.append(pm.fixed_points)

# ── overlays + plot (plots stay at the top level) ────────────────────────────
ks_path, units, label = resolve_vessel_file(design, args.vessel, DATA_DIR, outdir)
wall_ts = Torosurf.loadtxt(str(ks_path), units=units)
vessel_contours = [rzslice_symmetric(wall_ts, phi, units='m') for phi in section_phis_deg]
lcfs_contours = [lcfs_rz_closed(surf, phi) for phi in section_phis_deg]

plot_manifold_grid(
    punctures, manifolds, section_phis=section_phis_deg,
    vessel_contours=vessel_contours, lcfs_contours=lcfs_contours,
    fixed_points=fixed_points, stepsize_limit=args.manifold_step,
    title=f'Flux surfaces + manifolds — {os.path.basename(args.json)}  (vessel: {label})',
    out_path=os.path.join(outdir, 'manifolds_3x3.png'))

print(f'Done. Outputs in {outdir}')
