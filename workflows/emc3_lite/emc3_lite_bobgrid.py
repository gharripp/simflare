#!/usr/bin/env python3
"""
External field-aligned ("Bob") grid pipeline for EMC3-Lite, generalized to my designs.

Why: EMC3-Lite's internal basemesh+MESH covers only a thin flux-surface band plus
a x1000 wall extrapolation; in strongly shaped configs the manifold lobes fall
outside / get culled, and DEPO particles die at every toroidal BC crossing
(reflection planes, zone interfaces, periodic seam) - 60-99% "mapping loss".
Bob's constructor (ext/emc3_bobshelp/starlite_for_georg/mesh3d_constructor.py)
instead builds a vessel-filling grid (inner traced flux surface -> outer = wall
scaled past the PFCs) in center-seeded zones of short tracing; STAR-Lite-class
configs get ~0.015% mapping loss this way.

Adapted from Georg Harrer's threex_bobgrid.py:
  * paths repointed to my vendored tree (ext/emc3_bobshelp) and my symfix-patched
    binary (ext/emc3_lite/JOB/emc3_lite);
  * JSON-driven, like the other workflows: the launcher
    (workflows/emc3_lite/sbatch/bobgrid.sh) generates the .gou + vessel from a design
    JSON and passes --json/--gou/--vessel here; nfp/stellsym are read from the JSON.
    (An optional named --config preset still fills these from CONFIGS for parity runs.)
  * nfp / field period / zone geometry derived from nfp+stellsym (half vs full period).

Stages (run via --stage, default all):
  probe : R-scan field-line traces at phi=0 to pick the inner-surface seed R0
          (outermost radius that survives --probe-fp field periods bounded).
  mesh  : run Bob's generate_mesh_starlite with the field + vessel
          -> GRID_3D.txt + Existing_Flux_tubes.txt in the run dir.
  run   : EMC3-Lite TARG + DEPO (deposition) on the external grid, then CONNECTION
          at n_phi angles for connection length (no basemesh/MESH).
After run/all the pipeline auto-produces, like the normal EMC3-Lite run:
  OUTPUT/lc_3x3.pdf       — connection length 3x3 (emc3_lite_lc_3x3.py; --no-lc)
  OUTPUT/heatflux_*.pdf   — power deposition map + profiles (emc3_lite_plot_heatflux.py)
  OUTPUT/mesh_3x3.pdf     — flux-tube mesh 3x3 (emc3_lite_mesh_3x3.py)
  (probe also writes probe_seed_scan.png).  Disable plots with --no-plot.

Typically launched via:  JSON=/data/.../design.json bash sbatch/bobgrid.sh

Uses Bob's code verbatim: mesh3d_constructor.py is imported and only initialise()
is replaced (single .gou, current 1.0).
"""

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# workflows/emc3_lite/<this> -> repo root is two levels up
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.dirname(os.path.dirname(SCRIPT_DIR))

# Vendored Bob grid library (bingo f2py tracer + py_codes_shared + constructor).
BOBSHELP = os.path.join(REPO_ROOT, 'ext', 'emc3_bobshelp')
sys.path.insert(0, os.path.join(BOBSHELP, 'bingo'))
sys.path.insert(0, os.path.join(BOBSHELP, 'PROCESS', 'py_codes_shared'))
sys.path.insert(0, os.path.join(BOBSHELP, 'starlite_for_georg'))

# My symfix-patched EMC3-Lite binary (TARG + DEPO on the external grid).
EMC3_BIN = os.path.join(REPO_ROOT, 'ext', 'emc3_lite', 'JOB', 'emc3_lite')

RUNS = os.path.join(REPO_ROOT, 'runs', 'emc3_lite')


def _r(*p):
    return os.path.join(RUNS, *p)


# ── per-design config ────────────────────────────────────────────────────────
# Each entry supplies the field (.gou) + vessel (.kisslinger) and the geometry
# needed to seed the constructor. Defaults (DEFAULTS below) fill anything a
# config omits; any field can still be overridden on the command line.
#
#   json         : design JSON — nfp + stellsym are read from it (config/CLI override)
#   nfp          : field periods (DEG_PER_FP = 360/nfp)
#   stellsym     : stellarator symmetry. True  -> mesh the HALF field period
#                  [0, 180/nfp] with reflecting end planes (BC -3); False -> mesh
#                  the FULL field period [0, 360/nfp] with periodic seam (BC 3)
#   probe_rmin/  : phi=0,Z=0 seed-R scan window [cm]; must bracket the outermost
#   probe_rmax     surviving flux surface (just inside the separatrix)
#   fp_rmin0/    : FixedPointAnalysis R-scan lower bounds at phi=0 / half-period
#   fp_rmin36      [cm] (wide is fine; must contain the magnetic axis)
#
# nfp/stellsym precedence: CLI (--nfp/--stellsym) > JSON > explicit config field >
# DEFAULTS. Set `json` so the symmetry tracks the design file (the bowtie-type
# designs are stellsym=False); explicit nfp/stellsym are the fallback when no JSON
# is on disk. The 3X_points entry points at Georg's data for parity only.
CONFIGS = {
    'designA': dict(
        gou=_r('emc3_lite_designA', 'VAC_FIELDS', 'designA.gou'),
        vessel=_r('emc3_lite_designA', 'WALL_DIV', 'vessel.kisslinger'),
        nfp=2, stellsym=True, probe_rmin=49.0, probe_rmax=58.0,
        fp_rmin0=30, fp_rmin36=40),
    'designA_extended': dict(
        gou=_r('orginal_designA_scaled_extended', 'VAC_FIELDS',
               'designA_after_scaled.gou'),
        vessel=_r('orginal_designA_scaled_extended', 'WALL_DIV',
                  'vessel.kisslinger'),
        json=_r('orginal_designA_scaled_extended', 'designA_after_scaled.json'),
        nfp=2, stellsym=True, probe_rmin=49.0, probe_rmax=58.0,
        fp_rmin0=30, fp_rmin36=40),
    'designA_origami': dict(
        gou=_r('orginal_designA_scaled_origami', 'VAC_FIELDS',
               'designA_after_scaled.gou'),
        vessel=_r('orginal_designA_scaled_origami', 'WALL_DIV',
                  'vessel.kisslinger'),
        json=_r('orginal_designA_scaled_origami', 'designA_after_scaled.json'),
        nfp=2, stellsym=True, probe_rmin=49.0, probe_rmax=58.0,
        fp_rmin0=30, fp_rmin36=40),
    'jellyfish': dict(
        gou=_r('jellyfish', 'VAC_FIELDS', 'singular.gou'),
        vessel=_r('jellyfish', 'WALL_DIV', 'vessel.kisslinger'),
        json=_r('jellyfish', 'singular.json'),
        nfp=2, stellsym=True, probe_rmin=45.0, probe_rmax=60.0,
        fp_rmin0=30, fp_rmin36=40),
    'singular': dict(
        gou=_r('singular', 'VAC_FIELDS', 'singular.gou'),
        vessel=_r('singular', 'WALL_DIV', 'vessel.kisslinger'),
        nfp=2, stellsym=True, probe_rmin=45.0, probe_rmax=60.0,
        fp_rmin0=30, fp_rmin36=40),
    'pf_star_flake': dict(
        gou=_r('pf_star_flake', 'VAC_FIELDS', 'design_tmp.gou'),
        vessel=_r('pf_star_flake', 'WALL_DIV', 'vessel.kisslinger'),
        json=_r('pf_star_flake', 'design_tmp.json'),
        nfp=2, stellsym=True, probe_rmin=45.0, probe_rmax=60.0,
        fp_rmin0=30, fp_rmin36=40),
    # Parity reference: Georg's 3X_points data (read-only, not vendored here).
    '3X_points': dict(
        gou=('/data/common/georg.harrer/simflare_main/runs/emc3_lite/'
             '3X_points_half3zone/VAC_FIELDS/design_opt_final.gou'),
        vessel=('/data/common/georg.harrer/simflare_main/runs/emc3_lite/'
                '3X_points_half3zone/vessel_from_json.kisslinger'),
        nfp=2, stellsym=True, probe_rmin=52.5, probe_rmax=58.5,
        fp_rmin0=30, fp_rmin36=40),
}

# Generic defaults for the JSON-driven path (no preset). The probe window is wide
# so the scan brackets most compact-stellarator outer surfaces; narrow it with
# --probe-rmin/--probe-rmax (or PROBE_RMIN/PROBE_RMAX in the launcher) per design.
DEFAULTS = dict(nfp=2, stellsym=True, probe_rmin=45.0, probe_rmax=62.0,
                fp_rmin0=30, fp_rmin36=40, fp_nr=51, fp_dr=1)


def read_nfp_stellsym(json_path):
    """Read (nfp, stellsym) from a simsopt design JSON (first occurrence of each).

    The JSON is a serialized simsopt graph; nfp/stellsym appear on the surface
    objects and are consistent across the file, so the first match is enough.
    Returns (None, None) components that are absent.
    """
    txt = open(json_path).read()
    m_nfp = re.search(r'"nfp"\s*:\s*(\d+)', txt)
    m_sym = re.search(r'"stellsym"\s*:\s*(true|false)', txt)
    nfp = int(m_nfp.group(1)) if m_nfp else None
    sym = (m_sym.group(1) == 'true') if m_sym else None
    return nfp, sym


def zone_geometry(span_deg, half=15.0):
    """Field-aligned zone seeds / bounds / one-sided trace tiling [0, span_deg].

    Tiles the toroidal mesh span with `half`-deg edge half-zones and 2*half-deg
    interior zones — Bob's nfp=2 stellsym layout (span 90 -> seeds 0,30,60,90;
    bounds 0,15,45,75,90; trace 15) generalized to any span. Used for both:
      * stellsym  -> span = 180/nfp (half field period)
      * !stellsym -> span = 360/nfp (full field period)
    Keeps the one-sided trace fixed at `half` deg regardless of span (more zones
    for a longer span). Requires span_deg to be a multiple of 2*half; otherwise
    falls back to a 4-zone equal split. Integer-degree spans (the constructor
    records a plane every 1 deg). Override via --zone-*/--trace-deg.
    """
    fmt = lambda xs: ','.join(f'{x:g}' for x in xs)
    if span_deg >= 2 * half and abs(span_deg % (2 * half)) < 1e-6:
        n = int(round(span_deg / (2 * half)))            # # of 2*half-wide cells
        seeds  = [2 * half * i for i in range(n + 1)]    # 0, 2h, 4h, ..., span
        bounds = [0.0] + [half + 2 * half * i for i in range(n)] + [span_deg]
        return fmt(seeds), fmt(bounds), float(half)      # 0, h, 3h, ..., span-h, span
    # fallback: 4-zone equal split, trace = span/6
    h = span_deg
    seeds  = [0.0, h / 3.0, 2.0 * h / 3.0, h]
    bounds = [0.0, h / 6.0, h / 2.0, 5.0 * h / 6.0, h]
    return fmt(seeds), fmt(bounds), h / 6.0


# ── argument parsing ─────────────────────────────────────────────────────────
p = argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--config', default=None, choices=sorted(CONFIGS),
               help='OPTIONAL named preset (see CONFIGS). Normally omitted: the '
                    'launcher drives this JSON-first via --json/--gou/--vessel.')
p.add_argument('--stage', default='all', choices=['probe', 'mesh', 'run', 'all'])
p.add_argument('--no-plot', dest='plot', action='store_false', default=True,
               help='skip the automatic mesh-3x3 + heat-flux plots at the end')
p.add_argument('--hf-downsample', type=int, default=10, dest='hf_downsample',
               help='heat-flux plot downsampling factor (default 10)')
p.add_argument('--no-lc', dest='lc', action='store_false', default=True,
               help='skip the connection-length (CONNECTION) compute + 3x3 plot')
p.add_argument('--n-phi', type=int, default=9, dest='n_phi',
               help='phi slices for the connection-length / mesh 3x3 plots (default 9)')
p.add_argument('--gou', default=None, help='Gourdon .gou field file (from the JSON prep)')
p.add_argument('--vessel', default=None, help='vessel.kisslinger wall file')
p.add_argument('--run-dir', default=None, dest='run_dir',
               help='default: runs/emc3_lite/<config>_bobgrid')
p.add_argument('--emc3-bin', default=EMC3_BIN, dest='emc3_bin')
p.add_argument('--json', default=None,
               help='design JSON to read nfp/stellsym from (overrides config json)')
p.add_argument('--nfp', type=int, default=None, help='override config/JSON nfp')
p.add_argument('--stellsym', dest='stellsym', action='store_true', default=None,
               help='force stellarator symmetry -> mesh the half field period')
p.add_argument('--no-stellsym', dest='stellsym', action='store_false',
               help='force NO stellarator symmetry -> mesh the full field period')
p.add_argument('--r0', type=float, default=None,
               help='inner-surface seed R [cm] at phi=0, Z=0 (default: probe result)')
p.add_argument('--probe-rmax', type=float, default=None)
p.add_argument('--probe-rmin', type=float, default=None)
p.add_argument('--probe-dr', type=float, default=0.5)
p.add_argument('--probe-fp', type=int, default=200,
               help='field periods a candidate seed line must survive')
p.add_argument('--nrad', type=int, default=61)
p.add_argument('--npol', type=int, default=500)
p.add_argument('--zone-seeds', default=None, dest='zone_seeds',
               help='comma list of zone seed planes [deg] (default: from nfp)')
p.add_argument('--zone-bounds', default=None, dest='zone_bounds',
               help='comma list of zone boundaries [deg], one more entry than '
                    'seeds; each seed must be a bound or the exact center of '
                    'its zone, and every one-sided trace span must equal '
                    '--trace-deg (integer degrees: the constructor records '
                    'planes every 1 deg)')
p.add_argument('--trace-deg', type=float, default=None, dest='trace_deg',
               help='one-sided field-line trace span per zone [deg] (default: from nfp)')
p.add_argument('--target-res', type=int, default=6, dest='target_res',
               help='TARG subdivisions per kisslinger cell (pol=tor; cells '
                    'where the wall-intersection search fails are flagged '
                    'inaccessible -> "para leakage" deaths, so finer helps)')
p.add_argument('--wall-scale', type=float, default=2.0,
               help='outer grid boundary = inner + scale*(wall - inner)')
p.add_argument('--psol', type=float, default=1.0e6)
p.add_argument('--ne', type=float, default=1.0e13)
p.add_argument('--te', type=float, default=100.0)
p.add_argument('--chi', type=float, default=3.0e4)
p.add_argument('--nparticles', type=int, default=100000)
p.add_argument('--max-steps', type=int, default=1000000, dest='max_steps')
args = p.parse_args()

# ── resolve inputs (CLI > preset/JSON > DEFAULTS) ────────────────────────────
# Primary path is JSON-driven: the launcher generates the .gou + vessel from the
# design JSON and passes --json/--gou/--vessel here. A named --config preset is
# an optional convenience that fills the same fields from CONFIGS.
if args.config:
    CFG = {**DEFAULTS, **CONFIGS[args.config]}
    LABEL = args.config
else:
    CFG = dict(DEFAULTS)
    LABEL = (os.path.splitext(os.path.basename(args.json))[0] if args.json
             else os.path.basename(args.run_dir.rstrip('/')) if args.run_dir
             else 'bobgrid')

if args.gou is None:        args.gou        = CFG.get('gou')
if args.vessel is None:     args.vessel     = CFG.get('vessel')
if args.probe_rmin is None: args.probe_rmin = CFG['probe_rmin']
if args.probe_rmax is None: args.probe_rmax = CFG['probe_rmax']
if args.run_dir is None:    args.run_dir    = _r(f'{LABEL}_bobgrid')
if not args.gou or not args.vessel:
    p.error('need --gou and --vessel (the launcher generates them from the JSON), '
            'or a named --config preset')

# nfp / stellsym precedence: CLI > JSON > config/DEFAULTS. The mesh phi span and
# the toroidal end-BCs both follow stellsym (see zone_geometry / stage_mesh).
json_path = args.json or CFG.get('json')
json_nfp = json_sym = None
if json_path and os.path.exists(json_path):
    json_nfp, json_sym = read_nfp_stellsym(json_path)
    print(f'read nfp/stellsym from {json_path}: nfp={json_nfp} stellsym={json_sym}')
elif json_path:
    print(f'WARNING: config json not found ({json_path}); using config/CLI values')

if args.nfp is None:
    args.nfp = json_nfp if json_nfp is not None else CFG['nfp']
if args.stellsym is None:
    args.stellsym = json_sym if json_sym is not None else CFG['stellsym']

NFP         = args.nfp
STELLSYM    = args.stellsym
DEG_PER_FP  = 360.0 / NFP            # one field period in degrees
HALF_PERIOD = DEG_PER_FP / 2.0       # stellarator-symmetric half period
# Mesh span: half the field period if stellarator-symmetric (EMC3 reflects it),
# else the full field period (EMC3 wraps it periodically).
MESH_SPAN   = HALF_PERIOD if STELLSYM else DEG_PER_FP

_seeds, _bounds, _trace = zone_geometry(MESH_SPAN)
if args.zone_seeds is None:  args.zone_seeds  = _seeds
if args.zone_bounds is None: args.zone_bounds = _bounds
if args.trace_deg is None:   args.trace_deg   = _trace

RUN_DIR = os.path.abspath(args.run_dir)
os.makedirs(RUN_DIR, exist_ok=True)
# stages chdir into RUN_DIR - relative input paths must be resolved first
args.gou      = os.path.abspath(args.gou)
args.vessel   = os.path.abspath(args.vessel)
args.emc3_bin = os.path.abspath(args.emc3_bin)
PROBE_JSON = os.path.join(RUN_DIR, 'probe_result.json')

print(f'design={LABEL}  nfp={NFP}  stellsym={STELLSYM}  '
      f'field_period={DEG_PER_FP:g} deg  mesh_span=[0,{MESH_SPAN:g}] deg')
print(f'  zones  : seeds={args.zone_seeds}  bounds={args.zone_bounds}  '
      f'trace={args.trace_deg:g} deg')
print(f'  gou    = {args.gou}')
print(f'  vessel = {args.vessel}')
print(f'  bin    = {args.emc3_bin}')
print(f'  run    = {RUN_DIR}')

from emc3lite_interface import init_bfield, terminate_magnetic_field
from utils_f2py import run_fltrace_single_point
from FixedPointAnalysis_f2py import FixedPointAnalysis
from KisslingerFile import KisslingerFile

DPHI = 0.1          # tracer step [deg] - Bob's value inside generate_mesh_starlite


def field_init():
    init_bfield([args.gou], [1.0])


def make_fp_analysis(coil_currents, dphi=0.2):
    """Drop-in replacement for mesh3d_constructor.initialise: same
    FixedPointAnalysis parameters as Bob's STAR-Lite but driven by the config
    (nfp, phi-planes at 0 and the half period, R-scan windows that bracket the
    magnetic axis) with the single config .gou."""
    field_init()
    fp = FixedPointAnalysis(coil_currents, [],
                            phi0=0, NR_phi0=CFG['fp_nr'],
                            Rmin_phi0=CFG['fp_rmin0'], dR_phi0=CFG['fp_dr'],
                            phi36=HALF_PERIOD, NR_phi36=CFG['fp_nr'],
                            Rmin_phi36=CFG['fp_rmin36'], dR_phi36=CFG['fp_dr'],
                            nfp_max=NFP, nfp=NFP,
                            nR_sample=10, unique_disp_tol=0.1,
                            dphi=dphi, get_manifolds=False,
                            ntrack_record=5 * 15)
    fp.update_bfield()
    fp.init_phi36()
    fp.find_ma_phi36()
    return fp


# ---------------------------------------------------------------- probe ----
def stage_probe():
    print(f'\n=== PROBE: scan seed R0 in [{args.probe_rmin}, {args.probe_rmax}] '
          f'cm, must survive {args.probe_fp} field periods ===')
    field_init()
    nsteps_per_fp = int(round(DEG_PER_FP / DPHI))
    nsteps = nsteps_per_fp * args.probe_fp
    write_every = int(round(HALF_PERIOD / DPHI))   # record at every half-period plane

    candidates = np.arange(args.probe_rmax, args.probe_rmin - 1e-9, -args.probe_dr)
    results = []
    fig, ax = plt.subplots(figsize=(9, 8))
    chosen = None
    for R0 in candidates:
        t0 = time.time()
        R, Z, phi = run_fltrace_single_point(R0, 0.0, 0.0, DPHI,
                                             nsteps, write_every, DEG_PER_FP)
        R, Z = np.asarray(R), np.asarray(Z)
        bad = (np.isnan(R).any() or np.isnan(Z).any()
               or R.min() < 25.0 or R.max() > 80.0 or np.abs(Z).max() > 40.0)
        width = float(R.max() - R.min()) if not bad else float('nan')
        results.append(dict(R0=float(R0), ok=(not bad), R_width=width))
        print(f'  R0={R0:6.2f}  {"escaped/NaN" if bad else f"OK  dR={width:5.2f}"}'
              f'  ({time.time()-t0:.1f} s)')
        at0 = np.abs(np.mod(np.asarray(phi) + 0.05, DEG_PER_FP)) < 0.1
        ax.scatter(R[at0], Z[at0], s=1,
                   label=f'R0={R0:.2f}' + (' x' if bad else ''))
        if chosen is None and not bad:
            chosen = float(R0)

    vessel = KisslingerFile(args.vessel)
    idx = int(np.argmin(np.abs(vessel.phi_array - 0.0)))
    Rv, Zv = vessel.RZ_list[idx]
    ax.plot(Rv, Zv, 'g-', lw=2, label='vessel phi=0')
    ax.set_aspect('equal'); ax.legend(fontsize=6, ncol=2)
    ax.set_title(f'{LABEL} seed-line scan at phi=0 (chosen R0={chosen})')
    fig.savefig(os.path.join(RUN_DIR, 'probe_seed_scan.png'), dpi=150)
    terminate_magnetic_field()

    if chosen is None:
        sys.exit('PROBE: no candidate stayed bounded - widen/lower the scan range.')
    with open(PROBE_JSON, 'w') as f:
        json.dump(dict(chosen_R0=chosen, results=results), f, indent=1)
    print(f'PROBE: chosen R0 = {chosen} cm  (-> {PROBE_JSON})')
    return chosen


# ----------------------------------------------------------------- mesh ----
def stage_mesh(R0):
    print(f'\n=== MESH: Bob constructor, R0={R0}, nrad={args.nrad}, '
          f'npol={args.npol}, wall_scale={args.wall_scale} ===')
    import mesh3d_constructor as mc
    mc.initialise = make_fp_analysis      # only change vs Bob: the field files

    # Bob's generate_mesh_starlite calls mesh3d.write_mesh_to_file("config1/")
    # with the default stellarator_symmetry=True, which stamps the first/last
    # zone's toroidal end-BC as -3 (reflecting symmetry plane). For a non-stellsym
    # design the mesh spans the FULL field period and the ends must instead be a
    # periodic seam (BC 3). Force the flag from the resolved STELLSYM.
    from Mesh3d import Mesh3d
    _orig_write_mesh = Mesh3d.write_mesh_to_file
    def _write_mesh_sym(self, output_folder, existing_flux_tubes=True,
                        stellarator_symmetry=True, file_shortname='GRID_3D.txt'):
        return _orig_write_mesh(self, output_folder, existing_flux_tubes,
                                STELLSYM, file_shortname)
    Mesh3d.write_mesh_to_file = _write_mesh_sym

    def robust_get_splined_RZ(RZ_array, npol_points, make_plot=False):
        """Bob's get_splined_RZ requires the TSP-ordered points to have
        strictly increasing atan2-theta; for star-shaped inner surfaces this
        fails (duplicate/wrapped theta). Same linear theta-spline, but sorted,
        deduped, and periodically padded so [0,2pi] never extrapolates.
        Identical result for star-shaped curves."""
        from scipy.interpolate import make_interp_spline
        theta = np.arctan2(RZ_array[:, 1], RZ_array[:, 0])
        theta[theta < 0] += 2 * np.pi
        order = np.argsort(theta)
        theta = theta[order]
        R, Z = RZ_array[order, 0], RZ_array[order, 1]
        theta, idx = np.unique(theta, return_index=True)
        R, Z = R[idx], Z[idx]
        theta = np.concatenate([[theta[-1] - 2*np.pi], theta, [theta[0] + 2*np.pi]])
        R = np.concatenate([[R[-1]], R, [R[0]]])
        Z = np.concatenate([[Z[-1]], Z, [Z[0]]])
        ts = np.linspace(0, 2*np.pi, npol_points, endpoint=True)
        return (make_interp_spline(theta, R, k=1)(ts),
                make_interp_spline(theta, Z, k=1)(ts))

    mc.get_splined_RZ = robust_get_splined_RZ

    # Bob's get_inner_surface records a point every 7.5 deg (nsteps_per_write
    # =75 at dphi=0.1), so only seed planes at multiples of 7.5 get contour
    # points. Record every 1 deg instead so any integer-degree seed works;
    # per-plane point count is unaffected (one point per field period either way).
    _orig_gis = mc.get_inner_surface
    def _gis_1deg(fp_analysis, R0, Z0, phi0, nfield_periods=1000,
                  nsteps_per_write=None):
        return _orig_gis(fp_analysis, R0, Z0, phi0,
                         nfield_periods=nfield_periods, nsteps_per_write=10)
    mc.get_inner_surface = _gis_1deg

    # The inner-surface field-line trace wraps phi into [0, deg_per_fp); Bob's
    # get_surface_selected_phi then matches a zone's seed plane with a LINEAR
    # tolerance. For a full-period (stellsym=False) mesh the last seed sits on the
    # period boundary (e.g. 180 deg ≡ 0), which the linear test misses → empty
    # contour → TSP crash. Match the seed circularly (mod the field period) so the
    # boundary seed correctly reuses the phi=0 contour — exactly the periodic seam
    # the BC=3 end planes need. (For stellsym, seeds < period, so this is a no-op.)
    def _gssp_periodic(RZphi, phi0, phi_tol=0.1):
        d = np.abs((RZphi[:, 2] - phi0) % DEG_PER_FP)
        d = np.minimum(d, DEG_PER_FP - d)
        return RZphi[d < phi_tol, :2]
    mc.get_surface_selected_phi = _gssp_periodic

    os.chdir(RUN_DIR)                     # constructor writes into ./config1/
    os.makedirs('config1', exist_ok=True)
    vessel_local = os.path.join(RUN_DIR, 'vessel.kisslinger')
    if not os.path.exists(vessel_local):
        shutil.copy(args.vessel, vessel_local)

    seeds  = [float(x) for x in args.zone_seeds.split(',')]
    bounds = [float(x) for x in args.zone_bounds.split(',')]
    if len(bounds) != len(seeds) + 1:
        sys.exit('--zone-bounds needs exactly one more entry than --zone-seeds')
    starts, ends = bounds[:-1], bounds[1:]
    # constructor records a plane every 1 deg -> spans must be integers
    nphi_list = [int(round(e - s)) + 1 for s, e in zip(starts, ends)]
    print(f'  zones: ' + ', '.join(
        f'[{s:g},{e:g}]@{p0:g}' for s, e, p0 in zip(starts, ends, seeds)))

    t0 = time.time()
    mc.generate_mesh_starlite(
        [1.0], vessel_local, 'unused.txt', make_plot=False,
        R0=R0, Z0=0, phi0=0,
        phi0_for_zones=seeds,
        phi_start_for_zones=starts,
        phi_end_for_zones=ends,
        nfield_periods_inner_surf=200,
        nsteps_to_trace=int(round(args.trace_deg / DPHI)),
        nrad_points=args.nrad, npol_points=args.npol,
        # phi_res_deg is only the threshold deciding whether a zone needs
        # fwd/bwd tracing; 0.5 lets 1-deg-wide edge zones pass (the strict
        # "< -phi_res_deg" test rejects span == phi_res_deg)
        nphi_points_per_zone_list=nphi_list, phi_res_deg=0.5,
        wall_linear_scaling=args.wall_scale)
    print(f'MESH: constructor finished in {(time.time()-t0)/60:.1f} min')

    written = glob.glob(os.path.join(RUN_DIR, 'config1', '*'))
    if not written:
        sys.exit('MESH: constructor wrote nothing into config1/')
    for fp_ in written:
        dst = os.path.join(RUN_DIR, os.path.basename(fp_))
        shutil.move(fp_, dst)
        print(f'  config1/{os.path.basename(fp_)} -> {dst}')
    if not os.path.exists(os.path.join(RUN_DIR, 'GRID_3D.txt')):
        sys.exit('MESH: no GRID_3D.txt produced')


# ------------------------------------------------------------------ run ----
def stage_run():
    print('\n=== RUN: EMC3-Lite TARG + DEPO on external grid ===')
    os.chdir(RUN_DIR)
    gou_local = 'field.gou'
    if not os.path.lexists(gou_local):
        os.symlink(args.gou, gou_local)
    vessel_local = 'vessel.kisslinger'
    if not os.path.exists(vessel_local):
        shutil.copy(args.vessel, vessel_local)

    # fn_field is a LIST file (count + per-file scale); the .gou suffix only
    # matters for the filenames inside it. TARG never reads the field, so this
    # only bites at DEPO.
    with open('field.list', 'w') as f:
        f.write("1  1.0\n'field.gou'  1.0\n")
    with open('input.nml', 'w') as f:
        f.write("&BASIC_INPUTS\n"
                "fn_field   ='field.list'\n"
                "fn_target  ='TARGETS.kisslinger'\n"
                "fn_wall    ='vessel.kisslinger'\n"
                "/\n")
    # DEPO (case 5) INQUIREs the refe_mesh file (default 'Not_exist.txt') but
    # never opens it when the grid is external - ship an empty file for exactly
    # this reason.
    open('Not_exist.txt', 'a').close()
    with open('TARGETS.kisslinger', 'w') as f:
        f.write(f"1\n'vessel.kisslinger' {args.target_res} {args.target_res}\n")
    with open('run_targ.ctr', 'w') as f:
        f.write("* 4. target discretization\nTARGET discretization\nEND\n")
    with open('run_depo.ctr', 'w') as f:
        f.write("* 5. heat deposition\n"
                "DEPOSITION\n"
                "* PSOL(W), ne(cm**3), Te(eV), chi(cm**2/s), MAX_STEPS\n"
                f"{args.psol:.3E}  {args.ne:.3E}  {args.te:.1f}  "
                f"{args.chi:.3E}  {args.max_steps}\n"
                "* total number of MC particles\n"
                f"{args.nparticles}\nEND\n")

    for ctr, log in [('run_targ.ctr', 'targ.log'), ('run_depo.ctr', 'depo.log')]:
        print(f'  emc3_lite < {ctr} > {log}')
        with open(ctr) as fin, open(log, 'w') as fout:
            rc = subprocess.run([args.emc3_bin], stdin=fin, stdout=fout,
                                stderr=subprocess.STDOUT).returncode
        print(open(log).read()[-1800:])
        if rc != 0:
            sys.exit(f'RUN: {ctr} exited rc={rc}')

    print('\nDEPO power balance (from depo.log):')
    for line in open('depo.log'):
        if any(t in line for t in ['Power balance', 'Total power', 'depo on targets',
                                   'Leakage', 'Mapping', 'Numerical', 'MAX_STEPS']):
            print(' ', line.rstrip())


# ------------------------------------------------------------------- lc ----
def stage_lc():
    """Connection-length: run CONNECTION at n_phi toroidal angles on the external
    grid and plot OUTPUT/lc_3x3.pdf. Reuses emc3_lite_lc_3x3.py (which runs the
    EMC3-Lite binary itself + plots); needs GRID_3D.txt + PLATES_MAG, both written
    by the mesh + TARG steps. The phi spread follows the mesh span (half period if
    stellsym, full period otherwise)."""
    if not os.path.exists(os.path.join(RUN_DIR, 'PLATES_MAG')):
        print('  (no PLATES_MAG — run the `run` stage first; skipping Lc)')
        return
    print('\n=== LC: connection length (CONNECTION) + 3x3 plot ===')
    cmd = [sys.executable, os.path.join(SCRIPT_DIR, 'emc3_lite_lc_3x3.py'),
           '--run-dir', RUN_DIR, '--n-phi', str(args.n_phi),
           '--phi-max', f'{MESH_SPAN:g}']
    if args.json:
        cmd += ['--json', args.json]
    print('  ' + ' '.join(cmd))
    if subprocess.run(cmd).returncode != 0:
        print('  WARNING: connection-length step failed (continuing)')


# ----------------------------------------------------------------- plot ----
def stage_plot():
    """Auto-plot whatever the run produced, like the normal EMC3-Lite pipeline:
      * mesh 3x3   (emc3_lite_mesh_3x3.py)      <- needs GRID_3D.txt
      * heat flux  (emc3_lite_plot_heatflux.py) <- needs TARGET_PROFILES (DEPO)
    Best-effort: a failing plot warns but does not fail the pipeline. The
    probe stage already writes probe_seed_scan.png itself.
    """
    print('\n=== PLOT: mesh 3x3 + heat flux ===')
    py = sys.executable

    # mesh 3x3 — reads RUN_DIR/GRID_3D.txt, writes OUTPUT/mesh_3x3.pdf
    if os.path.exists(os.path.join(RUN_DIR, 'GRID_3D.txt')):
        cmd = [py, os.path.join(SCRIPT_DIR, 'emc3_lite_mesh_3x3.py'),
               '--run-dir', RUN_DIR, '--n-show', str(args.n_phi)]
        if args.json:
            cmd += ['--json', args.json]      # LCFS overlay
        print('  ' + ' '.join(cmd))
        if subprocess.run(cmd).returncode != 0:
            print('  WARNING: mesh 3x3 plot failed (continuing)')
    else:
        print('  (no GRID_3D.txt — skipping mesh plot)')

    # heat flux — emc3_lite_plot_heatflux.py reads RUN_DIR/OUTPUT/TARGET_PROFILES,
    # but the bobgrid DEPO writes TARGET_PROFILES at the run-dir root; link it in.
    tp_root = os.path.join(RUN_DIR, 'TARGET_PROFILES')
    out_dir = os.path.join(RUN_DIR, 'OUTPUT')
    os.makedirs(out_dir, exist_ok=True)
    tp_out = os.path.join(out_dir, 'TARGET_PROFILES')
    if os.path.exists(tp_root) and not os.path.lexists(tp_out):
        os.symlink(os.path.relpath(tp_root, out_dir), tp_out)
    if os.path.lexists(tp_out):
        cmd = [py, os.path.join(SCRIPT_DIR, 'emc3_lite_plot_heatflux.py'),
               '--run-dir', RUN_DIR, '--downsample', str(args.hf_downsample)]
        print('  ' + ' '.join(cmd))
        if subprocess.run(cmd).returncode != 0:
            print('  WARNING: heat-flux plot failed (continuing)')
    else:
        print('  (no TARGET_PROFILES — skipping heat-flux plot)')


# ------------------------------------------------------------------ main ---
if __name__ == '__main__':
    r0 = args.r0
    if args.stage in ('probe', 'all'):
        r0 = stage_probe()
        if args.stage == 'probe':
            sys.exit(0)
    if args.stage in ('mesh', 'all'):
        if r0 is None:                       # only the mesh stage needs a seed
            if os.path.exists(PROBE_JSON):
                r0 = json.load(open(PROBE_JSON))['chosen_R0']
                print(f'Using probe result R0={r0}')
            else:
                sys.exit('--r0 not given and no probe_result.json - '
                         'run --stage probe')
        stage_mesh(r0)
    if args.stage in ('run', 'all'):
        stage_run()                          # TARG + DEPO (deposition)
        if args.lc:
            stage_lc()                       # CONNECTION + connection-length plot
    # Auto-plot at the end (mesh once it exists, heat flux once DEPO has run).
    if args.plot and args.stage in ('mesh', 'run', 'all'):
        stage_plot()
    print('\n=== bobgrid pipeline done ===')
