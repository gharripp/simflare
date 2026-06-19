#!/usr/bin/env python3
"""
EMC3-EIRENE workflow: simsopt JSON design → full simulation setup.

Pipeline
--------
1. Load simsopt JSON  →  extract coils + LCFS surface
2. Generate mgrid (NetCDF)
3. Initialize FLARE model  →  find LCFS outboard midplane
4. Generate magnetic mesh (FLARE unstructured layout, same approach as heat_flux.py)
5. Convert mmesh.nc → EMC3 GRID_3D_DATA + BFIELD_STRENGTH (ASCII text, R/Z in cm)
6. Write geometry input files  (input.geo, input.n0g, .geometry, ADD_SF_N0)
7. Write simulation input files (input.par, input.num, input.ctr, input.eir)
8. Write sbatch submission script
9. Optionally submit

Usage
-----
  # activate emsimflare env first!
  bash workflows/emc3_eirene/sbatch/emc3_setup.sh \\
      --json /data/common/raffael.wendlinger/data/star_flake/design.json \\
      [--vessel /data/common/raffael.wendlinger/data/boundries/extended_vessel.kisslinger] \\
      [--np 180] [--nt 36] [--nrad 8] [--delta-r 0.005] \\
      [--submit]

Notes
-----
- Requires the emsimflare conda environment (has eelab, FLARE, MOOSE, mpifort).
- The emc3_eirene binary must be on PATH (it is, after activating emsimflare).
- Run on login node only for setup; actual simulation is submitted via sbatch.
- For a design with nfp=2, stellarator symmetry:
    - simulation domain = one half-period (90 deg)
    - SYMMETRY = -2 in input.geo (negative = stellarator symmetric)
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import textwrap

import numpy as np

# ── paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT   = os.path.dirname(os.path.dirname(SCRIPT_DIR))
DATA_DIR    = os.path.join(os.path.dirname(REPO_ROOT), 'data')
ENV_EMC3    = '/data/common/raffael.wendlinger/envs/emsimflare'
CONDA_SH    = '/data/common/software/install/miniconda3/etc/profile.d/conda.sh'

# ── argument parsing ──────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(
    description=__doc__,
    formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--json', required=True, metavar='FILE',
                    help='simsopt archive JSON (design_opt_final.json)')
parser.add_argument('--vessel',  default=None, metavar='FILE',
                    help='vessel kisslinger file, or "json" to explicitly use the vessel '
                         'embedded in the JSON (same as omitting --vessel)')
parser.add_argument('--run-dir', default=None, metavar='DIR',
                    help='override run directory (default: runs/emc3_eirene/<config>[_<vessel>])')
parser.add_argument('--submit',  action='store_true',
                    help='submit the sbatch script after setup')

# ── mgrid resolution ──────────────────────────────────────────────────────────
parser.add_argument('--nr',   type=int, default=128,
                    help='mgrid radial points (default: 128)')
parser.add_argument('--nz',   type=int, default=128,
                    help='mgrid Z points (default: 128)')
parser.add_argument('--nphi-mgrid', type=int, default=64, dest='nphi_mgrid',
                    help='mgrid toroidal planes per field period (default: 64)')
parser.add_argument('--mgrid-margin', type=float, default=0.10, dest='mgrid_margin',
                    help='fractional margin added to vessel bounding box for the mgrid '
                         'domain on the outboard/Z sides (default: 0.10 = 10%%).')
parser.add_argument('--mgrid-rmin', type=float, default=0.10, dest='mgrid_rmin',
                    help='absolute inner R boundary of the mgrid in metres (default: 0.10). '
                         'Overrides the fractional margin on the inboard side so that divertor '
                         'field lines spiralling inside the vessel R_min never exit the grid.')
parser.add_argument('--mgrid-zhalf', type=float, default=None, dest='mgrid_zhalf',
                    help='absolute half-extent of the mgrid Z domain in metres (default: None = '
                         'use fractional margin).  Overrides the fractional margin on both Z '
                         'sides so that separatrix-arm field lines exiting above/below the '
                         'vessel never exit the grid.  Typical: 0.35 for design-A class vessels.')

# ── mmesh (SOL mesh) parameters ───────────────────────────────────────────────
parser.add_argument('--np',        type=int,   default=180, dest='np_mesh',
                    help='toroidal planes in SOL mesh per half-period (default: 180)')
parser.add_argument('--nt',        type=int,   default=36,
                    help='poloidal mesh points on inner SOL boundary (default: 36)')
parser.add_argument('--nrad',      type=int,   default=8,
                    help='number of radial SOL layers (default: 8)')
parser.add_argument('--delta-r',   type=float, default=0.005, dest='delta_r',
                    help='radial step between SOL layers [m] (default: 0.005)')
parser.add_argument('--sol-inner', type=float, default=0.002, dest='sol_inner',
                    help='inner SOL offset from LCFS [m] (default: 0.002)')
parser.add_argument('--sol-outer', type=float, default=0.005, dest='sol_outer',
                    help='outer SOL offset from LCFS [m] (default: 0.005)')
parser.add_argument('--phi-ref',   type=float, default=0.0,
                    help='reference toroidal angle for inner boundary [deg] (default: 0)')

# ── mesh layout (structured generic base mesh vs legacy unstructured) ──────────
parser.add_argument('--layout', choices=['structured', 'unstructured'],
                    default='structured',
                    help='mesh layout: "structured" = FLARE generic base mesh guided by '
                         'flux-surface contours (writes EMC3 inputs natively); '
                         '"unstructured" = legacy FLARE unstructured SOL mesh (default: structured)')
parser.add_argument('--contours', choices=['lcfs_nested', 'hint', 'manifold'],
                    default='lcfs_nested',
                    help='source of guiding flux-surface contours for --layout structured: '
                         '"lcfs_nested" = scale the LCFS inward (robust, vacuum-flux-free); '
                         '"hint" = HINT-derived surfaces (chaotic configs; see hint_flux); '
                         '"manifold" = Poincaré/manifold-derived (requires --manifold-run-dir). '
                         '(default: lcfs_nested)')
parser.add_argument('--n-guiding', type=int, default=4, dest='n_guiding',
                    help='structured: number of guiding contours in the SOL (default: 4)')
parser.add_argument('--nr-layer', type=int, default=6, dest='nr_layer',
                    help='structured: radial cells per layer between guiding contours (default: 6)')
parser.add_argument('--inner-frac', type=float, default=0.98, dest='inner_frac',
                    help='structured: innermost boundary as a fraction of the simsopt reference '
                         'surface from its centroid — 0.98 means just inside the reference '
                         'surface, which approximates the LCFS core boundary (default: 0.98)')
parser.add_argument('--sol-outer-frac', type=float, default=1.5, dest='sol_outer_frac',
                    help='structured: outermost guiding contour as a fraction of the simsopt '
                         'reference surface from its centroid (>1 = outside the reference '
                         'surface, in the SOL; default: 1.5)')
parser.add_argument('--lcfs-contour', default=None, metavar='FILE', dest='lcfs_contour',
                    help='structured: path to an R/Z contour file (two-column text, metres) '
                         'to use directly as the LCFS inner boundary, bypassing both '
                         'homothetic scaling and Poincaré tracing.  Intended for Andrew\'s '
                         'manifold code or a HINT psi_N=1 contour (tier 3 / tier 2).')
parser.add_argument('--hint-flx', default=None, metavar='FILE', dest='hint_flx',
                    help='structured + --contours hint: path to the HINT flx_*.nc (norm_s) '
                         'file; if omitted setup.py searches runs/hint/<config>/flx_*.nc')
parser.add_argument('--manifold-run-dir', default=None, metavar='DIR',
                    dest='manifold_run_dir',
                    help='structured + --contours manifold: path to a pre-computed '
                         'manifolds_src.py run directory (e.g. runs/manifolds/<config>/). '
                         'If omitted or the data does not exist there, manifold tracing '
                         'is run on-the-fly into runs/manifolds/<config>/.')
parser.add_argument('--n-blocks', type=int, default=None, metavar='N',
                    dest='n_blocks',
                    help='number of toroidal blocks for the structured mesh.  '
                         'Each block independently traces only half-period/N degrees, '
                         'improving robustness near X-points (analogous to the bobgrid '
                         'zone approach).  Default: auto-detect from the number of '
                         'Poincaré phi planes when --contours manifold, otherwise 1.')
parser.add_argument('--manifold-phi-idx', type=int, default=0, metavar='I',
                    dest='manifold_phi_idx',
                    help='structured + --contours manifold: phi-plane index in the manifold '
                         'data corresponding to base_phi (default: 0 = phi=0°).')
parser.add_argument('--n-inner-surfaces', type=int, default=2, metavar='N',
                    dest='n_inner_surfaces',
                    help='structured + --contours manifold: number of intermediate '
                         'flux-surface guiding contours derived from interior Poincaré '
                         'data (default: 2).')
parser.add_argument('--sol-mid-frac', type=float, default=0.75, metavar='F',
                    dest='sol_mid_frac',
                    help='structured + --contours manifold: fractional position of the '
                         'mid-SOL guiding contour between the manifold envelope and the '
                         'vessel wall (0 = at envelope, 1 = at vessel; default: 0.75).')

# ── EMC3-EIRENE physics parameters ───────────────────────────────────────────
parser.add_argument('--D-perp',   type=float, default=0.5, dest='D_perp',
                    help='cross-field particle diffusion [m²/s] (default: 0.5)')
parser.add_argument('--chi-perp', type=float, default=0.75, dest='chi_perp',
                    help='cross-field energy diffusion [m²/s] (default: 0.75)')
parser.add_argument('--n-core',   type=float, default=3e19, dest='n_core',
                    help='core plasma density [m⁻³] (default: 3e19)')
parser.add_argument('--T-core',   type=float, default=100.0, dest='T_core',
                    help='core plasma temperature [eV] (default: 100)')

# ── SLURM parameters ─────────────────────────────────────────────────────────
parser.add_argument('--ntasks',    type=int, default=8,
                    help='MPI tasks for emc3_eirene (default: 8)')
parser.add_argument('--sim-mem',   default='64G', dest='sim_mem',
                    help='SLURM memory limit for the emc3_eirene run job (default: 64G)')
parser.add_argument('--time',      default='08:00:00',
                    help='SLURM wall time (default: 08:00:00)')

args = parser.parse_args()

# Normalize --vessel json / --vessel embedded → None (use JSON-embedded vessel,
# same as omitting --vessel; avoids appending _json to the run directory name).
if args.vessel and args.vessel.lower() in ('json', 'embedded'):
    args.vessel = None

# ── derived imports (after args to give argparse quick feedback) ──────────────
import matplotlib as mpl
mpl.use('Agg')

from flare          import model, tasks
from flare          import mmesh as flare_mmesh
from moose.geometry import Torosurf

from simsopt._core              import load as simsopt_load
from simsopt.geo                import SurfaceXYZTensorFourier

from preprocessing.guiding_contours import (
    nested_lcfs_contours, write_inner_boundaries, write_guiding_contours,
    polygon_centroid, order_contour)
from preprocessing.flare_model import lcfs_rz_closed


# ── helpers ───────────────────────────────────────────────────────────────────

def _vessel_tag(vessel_path):
    """Short tag from vessel filename: 'extended_vessel.kisslinger' → 'extended'."""
    stem = os.path.splitext(os.path.basename(vessel_path))[0]
    tag  = re.sub(r'_vessel$', '', stem)   # strip trailing _vessel
    tag  = re.sub(r'^vessel_', '', tag)    # strip leading vessel_
    return tag


# ══════════════════════════════════════════════════════════════════════════════
# 0.  SETUP OUTPUT DIRECTORIES
# ══════════════════════════════════════════════════════════════════════════════

JSON_PATH   = os.path.abspath(args.json)
VESSEL_FILE = os.path.abspath(args.vessel) if args.vessel else None

# Run directory name: <config>[_<vessel_tag>] — DETERMINISTIC, no timestamp.
#   config = basename of the directory containing the JSON.
#   No --vessel (JSON-embedded vessel)  → <config>            (e.g. orginal_designA_scaled)
#   Special vessel via --vessel          → <config>_<vtag>     (e.g. orginal_designA_scaled_extended)
# Keep this deterministic so re-runs reuse the same folder; do NOT add a date_time suffix.
config_tag = os.path.basename(os.path.dirname(JSON_PATH))
if args.run_dir:
    RUN_DIR = os.path.abspath(args.run_dir)
elif args.vessel:
    vtag    = _vessel_tag(args.vessel)
    RUN_DIR = os.path.join(REPO_ROOT, 'runs', 'emc3_eirene',
                           f'{config_tag}_{vtag}')
else:
    RUN_DIR = os.path.join(REPO_ROOT, 'runs', 'emc3_eirene', config_tag)

GEO_DIR = os.path.join(RUN_DIR, 'geometry')
SIM_DIR = os.path.join(RUN_DIR, 'sim')
LOG_DIR = os.path.join(RUN_DIR, 'logs')   # all SLURM logs co-locate here

os.makedirs(GEO_DIR, exist_ok=True)
os.makedirs(SIM_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
print(f'Run directory  : {RUN_DIR}')
print(f'Geometry dir   : {GEO_DIR}')
print(f'Simulation dir : {SIM_DIR}')
print(f'Logs dir       : {LOG_DIR}')

shutil.copy(JSON_PATH, os.path.join(RUN_DIR, os.path.basename(JSON_PATH)))


# ══════════════════════════════════════════════════════════════════════════════
# 1.  LOAD SIMSOPT JSON
# ══════════════════════════════════════════════════════════════════════════════

print(f'\nLoading simsopt JSON: {os.path.basename(JSON_PATH)} ...')
data    = simsopt_load(JSON_PATH)
bs_surf = data[0][0] if isinstance(data[0], (list, tuple)) else data[0]
bs      = bs_surf.biotsavart
surf    = bs_surf.surface
nfp     = surf.nfp
stellsym = surf.stellsym

def _count_coils(field):
    if hasattr(field, 'coils'):
        return len(field.coils)
    return sum(_count_coils(bf) for bf in getattr(field, 'Bfields', []))

n_coils = _count_coils(bs)
print(f'  nfp={nfp},  {n_coils} coils,  '
      f'surface mpol={surf.mpol} ntor={surf.ntor},  '
      f'stellsym={stellsym}')


# ══════════════════════════════════════════════════════════════════════════════
# 2.  LOAD VESSEL + DOMAIN BOUNDS
# ══════════════════════════════════════════════════════════════════════════════

if VESSEL_FILE:
    print(f'\nLoading vessel: {os.path.basename(VESSEL_FILE)} ...')
    vessel = Torosurf.loadtxt(VESSEL_FILE, units='cm')
else:
    # No vessel file supplied: extract from the JSON's embedded vessel SDF.
    from preprocessing.vessel import vessel_kisslinger_from_json
    VESSEL_FILE = os.path.join(RUN_DIR, 'vessel_from_json.kisslinger')
    if not os.path.exists(VESSEL_FILE):
        print(f'\nExtracting vessel from JSON SDF ...')
        vessel_kisslinger_from_json(data, VESSEL_FILE)
    else:
        print(f'\nUsing cached JSON vessel: vessel_from_json.kisslinger')
    vessel = Torosurf.loadtxt(VESSEL_FILE, units='cm')

# Sample the vessel at 5 evenly-spaced phi planes across the full half-period
# to get the true 3D vessel envelope (Rmax grows with phi for toroidal vessels).
_phi_samples = np.linspace(0.0, 180.0 / nfp, 5, endpoint=True)
_vc_all = np.concatenate([vessel.rzslice(float(p), units='m').nodes for p in _phi_samples])
vc0     = vessel.rzslice(0.0, units='m').nodes   # kept for the info printout
Rlo = _vc_all[:, 0].min();  Rhi = _vc_all[:, 0].max()
Zlo = _vc_all[:, 1].min();  Zhi = _vc_all[:, 1].max()
# Outboard R and Z: use 2× the vessel envelope max.  Field lines in the outer SOL
# can make large excursions before hitting the wall; 2× gives generous headroom at
# negligible extra cost (a few MB of grid memory, ~1 s extra generation time).
rmax = 2.0 * Rhi
_zabs = max(abs(Zlo), abs(Zhi))
zmin  = -2.0 * _zabs
zmax  =  2.0 * _zabs
# Inboard R: use the explicit --mgrid-rmin floor (divertor SOL field lines can spiral
# inside the vessel R_min; 2× doesn't help here since that would give rmin ~ vessel_Rlo
# which is LARGER than the 0.10 m floor we need for divertor legs).
rmin = min(Rlo - args.mgrid_margin * (Rhi - Rlo), args.mgrid_rmin)
# --mgrid-zhalf can still override Z if 2× ever proves insufficient.
if args.mgrid_zhalf is not None:
    zmin, zmax = -abs(args.mgrid_zhalf), abs(args.mgrid_zhalf)
print(f'  Vessel at phi=0°:  R=[{vc0[:,0].min():.3f}, {vc0[:,0].max():.3f}] m   Z=[{vc0[:,1].min():.3f}, {vc0[:,1].max():.3f}] m')
print(f'  Vessel envelope:   R=[{Rlo:.3f}, {Rhi:.3f}] m   Z=[{Zlo:.3f}, {Zhi:.3f}] m  '
      f'(phi={", ".join(f"{p:.1f}°" for p in _phi_samples)})')
print(f'  Mgrid domain:      R=[{rmin:.3f}, {rmax:.3f}] m   Z=[{zmin:.3f}, {zmax:.3f}] m')


# ══════════════════════════════════════════════════════════════════════════════
# 3.  GENERATE MGRID
# ══════════════════════════════════════════════════════════════════════════════

_rmin_tag  = f'_r{int(args.mgrid_rmin * 100):02d}' if args.mgrid_rmin != 0.10 else ''
_zhalf_tag = f'_z{int(args.mgrid_zhalf * 100):02d}' if args.mgrid_zhalf is not None else ''
MGRID_FILE = os.path.join(RUN_DIR,
                           f'mgrid_nr{args.nr}_nz{args.nz}_nphi{args.nphi_mgrid}_2x{_rmin_tag}{_zhalf_tag}.nc')
if os.path.exists(MGRID_FILE):
    print(f'\nUsing cached mgrid: {os.path.basename(MGRID_FILE)}')
else:
    print(f'\nGenerating mgrid  (nr={args.nr}, nz={args.nz}, nphi={args.nphi_mgrid}) ...')
    bs.to_mgrid(MGRID_FILE,
                nr=args.nr, nz=args.nz, nphi=args.nphi_mgrid,
                rmin=rmin, rmax=rmax, zmin=zmin, zmax=zmax, nfp=nfp)
    print(f'  Saved: {os.path.basename(MGRID_FILE)}')


# ══════════════════════════════════════════════════════════════════════════════
# 4.  COMPUTE LCFS + MAGNETIC AXIS + SOL STARTING POINTS
# ══════════════════════════════════════════════════════════════════════════════

print(f'\nComputing LCFS outboard midplane for SOL inner boundary ...')
surf_hi = SurfaceXYZTensorFourier(
    mpol=surf.mpol, ntor=surf.ntor, nfp=nfp, stellsym=stellsym,
    quadpoints_phi=np.linspace(0, 1, 128, endpoint=False),
    quadpoints_theta=np.linspace(0, 1, 256, endpoint=False))
surf_hi.x = surf.x.copy()
gamma      = surf_hi.gamma()                          # (128, 256, 3) XYZ
phis_deg   = np.linspace(0, 360, 128, endpoint=False)

# find phi slice closest to phi_ref
idx_phi = int(np.argmin(np.abs(phis_deg - args.phi_ref)))
g_slice = gamma[idx_phi]                              # (256, 3)
R_lcfs  = np.sqrt(g_slice[:, 0]**2 + g_slice[:, 1]**2)
Z_lcfs  = g_slice[:, 2]

# outboard midplane: maximize R, minimize |Z|
score   = R_lcfs - 5.0 * np.abs(Z_lcfs)
idx_out = int(np.argmax(score))
R_out   = float(R_lcfs[idx_out])
Z_out   = float(Z_lcfs[idx_out])
print(f'  LCFS outboard midplane at phi={args.phi_ref:.1f}°: '
      f'R={R_out:.4f} m, Z={Z_out:.4f} m')

R_p1 = R_out + args.sol_outer   # outer SOL (further from LCFS)
R_p2 = R_out + args.sol_inner   # inner SOL (closer to LCFS)

# magnetic axis proxy: per-phi LCFS *area* centroid (R AND Z).  The area centroid
# stays inside non-convex stellarator cross-sections (the arithmetic mean can fall
# outside, and a Z=0 axis breaks the core flux-surface tracer at off-axis planes).
AXIS_FILE = os.path.join(RUN_DIR, 'magnetic_axis.dat')
if not os.path.exists(AXIS_FILE):
    n_phi_ax = 64
    phi_ax_deg = np.linspace(0, 360.0 / nfp, n_phi_ax, endpoint=False)
    with open(AXIS_FILE, 'w') as f_ax:
        f_ax.write(f'{n_phi_ax} {nfp}\n')
        for phi_d in phi_ax_deg:
            Rc, Zc = lcfs_rz_closed(surf, float(phi_d))
            cx, cy = polygon_centroid(Rc, Zc)
            f_ax.write(f'{cx:.6f}  {cy:.6f}  {phi_d:.4f}\n')
    print(f'  Generated magnetic axis file: {os.path.basename(AXIS_FILE)}')


# ══════════════════════════════════════════════════════════════════════════════
# 5.  INITIALIZE FLARE MODEL + GENERATE MESH
# ══════════════════════════════════════════════════════════════════════════════

STRUCTURED   = (args.layout == 'structured')
# structured layout lets FLARE write the EMC3 inputs natively (grid3D.dat, bfield.dat,
# input.geo, input.N0G); unstructured uses the legacy hand-rolled converter below.
FLARE_NATIVE = STRUCTURED
stellsym_str = '.true.' if stellsym else '.false.'

print(f'\nInitializing FLARE model  (layout={args.layout}) ...')
os.chdir(GEO_DIR)
boundary = {'wall': model.Torosurf(VESSEL_FILE, stellarator_symmetry=True, units='cm')}
equi3d   = model.Equi3d_Mgrid(MGRID_FILE, amplitudes=np.ones(1))
model.init(boundary, equi3d, AXIS_FILE)

GRID3D_FILE = os.path.join(GEO_DIR, 'grid3D.dat')

if STRUCTURED:
    # ── structured generic base mesh guided by flux-surface contours ──────────────
    # Build the inner boundaries + guiding contours ourselves and skip FLARE's
    # Poincaré/B-spline inner-boundary task (which fails on chaotic configs).  Then
    # base_mesh + flux_tubes + n0_domain run, and FLARE writes the EMC3 inputs.
    # For stellarator-symmetric designs: build guiding contours at phi=0° (a Z-symmetry
    # plane) so the base mesh is exactly Z-symmetric and FLARE traces only forward.
    # This eliminates the Z-asymmetry at the boundary planes that causes MAPP_P IERR=-2.
    # For non-stellsym designs: midpoint of the full period (= 180/nfp deg), which is
    # where FLARE places its base mesh (domain 0 → 360/nfp, midpoint = 180/nfp).
    if stellsym:
        base_phi = 0.0
        half_period_deg = 180.0 / nfp    # = 90° for nfp=2
    else:
        base_phi = 180.0 / nfp
        half_period_deg = 360.0 / nfp    # = 180° for nfp=2
    print(f'\nBuilding guiding contours ({args.contours}) at base phi={base_phi:.1f}° ...')
    Rl, Zl  = lcfs_rz_closed(surf, base_phi)
    center  = polygon_centroid(Rl, Zl)

    # ── determine the inner boundary (core edge of the SOL mesh) ───────────────
    # Priority: (1) --lcfs-contour FILE   → use the provided contour directly
    #           (2) --contours hint        → extract psi_N=1 from HINT flx_*.nc
    #           (2) --contours manifold    → manifold-derived (sets both inner + guide)
    #           (3) default lcfs_nested   → homothetic scaling of the simsopt surface
    #
    # With default --inner-frac 0.98 the two inner-boundary curves sit just
    # inside (0.98×) and at (1.00×) the simsopt reference surface, which serves
    # as a proxy for the LCFS core boundary.
    guide = None  # set in manifold tier; default block below fills it for all other tiers
    if args.lcfs_contour:
        # Tier 3: externally supplied contour (Andrew's manifold code, etc.)
        print(f'  Using supplied LCFS contour: {args.lcfs_contour}')
        _raw = np.loadtxt(args.lcfs_contour)
        _R_lcfs_ext, _Z_lcfs_ext = _raw[:, 0], _raw[:, 1]
        _R_lcfs_ext, _Z_lcfs_ext = order_contour(_R_lcfs_ext, _Z_lcfs_ext,
                                                  n_resample=args.np_mesh, ordered=True)
        # inner boundaries: two tight copies of the supplied LCFS
        inner = [
            order_contour(_R_lcfs_ext * 0.995, _Z_lcfs_ext * 0.995,
                          n_resample=args.np_mesh, ordered=True),
            (_R_lcfs_ext, _Z_lcfs_ext),
        ]
    elif args.contours == 'hint':
        # Tier 2: HINT psi_N=1 contour
        from preprocessing.hint_flux import hint_lcfs_contour as _hint_lcfs
        flx_path = args.hint_flx
        if flx_path is None:
            import glob
            _pattern = os.path.join(REPO_ROOT, 'runs', 'hint', config_tag, 'flx_*.nc')
            _matches = sorted(glob.glob(_pattern))
            if not _matches:
                raise RuntimeError(
                    f'--contours hint: no HINT flx_*.nc found at {_pattern}\n'
                    f'Run HINT first or supply --hint-flx path.')
            flx_path = _matches[-1]
            print(f'  Auto-found HINT flx file: {os.path.basename(flx_path)}')
        print(f'  Extracting LCFS from HINT psi_N=1 at phi={base_phi:.1f}° ...')
        _R_lcfs_ext, _Z_lcfs_ext = _hint_lcfs(flx_path, base_phi,
                                               n_resample=args.np_mesh)
        inner = [
            order_contour(_R_lcfs_ext * 0.995, _Z_lcfs_ext * 0.995,
                          n_resample=args.np_mesh, ordered=True),
            (_R_lcfs_ext, _Z_lcfs_ext),
        ]
    elif args.contours == 'manifold':
        # Tier 1.5: manifold-derived guiding contours.
        # Inner boundaries use the simsopt reference surface (same as the default
        # lcfs_nested tier).  Guiding contours are derived from interior Poincaré
        # flux surfaces + manifold envelope + mid-SOL (see manifold_contours.py).
        #
        # If --manifold-run-dir is given and data already exists there, use it.
        # Otherwise compute the manifold data on-the-fly (MPI-distributed).
        _man_dir = (os.path.abspath(args.manifold_run_dir) if args.manifold_run_dir
                    else os.path.join(REPO_ROOT, 'runs', 'manifolds', config_tag))
        from preprocessing.manifold_contours import (
            ensure_manifold_data as _ensure_manifold,
            manifold_guiding_contours as _mgc,
        )
        _ensure_manifold(
            data, _man_dir,
            phi_idx=args.manifold_phi_idx,
            vessel_file=VESSEL_FILE,
            vessel_units='cm',
        )
        _mdata = _mgc(
            _man_dir,
            phi_idx=args.manifold_phi_idx,
            n_points=args.np_mesh,
            n_inner_surfaces=args.n_inner_surfaces,
            sol_mid_frac=args.sol_mid_frac,
            stellsym=stellsym,
            base_phi_deg=base_phi,
        )
        # Inner boundaries at 95% and 100% of the BoozerSurface:
        #   1st = 5% inside the reference surface (core edge)
        #   2nd = at the reference surface itself (proxy for the LCFS)
        # nested_lcfs_contours preserves simsopt's poloidal order (CCW from outboard
        # midplane).  The Poincaré-derived gc contours use zsym_contour which starts
        # at theta=-π (inboard midplane, Z=0 exactly).  Applying zsym_contour to the
        # inner boundaries matches their convention AND guarantees Z=0 at the first/
        # last node — required by FLARE's up/down symmetry check.
        from preprocessing.manifold_contours import zsym_contour as _zsym
        def _inner_boundary(frac):
            R, Z = nested_lcfs_contours(
                Rl, Zl, [frac], center=center, n_resample=args.np_mesh)[0]
            return _zsym(R, Z, args.np_mesh)

        _R_inner1, _Z_inner1 = _inner_boundary(0.95)
        _R_inner2, _Z_inner2 = _inner_boundary(1.00)
        inner = [(_R_inner1, _Z_inner1), (_R_inner2, _Z_inner2)]
        guide = _mdata['gc_contours']
        print(f'  Manifold guiding contours: {len(guide)} contours from '
              f'{os.path.basename(os.path.normpath(_man_dir))} '
              f'(phi_idx={args.manifold_phi_idx})')
    else:
        # Tier 1 / default: homothetic scaling of the simsopt reference surface.
        # inner_frac ≈ 0.98 → just inside the reference surface = approximate LCFS.
        inner_fr = [args.inner_frac, args.inner_frac + 0.02]
        inner = nested_lcfs_contours(Rl, Zl, inner_fr, center=center,
                                     n_resample=args.np_mesh)

    # ── guiding contours: from the reference surface OUTWARD into the SOL ──────
    # The manifold tier sets `guide` directly above; all other tiers use the
    # default homothetic scaling of the simsopt reference surface.
    # Fractions > 1.0 scale the simsopt reference surface *outward* from its
    # centroid, giving approximate SOL surfaces.  These are not real flux
    # surfaces but provide sufficient structure for FLARE's interpolating
    # base-mesh generator between the LCFS and the vessel wall.
    if guide is None:
        guide_fr = list(np.linspace(1.0, args.sol_outer_frac,
                                    args.n_guiding + 1))[1:]
        guide = nested_lcfs_contours(Rl, Zl, guide_fr, center=center,
                                     n_resample=args.np_mesh)
        print(f'  guiding fractions = {[f"{f:.2f}" for f in guide_fr]}  '
              f'({len(guide_fr)} SOL layers from ×1.0 to ×{args.sol_outer_frac:.2f})')

    # ── n_blocks: auto-detect from manifold phi planes, or honour --n-blocks ──
    if args.n_blocks is not None:
        n_blocks = args.n_blocks
    elif args.contours == 'manifold':
        from preprocessing.manifold_contours import load_manifold_phis as _load_phis
        _all_phis = _load_phis(_man_dir)
        # Count planes strictly inside [0, half_period) — the symmetry boundary at
        # half_period itself is not a block base phi, so exclude it.
        n_blocks = max(1, int(np.sum(_all_phis < half_period_deg - 1e-3)))
        if n_blocks > 1:
            print(f'  [multi-block] auto-detected {n_blocks} blocks '
                  f'({half_period_deg / n_blocks:.2f}°/block) '
                  f'from {len(_all_phis)} phi planes')
    else:
        n_blocks = 1

    tsize_deg = half_period_deg / n_blocks   # toroidal extent per block [deg]
    n_layers = len(guide)
    nr_lines = '\n'.join(f'nr({i}) = {args.nr_layer}' for i in range(n_layers))

    # ── write inner boundaries + guiding contours, one set per block ──────────
    # Block 0 is at base_phi (0° for stellsym=True) — use the already-computed
    # inner/guide and apply zsym (the phi=0° plane is Z-symmetric by construction).
    # Blocks 1..N-1 are at blk_i × tsize_deg; BoozerSurface cross-sections are
    # re-evaluated at each phi, and manifold contours are derived from the matching
    # phi plane in the Poincaré data.  Off-symmetry planes are NOT zsym'd.
    gc_per_block = {}   # blk_i → "gc_blk{i}_1.dat, …" (manifold multi-block only)
    gc_shared    = None  # used when all blocks fall back to a single set (non-manifold)

    for blk_i in range(n_blocks):
        if blk_i == 0:
            inner_blk = inner
            guide_blk = guide
        else:
            blk_phi   = blk_i * tsize_deg
            Rl_blk, Zl_blk = lcfs_rz_closed(surf, blk_phi)
            center_blk     = polygon_centroid(Rl_blk, Zl_blk)

            if args.contours == 'manifold':
                from preprocessing.manifold_contours import zsym_contour as _zsym_blk
                def _ib_blk(frac, _R=Rl_blk, _Z=Zl_blk, _c=center_blk):
                    R, Z = nested_lcfs_contours(_R, _Z, [frac], center=_c,
                                                n_resample=args.np_mesh)[0]
                    return R, Z   # no zsym — off-symmetry plane
                inner_blk = [_ib_blk(0.95), _ib_blk(1.00)]
                _mdata_blk = _mgc(
                    _man_dir, phi_idx=0,
                    n_points=args.np_mesh,
                    n_inner_surfaces=args.n_inner_surfaces,
                    sol_mid_frac=args.sol_mid_frac,
                    stellsym=stellsym,
                    base_phi_deg=blk_phi,   # _resolve_phi_idx picks nearest plane
                    apply_zsym=False,       # off-axis phi is NOT a Z-symmetry plane
                )
                guide_blk = _mdata_blk['gc_contours']
            else:
                inner_fr  = [args.inner_frac, args.inner_frac + 0.02]
                inner_blk = nested_lcfs_contours(Rl_blk, Zl_blk, inner_fr,
                                                 center=center_blk,
                                                 n_resample=args.np_mesh)
                guide_blk = None  # re-uses shared guiding contours below

        write_inner_boundaries(GEO_DIR, inner_blk[0], inner_blk[1], block_idx=blk_i)

        if guide_blk is not None:
            prefix = f"gc_blk{blk_i}_" if n_blocks > 1 else "gc"
            gc_per_block[blk_i] = write_guiding_contours(GEO_DIR, guide_blk, prefix=prefix)

    # For non-manifold tiers or when all blocks share the same guide:
    if not gc_per_block:
        gc_shared = write_guiding_contours(GEO_DIR, guide)

    # Print summary
    if n_blocks == 1:
        _gc_str = gc_per_block.get(0, gc_shared)
        print(f'  guiding_contour = {_gc_str}  ({n_layers} radial layers, '
              f'nr/layer={args.nr_layer})')
    else:
        _mode = 'per-block' if gc_per_block else 'shared'
        print(f'  {n_blocks} blocks × {n_layers} guiding contours ({_mode}), '
              f'nr/layer={args.nr_layer}')

    # ── build mmesh namelist ───────────────────────────────────────────────────
    # updown_symmetry = -1: force FLARE's base mesh to the FIRST phi plane (phi=0°,
    # it_base=0).  At phi=0° the guiding contours are Z-symmetric by construction,
    # so the base mesh is exactly Z-symmetric and field lines are traced only forward
    # to phi=90°.  This keeps the phi=90° boundary plane Z-symmetric and prevents
    # MAPP_P IERR=-2.  (Setting updown_symmetry≠0 also implicitly enables
    # stellarator_symmetry=.true. inside FLARE.)
    updown_sym_line = 'updown_symmetry = -1\n' if stellsym else ''

    if n_blocks == 1:
        _gc_line = f'guiding_contour = "{gc_per_block.get(0, gc_shared)}"\n'
        blocks_section = f'blocks = 1\n{_gc_line}'
    else:
        # Per-block: guiding_contour(i) for manifold; shared fallback via index -1
        # for other tiers.  tblock(i)%it_base = 0 puts each block's base mesh at
        # the START of the block (phi = i × tsize), aligning with manifold phi planes.
        if gc_shared is not None:
            _gc_lines = f'guiding_contour = "{gc_shared}"\n'
        else:
            _gc_lines = ''.join(
                f'guiding_contour({i}) = "{gc_per_block[i]}"\n'
                for i in range(n_blocks) if i in gc_per_block
            )
        _tb_lines = ''.join(f'tblock({i})%it_base = 0\n' for i in range(n_blocks))
        blocks_section = f'blocks = {n_blocks}\n{_gc_lines}{_tb_lines}'

    mmesh_params = (
        '&MmeshParameters\n'
        'layout = "generic"\n'
        f'symmetry = {nfp}\n'
        f'stellarator_symmetry = {stellsym_str}\n'
        f'{updown_sym_line}'
        f'{blocks_section}'
        'pcoordinates = "cylindrical"\n'
        'phi0 = 0.0\n'
        f'np = {args.np_mesh}\n'
        f'nt = {args.nt}\n'
        f'{nr_lines}\n'
        'qmesh_generator = "INTERPOLATE"\n'
        # plasma-only first target: skip EIRENE core/vacuum neutral domains (their
        # field-line tracing needs a true O-point axis / finer mgrid — a follow-on).
        'nr_core = 0\n'
        'nr_vac = 0\n'
        '/'
    )
    # tasks: [inner_boundary, base_mesh, flux_tubes, n0_domain, plates, reservoirs].
    # inner_boundary OFF (we supplied the .dat files); n0_domain ON so save_mmesh +
    # write_input_files run and FLARE emits the EMC3 geometry inputs.
    mmesh_tasks = np.array([False, True, True, True, False, False])
    print('\nGenerating structured FLARE mesh (FLARE writes EMC3 inputs) ...')
    # NOTE: FLARE aborts with Fortran ERROR STOP (uncatchable) on bad params.
    flare_mmesh.generator(mmesh_params, mmesh_tasks)
    if not os.path.exists(GRID3D_FILE):
        raise RuntimeError('structured mesh generation did not produce grid3D.dat')
    print('  structured mesh + EMC3 inputs written by FLARE.')

    # Safety pass: enforce exact Z-symmetry at the toroidal boundary planes.
    # Residual asymmetries (even with updown_symmetry=-1) can cause MAPP_P IERR=-2.
    _patch_script = os.path.join(SCRIPT_DIR, 'patch_grid3d_symmetry.py')
    if os.path.exists(_patch_script):
        print('  Symmetrising boundary planes in grid3D.dat ...')
        subprocess.run([sys.executable, _patch_script,
                        '--geometry-dir', GEO_DIR, '--no-backup'], check=True)

else:
    # ── legacy unstructured SOL mesh → mmesh.nc (converted below) ──────────────────
    MMESH_FILE = os.path.join(GEO_DIR, 'mmesh.nc')
    if os.path.exists(MMESH_FILE):
        print(f'\nUsing cached mmesh: mmesh.nc')
    else:
        print(f'\nGenerating FLARE unstructured mesh  '
              f'(nt={args.nt}, np={args.np_mesh}, delta_r={args.delta_r}, nrad≈{args.nrad}) ...')
        mmesh_params = (
            f'&MmeshParameters\n'
            f'layout = "unstructured"\n'
            f'symmetry = {nfp}\n'
            f'stellarator_symmetry = {stellsym_str}\n'
            f'pcoordinates = "cylindrical"\n'
            f'p1 = {R_p1:.4f}, {Z_out:.4f}, {args.phi_ref:.1f}\n'
            f'p2 = {R_p2:.4f}, {Z_out:.4f}, {args.phi_ref:.1f}\n'
            f'nt = {args.nt}\n'
            f'np = {args.np_mesh}\n'
            f'delta_r = {args.delta_r:.4f}\n'
            f'nr = {args.nrad}\n'
            f'divmax = 0.9\n'
            f'divavg = 0.9\n'
            f'/'
        )
        mmesh_tasks = np.full(6, True, dtype=bool)
        mmesh_tasks[1] = False   # base_mesh
        mmesh_tasks[3] = False   # n0_domain
        mmesh_tasks[4] = False   # plates
        mmesh_tasks[5] = False   # reservoirs
        try:
            flare_mmesh.generator(mmesh_params, mmesh_tasks)
            print('  mmesh.nc generated.')
        except Exception as exc:
            raise RuntimeError(
                f'FLARE mesh generation failed: {exc}\n'
                f'Try adjusting --sol-inner/--sol-outer/--phi-ref so that the\n'
                f'inner boundary is in the SOL just outside the LCFS.') from exc


# ══════════════════════════════════════════════════════════════════════════════
# 6.  CONVERT mmesh.nc → EMC3 GRID_3D_DATA + BFIELD_STRENGTH
# ══════════════════════════════════════════════════════════════════════════════

def _convert_mmesh_to_emc3(mmesh_nc_path, geo_dir, nt_pol):
    """
    Convert FLARE unstructured mmesh.nc to EMC3 ASCII geometry files.

    The unstructured mesh stores field lines indexed as iline = ir * srf_polo + ip,
    where srf_polo = nt_pol + 1. Coordinates are in metres; we convert to cm.

    Writes:
      geo_dir/grid3D.dat         — R,Z node arrays (cm) per toroidal plane
      geo_dir/BFIELD_STRENGTH    — |B| (T) per toroidal plane
    Returns:
      (srf_radi, srf_polo, srf_toro, phi_deg)
    """
    import netCDF4

    print(f'\nConverting mmesh.nc → EMC3 geometry files ...')
    with netCDF4.Dataset(mmesh_nc_path, 'r') as nc:
        phi        = np.array(nc['phi'][:])             # (nphi,) degrees
        x_nodes    = np.array(nc['x'][:])               # (nnodes, 2)  R,Z in m
        b_nodes    = np.array(nc['b'][:])               # (nnodes,)    |B| in T
        inode_off  = np.array(nc['inode_offset'][:])    # (nlines,)
        symmetry   = int(nc.symmetry)
        nphi       = nc.dimensions['nphi'].size
        nlines     = nc.dimensions['nlines'].size

    srf_polo = nt_pol + 1          # srf_polo = nt + 1 (poloidal surface nodes)
    srf_radi = nlines // srf_polo  # srf_radi = nlines / srf_polo
    srf_toro = nphi                # srf_toro = number of toroidal planes

    if nlines % srf_polo != 0:
        raise RuntimeError(
            f'nlines={nlines} is not divisible by srf_polo={srf_polo} '
            f'(nt={nt_pol}). Check --nt parameter.')

    zon_radi = srf_radi - 1
    zon_polo = srf_polo - 1
    zon_toro = srf_toro - 1

    print(f'  Mesh: {zon_radi} radial × {zon_polo} poloidal × {zon_toro} toroidal cells')
    print(f'  Nodes: {srf_radi} × {srf_polo} × {srf_toro}  (nlines={nlines})')
    print(f'  Toroidal domain: {phi[0]:.2f} → {phi[-1]:.2f} deg  '
          f'({len(phi)} planes)')

    # allocate output arrays (in cm)
    r_grid = np.zeros((srf_toro, srf_polo, srf_radi))
    z_grid = np.zeros((srf_toro, srf_polo, srf_radi))
    b_grid = np.zeros((srf_toro, srf_polo, srf_radi))

    for ir in range(srf_radi):
        for ip in range(srf_polo):
            iline = ir * srf_polo + ip
            off   = inode_off[iline]
            if ir < srf_radi and off + srf_toro > len(x_nodes):
                raise RuntimeError(
                    f'Node offset out of range for iline={iline}: '
                    f'off={off}, srf_toro={srf_toro}, nnodes={len(x_nodes)}')
            r_grid[:, ip, ir] = x_nodes[off:off + srf_toro, 0] * 100.0  # m→cm
            z_grid[:, ip, ir] = x_nodes[off:off + srf_toro, 1] * 100.0
            b_grid[:, ip, ir] = b_nodes[off:off + srf_toro]

    # write GRID_3D_DATA
    grid3d_path = os.path.join(geo_dir, 'grid3D.dat')
    print(f'  Writing grid3D.dat ...')
    with open(grid3d_path, 'w') as f:
        # header: srf_radi  srf_polo  srf_toro (node counts)
        f.write(f'{srf_radi:8d}{srf_polo:8d}{srf_toro:8d}\n')
        for k in range(srf_toro):
            f.write(f'   {phi[k]:.7f}    \n')
            # R values: npol rows × nrad values
            for ip in range(srf_polo):
                vals = r_grid[k, ip, :]
                f.write(''.join(f'{v:16.5f}' for v in vals) + '\n')
            # Z values
            for ip in range(srf_polo):
                vals = z_grid[k, ip, :]
                f.write(''.join(f'{v:16.5f}' for v in vals) + '\n')

    # write BFIELD_STRENGTH (no header, no phi)
    bfield_path = os.path.join(geo_dir, 'BFIELD_STRENGTH')
    print(f'  Writing BFIELD_STRENGTH ...')
    with open(bfield_path, 'w') as f:
        for k in range(srf_toro):
            for ip in range(srf_polo):
                vals = b_grid[k, ip, :]
                f.write(''.join(f'{v:28.16f}' for v in vals) + '\n')

    return srf_radi, srf_polo, srf_toro, phi, symmetry


def _read_grid3d_dims(grid3d_path):
    """Read (srf_radi, srf_polo, srf_toro, phi_planes) from a FLARE grid3D.dat header."""
    with open(grid3d_path) as f:
        nrad, npol, ntor = (int(x) for x in f.readline().split()[:3])
        phis = []
        per_plane = nrad * npol
        for _ in range(ntor):
            phis.append(float(f.readline().strip()))
            # skip the R-block and Z-block (2 * per_plane values, free format)
            need = 2 * per_plane
            got = 0
            while got < need:
                got += len(f.readline().split())
    return nrad, npol, ntor, np.array(phis), nfp


if FLARE_NATIVE:
    # FLARE already wrote grid3D.dat (+ bfield.dat, input.geo, input.N0G); read dims.
    srf_radi, srf_polo, srf_toro, phi_planes, mmesh_sym = _read_grid3d_dims(GRID3D_FILE)
    print(f'\nFLARE-native EMC3 grid: {srf_radi}×{srf_polo}×{srf_toro} nodes  '
          f'(phi {phi_planes[0]:.1f}→{phi_planes[-1]:.1f}°)')
else:
    srf_radi, srf_polo, srf_toro, phi_planes, mmesh_sym = _convert_mmesh_to_emc3(
        MMESH_FILE, GEO_DIR, args.nt)
zon_radi = srf_radi - 1
zon_polo = srf_polo - 1
zon_toro = srf_toro - 1


# ══════════════════════════════════════════════════════════════════════════════
# 7.  WRITE EMC3 GEOMETRY INPUT FILES
# ══════════════════════════════════════════════════════════════════════════════

def _nsymmetry(nfp_val, stellsym_flag):
    """EMC3 symmetry convention: negative = stellarator symmetric."""
    return -nfp_val if stellsym_flag else nfp_val


nsym_emc3 = _nsymmetry(nfp, stellsym)

# ── .geometry metadata ────────────────────────────────────────────────────────
# FLARE-native writes bfield.dat; the legacy converter writes BFIELD_STRENGTH.
BFIELD_NAME = 'bfield.dat' if FLARE_NATIVE else 'BFIELD_STRENGTH'
# Use absolute paths so the file can be read from any working directory or
# via a symlink (eelab resolves paths relative to the file location, not CWD).
for dot_geo in [os.path.join(GEO_DIR, '.geometry'), os.path.join(RUN_DIR, '.geometry')]:
    with open(dot_geo, 'w') as f:
        f.write('[geometry]\n\n')
        f.write(f'layout: {GEO_DIR}/input.geo\n')
        f.write(f'grid3d: {GEO_DIR}/grid3D.dat\n')
        f.write(f'bfield: {GEO_DIR}/{BFIELD_NAME}\n')
        f.write(f'plates: {GEO_DIR}/PLATES_MAG\n')
        f.write(f'n0g:    {GEO_DIR}/input.n0g\n')
print(f'  Wrote .geometry (geometry/ and run root)')

# ── ADD_SF_N0 (empty additional surfaces file) ─────────────────────────────
add_sf_path = os.path.join(GEO_DIR, 'ADD_SF_N0')
with open(add_sf_path, 'w') as f:
    f.write('0\n')       # zero additional surfaces
print(f'  Wrote ADD_SF_N0 (no additional surfaces)')

# ── PLATES_MAG (empty plate definitions) ──────────────────────────────────
plates_path = os.path.join(GEO_DIR, 'PLATES_MAG')
with open(plates_path, 'w') as f:
    f.write('* magnetic grid plate surfaces (none for simple stellarator SOL)\n')
    f.write('0\n')
print(f'  Wrote PLATES_MAG (no plate surfaces)')

# ── input.geo ────────────────────────────────────────────────────────────────
input_geo_path = os.path.join(GEO_DIR, 'input.geo')

# toroidal surface type codes:
#   type 3 = start of period (symmetric boundary, like phi=0)
#   type 2 = end of period (mirrors type-3 end with stellarator symmetry)
# poloidal surface type codes:
#   type 1 = periodic connection (ip=0 connects to ip=npol)
# radial surface type codes (non-transparent = boundary condition):
#   +1 = CORE (particle/energy source)
#   -1 = VACUUM (absorbing boundary)

input_geo_content = textwrap.dedent(f"""\
    * geometry information for EMC3
    * SYMMETRY {nsym_emc3}
    *--------------------------------
    *** 1. grid resolution
    *--------------------------------
    * number of zones/blocks
    1
    * number of radial, poloidal and toroidal grid points
    {srf_radi:12d}{srf_polo:12d}{srf_toro:12d}
    *--------------------------------
    *** 2. surface definitions
    *--------------------------------
    *** 2.1 non default surface
    * radial
               0
    * poloidal (first and last polodial surfaces are periodic)
               2
               0           0           1
               0    {srf_radi-1:8d}           0    {srf_toro-1:8d}
    {srf_polo-1:12d}           0           1
               0    {srf_radi-1:8d}           0    {srf_toro-1:8d}
    * toroidal (first and last planes: stellarator-symmetric half-period)
               2
               0           0           3
               0    {srf_radi-1:8d}           0    {srf_polo-1:8d}
    {srf_toro-1:12d}           0           2
               0    {srf_radi-1:8d}           0    {srf_polo-1:8d}
    *** 2.2 non transparent surface (Boundary condition must be defined)
    * radial
               2
    * 1: CORE BOUNDARY 1.0
               0           0           1
               0    {srf_polo-1:8d}           0    {srf_toro-1:8d}
    * 2: VACUUM BOUNDARY
    {srf_radi-1:12d}           0          -1
               0    {srf_polo-1:8d}           0    {srf_toro-1:8d}
    * poloidal
               0
    * toroidal
               0
    *** 2.3 plate surface (Bohm Boundary condition)
    * radial
              -1
    * poloidal
              -1
    * toroidal
              -1
    *--------------------------------
    *** 3. physical cell definition
    *--------------------------------
    1\t6
    * run cell check?
    T
    """)

if FLARE_NATIVE:
    # FLARE already wrote a correct input.geo for the structured mesh — keep it.
    print(f'  Using FLARE-native input.geo  '
          f'({zon_radi}×{zon_polo}×{zon_toro} cells, SYMMETRY={nsym_emc3})')
else:
    with open(input_geo_path, 'w') as f:
        f.write(input_geo_content)
    print(f'  Wrote input.geo  '
          f'({zon_radi}×{zon_polo}×{zon_toro} cells, SYMMETRY={nsym_emc3})')

# ── input.n0g ─────────────────────────────────────────────────────────────────
# n_core_cm3 = core density in cm⁻³ (EMC3 uses CGS internally)
n_core_cm3 = args.n_core / 1e6    # m⁻³ → cm⁻³
n_vac_cm3  = 1.0e8                 # background vacuum density
T_core_eV  = args.T_core
T_vac_eV   = 0.1

input_n0g_content = textwrap.dedent(f"""\
    ******** additional geometry and parameters for EIRENE ****
    *--------------------------------
    *** 1. non-transparent surfaces for neutral particles
    *--------------------------------
    * radial (core + vacuum match radial non-transparent surfaces in input.geo)
               2
           0       0      -3
               0    {srf_polo-1:8d}           0    {srf_toro-1:8d}
    {srf_radi-1:8d}       0      -2
               0    {srf_polo-1:8d}           0    {srf_toro-1:8d}
    * poloidal
               0
    * toroidal
               0
    *--------------------------------
    *** 2. DEFINE ADDITIONAL PHYSICAL CELLS FOR NEUTRALS
    *--------------------------------
    *   ZONE  R1    R2    DR    P1    P2    DP    T1    T2    DT
    * ne       Te      Ti        M
               3          {zon_radi * zon_polo}
               2\t1
         0     0    {zon_radi}     1     0   {zon_polo}   1     0    {zon_toro}    1
    {n_core_cm3:.3e}\t{T_core_eV:.1f}\t{T_core_eV:.1f}\t0.00
               2           0
         0     0    {srf_radi}     1     0   {srf_polo}   1     0    {srf_toro}    1
    {n_vac_cm3:.1e}\t{T_vac_eV}\t{T_vac_eV}\t0.00
    *--------------------------------
    *** 3. Neutral Source distribution
    *--------------------------------
    * N0S NS_PLACE  NSSIDE
               0           0          -1
    *--------------------------------
    *** 4. Additional surfaces
    *--------------------------------
    ADD_SF_N0
    *--------------------------------
    *** 5. Neutral gas diagnostics
    *** 5.1. Particle and energy densities for atoms and molecules
               0           0           0           0
    *** 5.2. Flux and spectrum on a given surface
               0
    """)

input_n0g_path = os.path.join(GEO_DIR, 'input.n0g')
if FLARE_NATIVE:
    # FLARE wrote input.N0G — expose it under the lowercase name the run expects.
    src_n0g = os.path.join(GEO_DIR, 'input.N0G')
    if os.path.exists(src_n0g) and os.path.abspath(src_n0g) != os.path.abspath(input_n0g_path):
        shutil.copy(src_n0g, input_n0g_path)
    print(f'  Using FLARE-native input.n0g')
else:
    with open(input_n0g_path, 'w') as f:
        f.write(input_n0g_content)
    print(f'  Wrote input.n0g')


# ══════════════════════════════════════════════════════════════════════════════
# 8.  WRITE SIMULATION INPUT FILES
# ══════════════════════════════════════════════════════════════════════════════

# ── input.par (plasma transport parameters) ──────────────────────────────────
D_cm2s  = args.D_perp * 1e4    # m²/s → cm²/s
chi_cm2s = args.chi_perp * 1e4

# boundary condition at core: total particles sourced → flux-driven
# boundary condition at vacuum: fixed temperature gradient
input_par_content = textwrap.dedent(f"""\
    *-----------------------------------------------------------------------
    *** 4. ion species                                                   ---
    *-----------------------------------------------------------------------
    1
    H        1      1.0
    *-----------------------------------------------------------------------
    *** 5. transport parameters                                          ---
    *-----------------------------------------------------------------------
    * anomalous cross-field particle diffusion [cm**2 s**(-1)]
    {D_cm2s:.6e}
    * anomalous cross-field energy diffusion [cm**2 s**(-1)] for el. and ions
    {chi_cm2s:.6e}    {chi_cm2s:.6e}
    *-----------------------------------------------------------------------
    *** 6. boundary conditions                                           ---
    *-----------------------------------------------------------------------
    *** 6.1 particle transport
    * H ions
    1           {n_core_cm3:.3e}
    2
       1   1   1  0.0
       1   2  -2  3.0
    *** 6.2 energy transport (el. and ions)
    2
       1   1   1  {T_core_eV * 1e3:.1f}  {T_core_eV * 1e3:.1f}
       1   2  -2  4.0  4.0
    *** 6.3 momentum transport
    2
       1   1   1  0.0
       1   2  -2  20000.0
    *-----------------------------------------------------------------------
    *** 7. initial conditions                                            ---
    *-----------------------------------------------------------------------
    30      {T_core_eV:.1f}      {T_core_eV:.1f}
    31    {n_core_cm3:.6e}
    33
    *-----------------------------------------------------------------------
    *** 8. volume sources                                                ---
    *-----------------------------------------------------------------------
    40    41
    42     0
    43     0
    46    47
    """)

with open(os.path.join(SIM_DIR, 'input.par'), 'w') as f:
    f.write(input_par_content)
print(f'  Wrote input.par')

# ── input.num (numerical parameters) ─────────────────────────────────────────
with open(os.path.join(SIM_DIR, 'input.num'), 'w') as f:
    f.write('&Numerics\n  CUMULATIVE_AVERAGE=.false.\n/\n')
print(f'  Wrote input.num')

# ── input.ctr (combined iteration control) ───────────────────────────────────
input_ctr_content = textwrap.dedent("""\
    * Program control
    40    12345
    * iteration block: ENERGY + STREAMING + NEUTRAL
    1      3
    ENERGY
    0    10000    0    0
    0.0    0.5    2e-07    5e-08
    STREAMING
    0    10000    0    0
    0.0    0.2    0.0    5e-08
    NEUTRAL
    0   50000\t0\t0
    0.\t0.2\t0.\t0.
    END
    FIN
    """)

with open(os.path.join(SIM_DIR, 'input.ctr'), 'w') as f:
    f.write(input_ctr_content)
print(f'  Wrote input.ctr')

# ── input_plasma.ctr (plasma-only iteration) ─────────────────────────────────
input_plasma_ctr = textwrap.dedent("""\
    * Program control
    40    12345
    * plasma-only iteration block
    1      2
    ENERGY
    0    10000    0    0
    0.0    0.5    2e-07    5e-08
    STREAMING
    0    10000    0    0
    0.0    0.2    0.0    5e-08
    END
    FIN
    """)

with open(os.path.join(SIM_DIR, 'input_plasma.ctr'), 'w') as f:
    f.write(input_plasma_ctr)

# ── input_neutral.ctr (neutral-only iteration) ───────────────────────────────
input_neutral_ctr = textwrap.dedent("""\
    * Program control
    40    12345
    * neutral-only iteration block
    1      1
    NEUTRAL
    0   50000\t0\t0
    0.\t0.2\t0.\t0.
    END
    FIN
    """)

with open(os.path.join(SIM_DIR, 'input_neutral.ctr'), 'w') as f:
    f.write(input_neutral_ctr)

print(f'  Wrote input_plasma.ctr + input_neutral.ctr')

# ── input.eir (EIRENE configuration — hydrogen plasma, simple recycling) ─────
input_eir_content = textwrap.dedent(f"""\
    *EIRENE configuration for simple H plasma in stellarator SOL
    * T≈{T_core_eV:.0f} eV, n≈{n_core_cm3:.1e} cm⁻³
    *** 1. DATA FOR OPERATING MODE
         0     2  3500 00000     0     0
         0     1     1     1     0     9     0     0     0
    TFFTT FFFFF TFFFF
    *** 2. DATA FOR STANDARD MESH
         2     1     1     1
    T
    FFFFF FFT
        -1     1     0     0     0     0 99000
    F
    FFF
         1     1
      0.0000E 00  1.0000E 02  1.0000E 02
    F
    TFF
         1     0     1
      0.0000E 00  0.0000E 00  1.0000E 00
    F
         1
    F
         0
    *** 3A. DATA FOR NON-DEFAULT STANDARD SURFACES
         4
    * SURFACE No. 1 Periodic (toroidal)
         1     1     1
         4     2     0     0     0     3
    * SURFACE No. 2 REFLECTING (WALL = vacuum boundary)
         1     1     2
         1     2     0     0     0     3
         1
      5.0000E 02  -0.023E 00
      1.0000E 00  1.0000E 00  0.0000E 00  1.0000E 00  0.5000E 00  1.0000E 00
    * SURFACE No. 3 REFLECTING (FIRST SURFACE = core boundary)
         1     1     3
         3     2     0     0     0     3
    * SURFACE No. 4 Stellarator-symmetric toroidal surface
         1     1     4
         4     2     0     0     0     3
    *** 3B. DATA FOR ADDITIONAL SURFACES
         0
    *** 4. DATA FOR SPECIES SPECIFICATION AND ATOMIC PHYSICS MODULE
    * ATOMIC REACTION CARDS  NREACI=
     12
      1 AMJUEL H.4 2.1.5    EI   0  1 0.00000E+00 0.00000E+00 0.00000E+00
      2 AMJUEL H.102.1.5    EI   0  1 0.00000E+00 0.00000E+00 0.00000E+00
      3 AMJUEL H.1 3.1.8    CX   1  1 0.00000E+00 0.00000E+00 0.00000E+00
      3 AMJUEL H.3 3.1.8    CX   1  1 0.00000E+00 0.00000E+00 0.00000E+00
      4 AMJUEL H.4 2.2.9    EI   0  2 0.00000E+00 0.00000E+00 0.00000E+00
      5 AMJUEL H.4 2.2.5    DS   0  2 0.00000E+00 0.00000E+00 0.00000E+00
      6 AMJUEL H.4 2.2.10   DS   0  2 0.00000E+00 0.00000E+00 0.00000E+00
      7 AMJUEL H.4 2.2.11   DS   0  2 0.00000E+00 0.00000E+00 0.00000E+00
      8 AMJUEL H.4 2.2.12   DS   0  2 0.00000E+00 0.00000E+00 0.00000E+00
      9 AMJUEL H.4 2.2.14   DS   0  2 0.00000E+00 0.00000E+00 0.00000E+00
     10 AMJUEL H.8 2.2.14   DS   0  2 0.00000E+00 0.00000E+00 0.00000E+00
     11 AMJUEL H.0 0.3T     EL   1  2 0.00000E+00 0.00000E+00 0.00000E+00
     11 AMJUEL H.1 0.3T     EL   1  2 0.00000E+00 0.00000E+00 0.00000E+00
     11 AMJUEL H.3 0.3T     EL   1  2 0.00000E+00 0.00000E+00 0.00000E+00
     12 AMJUEL H.2 3.2.3    CX   1  2 0.00000E+00 0.00000E+00 0.00000E+00
    * NEUTRAL ATOMS SPECIES CARDS:  NATMI=
    1
     1 H         1  1  1  0  1 -1  0  2
         1   {srf_radi:4d}   {srf_radi-1:4d}     0 30000
     2.00000E+00 0.00000E+00 0.00000E+00 0.00000E+00 0.00000E+00
         3   {srf_radi-1:4d}   {srf_radi-3:4d}   {srf_radi-1:4d}  1001
     0.00000E+00 0.00000E+00 0.00000E+00 0.00000E+00 0.00000E+00
    * NEUTRAL MOLECULES SPECIES CARDS:  NMOLI=
    1
     1 H2        2  2  2  0  1  1  0  5
         4   {srf_radi:4d}   {srf_radi-2:4d}     0     0
    -1.54000E+01 0.00000E+00 0.00000E+00 0.00000E+00 0.00000E+00
         5   {srf_radi:4d}   {srf_radi+6:4d}     0     0
    -1.05000E+01 0.00000E+00 3.00000E+00 3.00000E+00 0.00000E+00
         6   {srf_radi:4d}   {srf_radi-2:4d}   {srf_radi-1:4d}     0
    -2.50000E+01 0.00000E+00 5.00000E+00 5.00000E+00 0.00000E+00
        11   {srf_radi-1:4d}   {srf_radi-1:4d}   {srf_radi-1+1:4d} 01001
     0.00000E+00 0.00000E+00 0.00000E+00 0.00000E+00 0.00000E+00
        12   {srf_radi-1:4d}   {srf_radi-2:4d}   {srf_radi-1+2:4d} 01001
     0.00000E+00 0.00000E+00 0.00000E+00 0.00000E+00 1.00000E+00 0.00000E+00
    * TEST ION SPECIES CARDS:  NIONI=
    1
     1 H2+       2  2  2  1  0 -4  0  3 -1
         7   {srf_radi:4d}   {srf_radi+9:4d}   000 00000
     -1.5500E+01  0.0000E+00  0.2500E+00  0.2500E+00  1.0000E+00  0.0000E+00
         8   {srf_radi:4d}   {srf_radi-2:4d}   {srf_radi-1:4d} 00000
     -1.0500E+01  0.0000E+00  4.3000E+00  4.3000E+00  1.0000E+00  0.0000E+00
         9   {srf_radi:4d}   {srf_radi+6:4d}   000 30300
      1.0000E+01  0.0000E+00  1.0000E+01  0.0000E+00  1.0000E+00  0.0000E+00
    *** 5. DATA FOR PLASMA-BACKGROUND
    * BULK ION SPECIES CARDS:  NPLSI=
    1
     1 H+        1  1  1  1  1 -1  0  0
         6     6     6     8     8     0     0     0     0     0     0     6
    *** 6. DATA FOR GENERAL REFLECTION MODEL
    TF
      1.0000E 00
      1.0000E 00
      1.0000E 00
      1.0000E 00
      2.0000E 00  1.3875E 01  0.6000E 00
    *** 7. DATA FOR PRIMARY SOURCES OF NEUTRALS
         1
         1
      1.0000E 00
    * PURE recycl. SOURCE, SPECIES Ipls=1: H+, STD. SURFACE 2, e0=0.5eV
    FFFFF
     10000 10001     2     1
      1.0000E+00
    FFFTF
         1
    FFTFF
         1
         1     1     4
      1.0000E 00 -1.2000E 02  0.0000E 00  0.0000E 00  1.0000E 03
         0     1
      5.1194E+02  1.3717E+02  9.0000E+01  0.0000E-01  0.0000E-01  1.0000E-00
      2.5000E 00  3.0000E 00
      1.0000E 00  0.0000E 00
    *** 8. ADDITIONAL DATA FOR SPECIFIC ZONES
         0
    *** 9. DATA FOR STATISTICS AND NONANALOG METHODS
    FFFFF FFFF
         0
         0     0
      1.0000E 04  1.0000E-08  1.0000E-15
      2.0000E 00  0.0000E 00  0.0000E 00  0.0000E 00
    * CARDS FOR EMPIRICAL STANDARD DEVIATION
         0     0     0
    *** 10. DATA FOR ADDITIONAL VOLUME AND SURFACE AVERAGED TALLIES
         1     0     0     0     0     0
    ** 10A. ADDITIONAL VOLUME AVERAGED TRACKLENGTH TALLIES
         1     0     0     1
    charge exchange rate
    1. atomic species       1/s
    ** 10B-10E: none
    *** 11. DATA FOR NUMERICAL AND GRAPHICAL OUTPUT
    FTFFF FFFTT FFFFF TTTTT FFFFF FFFFF FFFF
    TFFF
         0
         1
        -4     0     0     0     0    72
    FFFFF FFFFF FFFFF F
         1    {srf_toro:4d}     1     1     1     1     1     1     1
    F
    F
    F
    F
    F
    F
    F
    F
      2.5000E 01  2.5000E 01  0.0000E 01  0.0000E 01
      3.0000E 01  6.0000E 01  3.0000E 01  6.0000E 01  9.0000E 01  9.0000E 01
      9.0000E 01  9.0000E 01
         1     0     0     0     0     0     0     0     0     0     1
         0
    *** 12. DATA FOR DIAGNOSTIC MODULE
         0     0
    *** 13. DATA FOR NONLINEAR AND/OR TIME DEPENDENT MODE
         0
    *** 14. DATA FOR INTERFACING SUBROUTINE "INFUSR"
         0     0     4
         0
    """)

with open(os.path.join(SIM_DIR, 'input.eir'), 'w') as f:
    f.write(input_eir_content)
print(f'  Wrote input.eir')

# ── copy input.n0g to sim dir as well (needed by eelab/emc3_eirene) ───────────
shutil.copy(os.path.join(GEO_DIR, 'input.n0g'), os.path.join(SIM_DIR, 'input.n0g'))
print(f'  Copied input.n0g to sim dir')

# ── ADD_SF_N0 in sim dir ──────────────────────────────────────────────────────
shutil.copy(add_sf_path, os.path.join(SIM_DIR, 'ADD_SF_N0'))


# ══════════════════════════════════════════════════════════════════════════════
# 9.  WRITE SBATCH SCRIPT
# ══════════════════════════════════════════════════════════════════════════════

sbatch_path = os.path.join(RUN_DIR, 'run_emc3_eirene.sbatch')
sbatch_content = textwrap.dedent(f"""\
    #!/bin/bash
    #SBATCH --job-name=emc3e_{config_tag[:12]}
    #SBATCH --output={LOG_DIR}/run_%j.out
    #SBATCH --error={LOG_DIR}/run_%j.err
    #SBATCH --chdir={SIM_DIR}
    #SBATCH --partition=compute
    #SBATCH --nodes=1
    #SBATCH --ntasks={args.ntasks}
    #SBATCH --mem={args.sim_mem}
    #SBATCH --time={args.time}

    source {CONDA_SH}
    conda activate {ENV_EMC3}

    export LD_LIBRARY_PATH="{ENV_EMC3}/lib64:$LD_LIBRARY_PATH"
    export EIRENE_DB="{ENV_EMC3}/share/eirene"

    echo "Run directory : {RUN_DIR}"
    echo "Geometry dir  : {GEO_DIR}"
    echo "Simulation dir: {SIM_DIR}"
    echo "MPI tasks     : {args.ntasks}   MEM: {args.sim_mem}"
    echo "Started       : $(date)"

    # --- create fort.N symlinks expected by emc3_eirene ---
    # geometry files (read directly by filename from CWD=sim/)
    ln -sfn {GEO_DIR}/grid3D.dat       GRID_3D_DATA
    ln -sfn {GEO_DIR}/{BFIELD_NAME}    BFIELD_STRENGTH
    ln -sfn {GEO_DIR}/PLATES_MAG       PLATES_MAG
    # geometry layout and input files via fort.N
    ln -sfn {GEO_DIR}/input.geo        fort.1
    ln -sfn {SIM_DIR}/input.par        fort.2
    ln -sfn {SIM_DIR}/input.ctr        fort.3
    ln -sfn {SIM_DIR}/input.n0g        fort.4
    ln -sfn {SIM_DIR}/input.eir        fort.50
    # output directories
    mkdir -p EMC3_OUTPUT EIRENE_OUTPUT

    mpirun -n $SLURM_NTASKS emc3_eirene

    status=$?
    echo "Finished: $(date)  exit=$status"

    # expose outputs at run-root level so eelab Simulation(run_dir) finds them
    if [ $status -eq 0 ]; then
        ln -sfn {SIM_DIR}/EMC3_OUTPUT   {RUN_DIR}/EMC3_OUTPUT   2>/dev/null || true
        ln -sfn {SIM_DIR}/EIRENE_OUTPUT {RUN_DIR}/EIRENE_OUTPUT 2>/dev/null || true
        ln -sfn {SIM_DIR}/input.par     {RUN_DIR}/input.par     2>/dev/null || true
        echo "eelab symlinks created at run root."
    fi

    exit $status
    """)

with open(sbatch_path, 'w') as f:
    f.write(sbatch_content)
os.chmod(sbatch_path, 0o755)
print(f'\nWrote sbatch script: {sbatch_path}')


# ══════════════════════════════════════════════════════════════════════════════
# 10.  SUMMARY + OPTIONAL SUBMIT
# ══════════════════════════════════════════════════════════════════════════════

print(f'\n{"═"*64}')
print(f'  EMC3-EIRENE setup complete')
print(f'{"─"*64}')
print(f'  Design        : {os.path.basename(JSON_PATH)}  (nfp={nfp})')
print(f'  Vessel        : {os.path.basename(VESSEL_FILE)}')
print(f'  Grid          : {zon_radi}×{zon_polo}×{zon_toro} cells  '
      f'({srf_radi}×{srf_polo}×{srf_toro} nodes)')
print(f'  Toroidal span : {phi_planes[0]:.1f}°–{phi_planes[-1]:.1f}°  '
      f'(SYMMETRY={nsym_emc3})')
print(f'  D⊥ = {args.D_perp} m²/s,  χ⊥ = {args.chi_perp} m²/s')
print(f'  n_core = {args.n_core:.1e} m⁻³,  T_core = {args.T_core} eV')
print(f'{"─"*64}')
print(f'  Run directory : {RUN_DIR}')
print(f'  Submit with   : sbatch {sbatch_path}')
print(f'{"═"*64}\n')

if args.submit:
    print('Submitting job ...')
    result = subprocess.run(['sbatch', sbatch_path], capture_output=True, text=True)
    print(result.stdout.strip())
    if result.returncode != 0:
        print(f'ERROR: {result.stderr.strip()}', file=sys.stderr)
        sys.exit(result.returncode)
