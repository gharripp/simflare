#!/usr/bin/env python3
"""
Compute one phi slice of the connection-length grid and persist the result.

Designed to run as a SLURM array job via connection_length_grid_array.sbatch.
Each array task handles exactly one phi slice for one config.  After all tasks
finish, run connection_length_grid_plot.py to assemble the 3×3 PNG.

Single-config mode (--array=0-8, phi_idx = SLURM_ARRAY_TASK_ID):
    python scripts/connection_length_grid_compute.py \\
        --json /path/to/design_opt_final.json \\
        --phi_idx ${SLURM_ARRAY_TASK_ID}

Dataset mode (--array=0-N*n_phi-1, decode both indices from task ID):
    python scripts/connection_length_grid_compute.py \\
        --dataset /path/to/dataset \\
        --config_idx $((SLURM_ARRAY_TASK_ID / N_PHI)) \\
        --phi_idx    $((SLURM_ARRAY_TASK_ID % N_PHI))

Output:
    output/connection_length_grid/<entry>/phi_data/
        phi<IDX>_n<N_PHI>_nr<NR>_nz<NZ>_nphi<NPHI>.dat
"""

import argparse
import os
import shutil
import sys
import tempfile

import numpy as np

# ── paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT   = os.path.dirname(SCRIPT_DIR)
DATA_DIR    = os.path.join(os.path.dirname(REPO_ROOT), 'data')
OUTPUT_BASE = os.path.join(REPO_ROOT, 'output', 'connection_length_grid')

# ── argument parsing ──────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--json',       default=None, metavar='FILE',
                    help='Path to design_opt_final.json (single-config mode)')
parser.add_argument('--dataset',    default=None, metavar='DIR',
                    help='Dataset root dir (multi-config mode); requires --config_idx')
parser.add_argument('--config_idx', type=int, default=0, metavar='INT',
                    help='Config index within dataset (default 0; ignored with --json)')
parser.add_argument('--phi_idx',    type=int, required=True, metavar='INT',
                    help='Phi slice index 0…n_phi-1 (set to SLURM_ARRAY_TASK_ID or decoded)')
parser.add_argument('--vessel', default='extended',
                    choices=['extended', 'origami', 'big_torus', 'even_bigger_torus', 'json'],
                    help='Vessel boundary (default: extended); "json" extracts PillPipeSDF from the config JSON')
parser.add_argument('--res',    type=int,   default=128, metavar='N',
                    help='R-Z grid resolution N×N (default: 128)')
parser.add_argument('--maxlen', type=float, default=50.0, metavar='M',
                    help='Max field-line length [m] (default: 50)')
parser.add_argument('--nr',     type=int,   default=128,
                    help='Mgrid radial points (default: 128)')
parser.add_argument('--nz',     type=int,   default=128,
                    help='Mgrid z points (default: 128)')
parser.add_argument('--nphi',   type=int,   default=64,
                    help='Mgrid toroidal planes per field period (default: 64)')
parser.add_argument('--n_phi',  type=int,   default=9,
                    help='Total phi slices spanning 0→π/2 (must match plot script; default: 9)')
parser.add_argument('--phi_min_deg', type=float, default=0.0,
                    help='First toroidal slice angle in degrees (default: 0)')
parser.add_argument('--phi_max_deg', type=float, default=90.0,
                    help='Last toroidal slice angle in degrees (default: 90)')
parser.add_argument('--r_min', type=float, default=None,
                    help='Optional lower R bound for the traced R-Z grid [m]')
parser.add_argument('--r_max', type=float, default=None,
                    help='Optional upper R bound for the traced R-Z grid [m]')
parser.add_argument('--z_min', type=float, default=None,
                    help='Optional lower Z bound for the traced R-Z grid [m]')
parser.add_argument('--z_max', type=float, default=None,
                    help='Optional upper Z bound for the traced R-Z grid [m]')
parser.add_argument('--stellarator_symmetry', choices=['auto', 'true', 'false'], default='auto',
                    help='Wall stellarator-symmetry flag for FLARE boundary '
                         '(default: auto from simsopt surface)')
parser.add_argument('--no_skip', action='store_true',
                    help='Recompute even if the .dat already exists')
args = parser.parse_args()

if args.phi_idx < 0 or args.phi_idx >= args.n_phi:
    sys.exit(f'--phi_idx {args.phi_idx} out of range 0…{args.n_phi - 1}')

if args.vessel != 'json':
    VESSEL_FILE = os.path.join(DATA_DIR, 'boundries',
                               f'{args.vessel}_vessel.kisslinger')
    if not os.path.isfile(VESSEL_FILE):
        sys.exit(f'Vessel file not found: {VESSEL_FILE}')
else:
    VESSEL_FILE = None  # resolved from JSON after it is loaded
if args.phi_max_deg <= args.phi_min_deg:
    sys.exit('--phi_max_deg must be greater than --phi_min_deg')
zoom_values = [args.r_min, args.r_max, args.z_min, args.z_max]
if any(v is not None for v in zoom_values):
    if not all(v is not None for v in zoom_values):
        sys.exit('--r_min, --r_max, --z_min, and --z_max must be supplied together')
    if args.r_max <= args.r_min:
        sys.exit('--r_max must be greater than --r_min')
    if args.z_max <= args.z_min:
        sys.exit('--z_max must be greater than --z_min')

PHI_DEG = np.linspace(args.phi_min_deg, args.phi_max_deg, args.n_phi)
PHI_RAD = np.radians(PHI_DEG)
phi_rad = PHI_RAD[args.phi_idx]
phi_deg = PHI_DEG[args.phi_idx]

phi_range_tag = ''
if not (np.isclose(args.phi_min_deg, 0.0) and np.isclose(args.phi_max_deg, 90.0)):
    phi_range_tag = f'_phi{args.phi_min_deg:g}-{args.phi_max_deg:g}'
zoom_tag = ''
if args.r_min is not None:
    zoom_tag = (f'_zoomR{args.r_min:g}-{args.r_max:g}'
                f'_Z{args.z_min:g}-{args.z_max:g}')
res_tag = (f'{args.vessel}_maxlen{args.maxlen:g}_res{args.res}_nr{args.nr}'
           f'_nz{args.nz}_nphi{args.nphi}{phi_range_tag}{zoom_tag}')
dat_tag = f'phi{args.phi_idx:02d}_n{args.n_phi}_{res_tag}'

# ── resolve which config to process ──────────────────────────────────────────
if args.json:
    json_abs = os.path.abspath(args.json)
    if not os.path.isfile(json_abs):
        sys.exit(f'JSON not found: {json_abs}')
    config_path = os.path.dirname(json_abs)
else:
    dataset_dir = args.dataset or os.path.join(DATA_DIR,
                  'archive_may13', 'all_in_one_array', 'output')
    all_entries = sorted(
        os.path.join(dataset_dir, e)
        for e in os.listdir(dataset_dir)
        if os.path.isdir(os.path.join(dataset_dir, e))
           and os.path.isfile(os.path.join(dataset_dir, e, 'design_opt_final.json'))
    )
    if not all_entries:
        sys.exit(f'No config dirs found in {dataset_dir}')
    if args.config_idx >= len(all_entries):
        sys.exit(f'--config_idx {args.config_idx} out of range '
                 f'(0…{len(all_entries) - 1}; {len(all_entries)} configs found)')
    config_path = all_entries[args.config_idx]

entry     = os.path.basename(config_path)
json_path = os.path.abspath(args.json) if args.json else os.path.join(config_path, 'design_opt_final.json')
# each phi slice gets its own subdirectory so slice.dat and slice.grid stay together
# (Dataset.loadtxt resolves slice.grid relative to the .dat file's directory)
slice_dir = os.path.join(OUTPUT_BASE, entry, 'phi_data', dat_tag)
dat_out   = os.path.join(slice_dir, 'slice.dat')

print(f'Config   : {entry}')
print(f'Phi slice: {args.phi_idx}/{args.n_phi - 1}  '
      f'({phi_rad:.4f} rad = {phi_deg:.2f}°)')
print(f'Output   : {dat_out}')

if not args.no_skip and os.path.isfile(dat_out):
    print('[skip] .dat already exists — pass --no_skip to recompute')
    sys.exit(0)

# ── imports ───────────────────────────────────────────────────────────────────
from simsopt._core import load as simsopt_load
from simsopt.geo   import SurfaceXYZTensorFourier
from flare         import model, tasks
from moose.data    import Dataset
from moose.grids   import R3grid
from moose.tools   import remove_nodes2d
from moose.geometry import Polygon2d
from moose.geometry.surfaces.torosurf import Torosurf

# ── load simsopt JSON ─────────────────────────────────────────────────────────
print('Loading JSON ...')
data    = simsopt_load(json_path)
bs_surf = data[0][0] if isinstance(data[0], (list, tuple)) else data[0]
bs   = bs_surf.biotsavart
surf = bs_surf.surface
nfp  = surf.nfp
print(f'  nfp={nfp},  mpol={surf.mpol}  ntor={surf.ntor}')

# High-resolution LCFS surface, sampled densely in the *parameter* phi.  NOTE:
# for a SurfaceXYZTensorFourier the toroidal quadpoint is a parameter, NOT the
# cylindrical angle — the map (quadpoints_phi -> arctan2(y,x)) is nonlinear, so a
# fixed quadpoint index is neither the requested cylindrical phi nor a clean
# constant-phi cut.  lcfs_rz_at_phi() therefore extracts a true constant-phi
# contour by picking, per theta, the densely-sampled node whose cylindrical angle
# is closest to the requested phi.
_LCFS_NPHI = 2048
_LCFS_NTHETA = 256
surf_hi = SurfaceXYZTensorFourier(
    mpol=surf.mpol, ntor=surf.ntor, nfp=surf.nfp, stellsym=surf.stellsym,
    quadpoints_phi=np.linspace(0, 1, _LCFS_NPHI, endpoint=False),
    quadpoints_theta=np.linspace(0, 1, _LCFS_NTHETA, endpoint=False))
surf_hi.x = surf.x.copy()
_lcfs_gamma = surf_hi.gamma()                                      # (NPHI, NTHETA, 3)
_lcfs_R   = np.hypot(_lcfs_gamma[:, :, 0], _lcfs_gamma[:, :, 1])
_lcfs_Z   = _lcfs_gamma[:, :, 2]
_lcfs_cyl = np.degrees(np.arctan2(_lcfs_gamma[:, :, 1],
                                  _lcfs_gamma[:, :, 0])) % 360.0    # cylindrical angle


def lcfs_rz_at_phi(phi_deg):
    """True constant-phi LCFS contour (R, Z) at cylindrical angle phi_deg."""
    target = phi_deg % 360.0
    dphi = np.abs((_lcfs_cyl - target + 180.0) % 360.0 - 180.0)    # (NPHI, NTHETA)
    k = np.argmin(dphi, axis=0)                                    # nearest node per theta
    th = np.arange(_LCFS_NTHETA)
    return _lcfs_R[k, th], _lcfs_Z[k, th]

# ── vessel: bounds for mgrid domain ──────────────────────────────────────────
if args.vessel == 'json':
    sys.path.insert(0, SCRIPT_DIR)
    from vessel_utils import vessel_kisslinger_from_json
    vessel_name = 'vessel_from_json'
    if phi_range_tag:
        vessel_name += phi_range_tag
    vessel_ks = os.path.join(OUTPUT_BASE, entry, f'{vessel_name}.kisslinger')
    if not os.path.isfile(vessel_ks):
        os.makedirs(os.path.dirname(vessel_ks), exist_ok=True)
        vessel_kisslinger_from_json(data, vessel_ks,
                                    phi_min_deg=args.phi_min_deg,
                                    phi_max_deg=args.phi_max_deg)
    VESSEL_FILE = vessel_ks

vessel = Torosurf.loadtxt(VESSEL_FILE, units='cm')
vc0 = vessel.rzslice(0.0, units='m').nodes
mgrid_margin = 0.10
Rlo0, Rhi0 = vc0[:, 0].min(), vc0[:, 0].max()
Zlo0, Zhi0 = vc0[:, 1].min(), vc0[:, 1].max()
rmin = Rlo0 - mgrid_margin * (Rhi0 - Rlo0);  rmax = Rhi0 + mgrid_margin * (Rhi0 - Rlo0)
zmin = Zlo0 - mgrid_margin * (Zhi0 - Zlo0);  zmax = Zhi0 + mgrid_margin * (Zhi0 - Zlo0)

# ── compute and trace in an isolated tmpdir ───────────────────────────────────
with tempfile.TemporaryDirectory(prefix='cl_compute_') as tmpdir:
    orig_cwd = os.getcwd()
    os.chdir(tmpdir)

    # generate mgrid
    print(f'Generating mgrid  (nr={args.nr}, nz={args.nz}, nphi={args.nphi}) ...',
          end='', flush=True)
    bs.to_mgrid('mgrid.nc', nr=args.nr, nz=args.nz, nphi=args.nphi,
                rmin=rmin, rmax=rmax, zmin=zmin, zmax=zmax, nfp=nfp)
    print('  done')

    # vessel contour at this phi
    vessel_contour = vessel.rzslice(phi_deg, units='m')
    vc = vessel_contour.nodes
    Rlo_s, Rhi_s = vc[:, 0].min(), vc[:, 0].max()
    Zlo_s, Zhi_s = vc[:, 1].min(), vc[:, 1].max()
    gmargin = 0.05
    Rlo_g = Rlo_s - gmargin * (Rhi_s - Rlo_s);  Rhi_g = Rhi_s + gmargin * (Rhi_s - Rlo_s)
    Zlo_g = Zlo_s - gmargin * (Zhi_s - Zlo_s);  Zhi_g = Zhi_s + gmargin * (Zhi_s - Zlo_s)
    if args.r_min is not None:
        Rlo_g, Rhi_g = args.r_min, args.r_max
        Zlo_g, Zhi_g = args.z_min, args.z_max

    # LCFS polygon (true constant-phi contour — see lcfs_rz_at_phi above)
    lcfs_polygon = None
    try:
        lcfs_r, lcfs_z = lcfs_rz_at_phi(phi_deg)
        lcfs_polygon = Polygon2d(np.column_stack([lcfs_r, lcfs_z]))
    except Exception as e:
        print(f'  LCFS warning: {e}')

    # R-Z grid
    r_pts  = np.linspace(Rlo_g, Rhi_g, args.res)
    z_pts  = np.linspace(Zlo_g, Zhi_g, args.res)
    rzmesh = R3grid.rzmesh(r_pts, z_pts, phi_deg)
    rzmesh.domain = remove_nodes2d(rzmesh.domain,
                                   remove_inside=lcfs_polygon,
                                   remove_outside=vessel_contour)
    n_nodes = rzmesh.domain.nodes.shape[0]
    rzmesh.savetxt('slice.grid')

    # flare model + trace
    if args.stellarator_symmetry == 'auto':
        wall_stellsym = bool(getattr(surf, 'stellsym', False))
    else:
        wall_stellsym = args.stellarator_symmetry == 'true'
    boundary = {'wall': model.Torosurf(VESSEL_FILE,
                                       stellarator_symmetry=wall_stellsym,
                                       units='cm')}
    equi3d   = model.Equi3d_Mgrid('mgrid.nc', amplitudes=np.ones(1))
    model.init(boundary, equi3d)

    print(f'Tracing  phi={phi_deg:.2f}°   {n_nodes:,} nodes ...', end='', flush=True)
    tasks.fieldline_connection('slice.grid', args.maxlen,
                               output='slice.dat', ierr=True)
    print('  done')

    # persist result — copy both files so Dataset.loadtxt can find slice.grid
    os.makedirs(slice_dir, exist_ok=True)
    shutil.copy2('slice.dat',  os.path.join(slice_dir, 'slice.dat'))
    shutil.copy2('slice.grid', os.path.join(slice_dir, 'slice.grid'))
    os.chdir(orig_cwd)

print(f'Saved → {slice_dir}/')
