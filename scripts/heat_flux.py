#!/usr/bin/env python3
"""
Compute and plot heat flux on plasma-facing components from a simsopt
archive JSON.  Uses firefly's heat_load_proxy for fast proxy calculations
based on finite flux tube field-line reconstruction.

Run with the simflare conda environment:
    conda run -n simflare python3 scripts/heat_flux.py \\
        --json data/archive_may13/all_in_one_array/output/<dir>/design_opt_final.json

    conda run -n simflare python3 scripts/heat_flux.py --json data/pf_star_flake/design_tmp.json --n0 1e19 --T0 10 --chi 1.0 --nparticles 50000 --nr 128 --nz 128 --nphi 64

Physical parameters for heat_load_proxy:
    n0          Background plasma density [m**-3]        (default: 1e19)
    T0          Background plasma temperature [eV]        (default: 10)
    chi         Cross-field heat diffusion [m**2/m]      (default: 1.0)
    nparticles  Number of Monte Carlo particles           (default: 50000)

Magnetic mesh parameters (firefly):
    nt          Poloidal points in flux tube mesh         (default: 36)
    np-mesh     Toroidal points per field period          (default: 180)
    delta-r     Radial step between flux tube layers [m]  (default: 0.005)
    sol-inner   Inner SOL offset from LCFS [m]           (default: 0.002)
    sol-outer   Outer SOL offset from LCFS [m]           (default: 0.005)
    phi-ref     Reference toroidal angle for inner boundary [deg] (default: 0)
"""

import argparse
import os
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ── flare imports ─────────────────────────────────────────────────────────────
from flare        import model, tasks
from flare        import mmesh as flare_mmesh
from moose.data   import Dataset
from moose.geometry import Polygon2d, Hypersurf3d
from moose.geometry.surfaces.torosurf import Torosurf

# ── firefly imports ────────────────────────────────────────────────────────────
from firefly        import geometry as firefly_geometry
from firefly        import tasks    as firefly_tasks

# ── simsopt imports ────────────────────────────────────────────────────────────
from simsopt._core import load as simsopt_load
from simsopt.geo   import SurfaceXYZTensorFourier

import matplotlib as mpl

# ── paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.dirname(SCRIPT_DIR)
DATA_DIR   = os.path.join(os.path.dirname(REPO_ROOT), 'data')

# ── argument parsing ──────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--json',        required=True, metavar='FILE',
                    help='Path to simsopt archive JSON (design_opt_final.json)')
parser.add_argument('--vessel',      default='json',
                    choices=['json', 'extended', 'origami', 'big_torus', 'even_bigger_torus'],
                    help='Vessel source: "json" reads vessel SDF from JSON (default)')
# Physical parameters
parser.add_argument('--n0',          type=float, default=1e19,
                    help='Background plasma density [m**-3] (default: 1e19)')
parser.add_argument('--T0',          type=float, default=10.0,
                    help='Background plasma temperature [eV] (default: 10)')
parser.add_argument('--chi',         type=float, default=1.0,
                    help='Cross-field heat diffusion coefficient [m**2/m] (default: 1.0)')
parser.add_argument('--nparticles',  type=int,   default=50000,
                    help='Number of Monte Carlo particles (default: 50000)')
parser.add_argument('--tau',         type=float, default=5e-7,
                    help='Time step for particle tracing [s] (default: 5e-7)')
# Mgrid parameters (same as connection_length.py)
parser.add_argument('--nr',          type=int,   default=128,
                    help='Mgrid radial points (default: 128)')
parser.add_argument('--nz',          type=int,   default=128,
                    help='Mgrid z points (default: 128)')
parser.add_argument('--nphi',        type=int,   default=64,
                    help='Mgrid toroidal planes per field period (default: 64)')
# Firefly mesh parameters
parser.add_argument('--nt',          type=int,   default=36,
                    help='Poloidal points in flux tube mesh (default: 36)')
parser.add_argument('--np-mesh',     type=int,   default=180, dest='np_mesh',
                    help='Toroidal points per field period for mmesh (default: 180)')
parser.add_argument('--delta-r',     type=float, default=0.005, dest='delta_r',
                    help='Radial step between flux tube layers [m] (default: 0.005)')
parser.add_argument('--sol-inner',   type=float, default=0.002, dest='sol_inner',
                    help='Inner SOL starting offset from LCFS [m] (default: 0.002)')
parser.add_argument('--sol-outer',   type=float, default=0.005, dest='sol_outer',
                    help='Outer SOL starting offset from LCFS [m] (default: 0.005)')
parser.add_argument('--phi-ref',     type=float, default=0.0,
                    help='Reference toroidal angle for inner boundary [deg] (default: 0)')
# Output resolution
parser.add_argument('--dphi',        type=float, default=0.5,
                    help='Toroidal resolution for heat flux output mesh [deg] (default: 0.5)')
parser.add_argument('--dl',          type=float, default=0.01,
                    help='Output mesh resolution along PFC [m] (default: 0.01)')
args = parser.parse_args()

JSON_PATH   = os.path.abspath(args.json)
VESSEL_FILE = (None if args.vessel == 'json' else
               os.path.join(DATA_DIR, 'boundries', f'{args.vessel}_vessel.kisslinger'))

# ── output directory ───────────────────────────────────────────────────────────
config_tag = os.path.basename(os.path.dirname(JSON_PATH))
file_tag   = (f'n0={args.n0:.0e}_T0={args.T0:.0f}eV_chi={args.chi:.1f}'
              f'_N{args.nparticles}_vessel-{args.vessel}')
OUTPUT_DIR = os.path.join(REPO_ROOT, 'output', 'heat_flux', config_tag)
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f'Output directory: {OUTPUT_DIR}')

shutil.copy(JSON_PATH, os.path.join(OUTPUT_DIR, os.path.basename(JSON_PATH)))
print(f'Copied: {os.path.basename(JSON_PATH)}')

# ── vessel CSV→Kisslinger conversion (same helper as connection_length.py) ────
def _ensure_kisslinger(path, out_dir):
    with open(path) as fh:
        first_line = fh.readline()
    if ',' not in first_line:
        return path, 'cm'
    out = os.path.join(out_dir,
                       os.path.splitext(os.path.basename(path))[0] + '_ks.kisslinger')
    if not os.path.exists(out):
        df      = pd.read_csv(path)
        phi_vals = sorted(df['Phi_Deg'].unique())
        nphi    = len(phi_vals)
        npts    = int(df.groupby('Phi_Deg').size().iloc[0])
        # half-period file used with stellarator_symmetry=True → nfp = 180/phi_max
        nfp_v   = round(180.0 / phi_vals[-1]) if phi_vals[-1] > 0 else 1
        name    = os.path.splitext(os.path.basename(path))[0]
        df_s    = df.sort_values(['Phi_Deg', 'Point_Index'])
        r_cm    = df_s['R_mm'].values / 10.0
        z_cm    = df_s['Z_mm'].values / 10.0
        with open(out, 'w') as fh:
            # npts+1: last point repeats the first to close the polygon for FLARE's is_closed() check
            fh.write(f'{name}\n{nphi} {npts + 1} {nfp_v} 0.0 0.0\n')
            for i, phi in enumerate(phi_vals):
                fh.write(f'{phi:.3f}\n')
                sl = slice(i * npts, (i + 1) * npts)
                r_sl = r_cm[sl]
                z_sl = z_cm[sl]
                lines = '\n'.join(
                    f'  {r:.10f} {z:.10f}' for r, z in zip(
                        np.append(r_sl, r_sl[0]), np.append(z_sl, z_sl[0])))
                fh.write(lines + '\n')
    return out, 'cm'

if VESSEL_FILE is not None:
    VESSEL_FILE, VESSEL_UNITS = _ensure_kisslinger(VESSEL_FILE, OUTPUT_DIR)

# ── helpers for JSON vessel SDF (shared with connection_length.py) ─────────────
_SDF_CLASSES = {'PillPipeSDF', 'RennaissanceSDF', 'TorusSDF', 'VariableOrigamiTorusSDF'}

def _find_vessel_sdf(simsopt_data):
    for item in simsopt_data:
        if not isinstance(item, (list, tuple)):
            item = [item]
        for obj in item:
            if type(obj).__name__ in _SDF_CLASSES:
                return obj
    return None

def _sdf_bounds(pp):
    cls = type(pp).__name__
    pad = 0.05
    if cls == 'PillPipeSDF':
        bx, by, r, rr = pp.local_full_x
        R_max = np.sqrt((bx + rr + pad)**2 + (by + rr + pad)**2)
        return 0.001, R_max, rr + pad * 2, 2
    elif cls == 'RennaissanceSDF':
        d1, d2, rr = pp.local_full_x
        d = max(d1, d2)
        R_max = np.sqrt(2) * (d + rr + pad)
        return 0.001, R_max, rr + pad * 2, 2
    elif cls == 'TorusSDF':
        r, R = pp.local_full_x
        return max(0.001, R - r - pad), R + r + pad, r + pad * 2, 1
    elif cls == 'VariableOrigamiTorusSDF':
        R_0     = float(pp.local_full_x[0])
        r_0     = float(pp.local_full_x[1])
        kappa_0 = abs(float(pp.local_full_x[2]))
        r_eff   = r_0 * max(kappa_0, 1.0)   # largest cross-section half-extent
        return max(0.001, R_0 - r_0 - pad), R_0 + r_0 + pad, r_eff + pad * 2, pp.nfp
    raise RuntimeError(f'Unknown vessel SDF class: {cls}')

def _sdf_rzcontour(pp, phi_deg_val, grid_res=512):
    R_min, R_max, Z_max, _ = _sdf_bounds(pp)
    phi_rad_val = np.radians(phi_deg_val)
    R_g = np.linspace(R_min, R_max, grid_res).astype(np.float32)
    Z_g = np.linspace(-Z_max, Z_max, grid_res).astype(np.float32)
    RR, ZZ = np.meshgrid(R_g, Z_g)
    XX = (RR * np.cos(phi_rad_val)).astype(np.float32)
    YY = (RR * np.sin(phi_rad_val)).astype(np.float32)
    sdf_vals = pp.eval(XX, YY, ZZ)
    fig_c = mpl.figure.Figure()
    cs = fig_c.add_subplot(111).contour(R_g, Z_g, sdf_vals, levels=[0.0])
    segs = cs.allsegs[0]
    if not segs:
        raise RuntimeError(f'{type(pp).__name__}: no vessel contour at phi={phi_deg_val:.2f}°')
    return max(segs, key=len)

def _sdf_to_kisslinger(pp, out_path, n_phi=64, n_pts=256, grid_res=400):
    if os.path.exists(out_path):
        print(f'  Using cached JSON vessel Kisslinger: {os.path.basename(out_path)}')
        return out_path
    cls = type(pp).__name__
    R_min, R_max, Z_max, nfp_v = _sdf_bounds(pp)
    phi_deg_range = 360.0 / nfp_v
    # endpoint=True so the last plane is exactly at phi_deg_range (= dphi or dphi/2).
    # FLARE's firstwall_rzslice check requires phiU == dphi or dphi/2 exactly.
    phi_vals_ks = np.linspace(0, phi_deg_range, n_phi)
    print(f'  Generating Kisslinger from JSON {cls}  '
          f'({n_phi} planes × {n_pts} pts, nfp={nfp_v}) ...')
    R_g = np.linspace(R_min, R_max, grid_res).astype(np.float32)
    Z_g = np.linspace(-Z_max, Z_max, grid_res).astype(np.float32)
    RR, ZZ = np.meshgrid(R_g, Z_g)
    fig_c = mpl.figure.Figure()
    ax_c  = fig_c.add_subplot(111)
    with open(out_path, 'w') as fh:
        fh.write(f'vessel_from_json\n{n_phi} {n_pts} {nfp_v} 0.0 0.0\n')
        for phi_dv in phi_vals_ks:
            phi_rv = np.radians(phi_dv)
            XX = (RR * np.cos(phi_rv)).astype(np.float32)
            YY = (RR * np.sin(phi_rv)).astype(np.float32)
            sdf_v = pp.eval(XX, YY, ZZ)
            ax_c.cla()
            cs = ax_c.contour(R_g, Z_g, sdf_v, levels=[0.0])
            segs = cs.allsegs[0]
            if not segs:
                raise RuntimeError(f'{cls}: no contour at phi={phi_dv:.2f}°')
            seg = max(segs, key=len)
            dl    = np.hypot(np.diff(seg[:, 0]), np.diff(seg[:, 1]))
            arc   = np.concatenate([[0], np.cumsum(dl)])
            arc_u = np.linspace(0, arc[-1], n_pts)
            R_pts = np.interp(arc_u, arc, seg[:, 0]) * 100
            Z_pts = np.interp(arc_u, arc, seg[:, 1]) * 100
            fh.write(f'{phi_dv:.3f}\n')
            fh.write('\n'.join(f'  {rv:.10f} {zv:.10f}'
                               for rv, zv in zip(R_pts, Z_pts)) + '\n')
    print(f'    Done.')
    return out_path

# ── load simsopt JSON ─────────────────────────────────────────────────────────
print(f'\nLoading simsopt JSON: {os.path.basename(JSON_PATH)} ...')
data    = simsopt_load(JSON_PATH)
bs_surf = data[0][0] if isinstance(data[0], (list, tuple)) else data[0]
bs   = bs_surf.biotsavart
surf = bs_surf.surface
nfp  = surf.nfp

def _count_coils(field):
    if hasattr(field, 'coils'):
        return len(field.coils)
    return sum(_count_coils(bf) for bf in getattr(field, 'Bfields', []))

print(f'  nfp={nfp},  {_count_coils(bs)} coils,  surface mpol={surf.mpol} ntor={surf.ntor}')

# ── load/generate vessel ───────────────────────────────────────────────────────
if args.vessel == 'json':
    _pp = _find_vessel_sdf(data)
    if _pp is None:
        raise RuntimeError(
            f'--vessel json: no vessel SDF ({", ".join(_SDF_CLASSES)}) found in JSON.\n'
            f'This JSON does not embed a vessel.  Re-run with a file-based vessel, e.g.:\n'
            f'  --vessel origami\n'
            f'  --vessel extended\n'
            f'  --vessel big_torus\n'
            f'  --vessel even_bigger_torus')
    cls_name = type(_pp).__name__
    params_str = ', '.join(f'{n}={v:.3f}' for n, v in zip(_pp.local_full_dof_names, _pp.local_full_x))
    print(f'\nExtracting vessel from JSON {cls_name}  ({params_str})')
    VESSEL_FILE = _sdf_to_kisslinger(
        _pp, os.path.join(OUTPUT_DIR, 'vessel_from_json_ks.kisslinger'))
    VESSEL_UNITS = 'cm'

vessel = Torosurf.loadtxt(VESSEL_FILE, units=VESSEL_UNITS)

# domain bounds from phi=0 slice
vc0    = vessel.rzslice(0.0, units='m').nodes
margin = 0.10
Rlo = vc0[:, 0].min();  Rhi = vc0[:, 0].max()
Zlo = vc0[:, 1].min();  Zhi = vc0[:, 1].max()
rmin = Rlo - margin * (Rhi - Rlo);  rmax = Rhi + margin * (Rhi - Rlo)
zmin = Zlo - margin * (Zhi - Zlo);  zmax = Zhi + margin * (Zhi - Zlo)
print(f'\nVessel at phi=0°:  R=[{Rlo:.3f}, {Rhi:.3f}] m   Z=[{Zlo:.3f}, {Zhi:.3f}] m')

# ── generate mgrid ─────────────────────────────────────────────────────────────
MGRID_FILE = os.path.join(OUTPUT_DIR,
                           f'mgrid_nr{args.nr}_nz{args.nz}_nphi{args.nphi}.nc')
if os.path.exists(MGRID_FILE):
    print(f'\nUsing cached mgrid: {os.path.basename(MGRID_FILE)}')
else:
    print(f'\nGenerating mgrid  (nr={args.nr}, nz={args.nz}, nphi={args.nphi}) ...')
    bs.to_mgrid(MGRID_FILE, nr=args.nr, nz=args.nz, nphi=args.nphi,
                rmin=rmin, rmax=rmax, zmin=zmin, zmax=zmax, nfp=nfp)
    print(f'  Saved: {os.path.basename(MGRID_FILE)}')

# ── compute LCFS surface (needed for both axis file and inner boundary) ────────
surf_hi = SurfaceXYZTensorFourier(
    mpol=surf.mpol, ntor=surf.ntor, nfp=surf.nfp, stellsym=surf.stellsym,
    quadpoints_phi=np.linspace(0, 1, 128, endpoint=False),
    quadpoints_theta=np.linspace(0, 1, 256, endpoint=False))
surf_hi.x = surf.x.copy()
gamma    = surf_hi.gamma()
phis_deg = np.linspace(0, 360, 128, endpoint=False)

# ── generate magnetic axis file (LCFS centroid as proxy) ──────────────────────
# FLARE's firstwall_rzslice needs a point inside the plasma to find the wall.
# Without an axis file model.init() defaults to ".equi3d" (missing) → axis=(0,0)
# → winding-number check fails for every boundary → "cannot determine first wall".
AXIS_FILE = os.path.join(OUTPUT_DIR, 'magnetic_axis.dat')
if not os.path.exists(AXIS_FILE):
    n_phi_ax = 64
    phi_ax_deg = np.linspace(0, 360.0 / nfp, n_phi_ax, endpoint=False)
    with open(AXIS_FILE, 'w') as f_ax:
        f_ax.write(f'{n_phi_ax} {nfp}\n')
        for phi_d in phi_ax_deg:
            idx_a = int(np.argmin(np.abs(phis_deg - phi_d)))
            g_a   = gamma[idx_a]
            R_a   = float(np.mean(np.sqrt(g_a[:, 0]**2 + g_a[:, 1]**2)))
            Z_a   = float(np.mean(g_a[:, 2]))
            f_ax.write(f'{R_a:.6f}  {Z_a:.6f}  {phi_d:.4f}\n')
    print(f'\nGenerated magnetic axis file: {os.path.basename(AXIS_FILE)}')
else:
    print(f'\nUsing cached magnetic axis file: {os.path.basename(AXIS_FILE)}')

# ── initialize FLARE model ────────────────────────────────────────────────────
print(f'\nInitializing FLARE model ...')
boundary = {'wall': model.Torosurf(VESSEL_FILE, stellarator_symmetry=True, units=VESSEL_UNITS)}
equi3d   = model.Equi3d_Mgrid(MGRID_FILE, amplitudes=np.ones(1))
model.init(boundary, equi3d, AXIS_FILE)

# ── find inner SOL starting points from LCFS ──────────────────────────────────
print(f'\nFinding LCFS outboard midplane for firefly inner boundary ...')
phis_deg = np.linspace(0, 360, 128, endpoint=False)

# find phi slice closest to the reference angle
idx_phi = int(np.argmin(np.abs(phis_deg - args.phi_ref)))
g_slice = gamma[idx_phi]                                     # (ntheta, 3) XYZ
R_lcfs  = np.sqrt(g_slice[:, 0]**2 + g_slice[:, 1]**2)
Z_lcfs  = g_slice[:, 2]

# pick outboard midplane: max R with |Z| minimized
# score: large R, small |Z|  → argmax of R - k*|Z| for k=5
score    = R_lcfs - 5.0 * np.abs(Z_lcfs)
idx_out  = int(np.argmax(score))
R_out    = float(R_lcfs[idx_out])
Z_out    = float(Z_lcfs[idx_out])
print(f'  LCFS outboard midplane at phi_ref={args.phi_ref:.1f}°: '
      f'R={R_out:.4f} m, Z={Z_out:.4f} m')

# SOL starting points: slightly outside LCFS (outer=further, inner=closer)
R_p1 = R_out + args.sol_outer   # outer SOL boundary
R_p2 = R_out + args.sol_inner   # inner SOL boundary (closer to LCFS)
print(f'  Inner boundary: p1=({R_p1:.4f}, {Z_out:.4f}, {args.phi_ref:.1f}°)  '
      f'p2=({R_p2:.4f}, {Z_out:.4f}, {args.phi_ref:.1f}°)')

# change to output dir (FLARE/firefly write files relative to cwd)
os.chdir(OUTPUT_DIR)

# ── generate firefly magnetic mesh ─────────────────────────────────────────────
MMESH_FILE = os.path.join(OUTPUT_DIR, 'mmesh.nc')
MMESH_TAG  = (f'nt{args.nt}_np{args.np_mesh}_dr{args.delta_r:.4f}'
              f'_p1R{R_p1:.4f}_phiref{args.phi_ref:.1f}')
MMESH_TAG_FILE = os.path.join(OUTPUT_DIR, 'mmesh_params.txt')

def _mmesh_params_changed():
    if not os.path.exists(MMESH_FILE) or not os.path.exists(MMESH_TAG_FILE):
        return True
    with open(MMESH_TAG_FILE) as f:
        return f.read().strip() != MMESH_TAG

if not _mmesh_params_changed():
    print(f'\nUsing cached firefly magnetic mesh: mmesh.nc')
else:
    print(f'\nGenerating firefly magnetic mesh  '
          f'(nt={args.nt}, np={args.np_mesh}, delta_r={args.delta_r}) ...')

    stellsym_str = '.true.' if surf.stellsym else '.false.'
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
        f'divmax = 0.9\n'
        f'divavg = 0.9\n'
        f'/'
    )
    print('  MmeshParameters namelist:')
    for line in mmesh_params.splitlines()[1:-1]:
        print(f'    {line.strip()}')

    mmesh_tasks = np.full(6, True, dtype=bool)
    # Subtask 2 (base mesh) calls assert_equi2d — crashes for 3D equilibria.
    # The unstructured layout builds the mesh from Poincaré curves in subtask 3.
    mmesh_tasks[1] = False
    # Subtasks 4-6 (neutral gas domain, plates) require plate_generator config
    # that only exists for tokamak divertors — not needed for heat_load_proxy.
    mmesh_tasks[3] = False
    mmesh_tasks[4] = False
    mmesh_tasks[5] = False
    try:
        flare_mmesh.generator(mmesh_params, mmesh_tasks)
        with open(MMESH_TAG_FILE, 'w') as f:
            f.write(MMESH_TAG)
        print(f'  Saved: mmesh.nc')
    except Exception as e:
        raise RuntimeError(
            f'Firefly magnetic mesh generation failed: {e}\n'
            f'Try adjusting --sol-inner/--sol-outer/--phi-ref so that the '
            f'inner boundary points are in the scrape-off layer (just outside '
            f'the LCFS at the chosen phi_ref angle).') from e

# ── create PFC geometry netCDF from vessel ─────────────────────────────────────
PFC_FILE = os.path.join(OUTPUT_DIR, 'pfc.nc')
if not os.path.exists(PFC_FILE):
    print(f'\nCreating PFC geometry from vessel ...')
    vessel_surf = Torosurf.loadtxt(VESSEL_FILE, units=VESSEL_UNITS)
    pfc = Hypersurf3d({'wall': vessel_surf})
    pfc.savenc(PFC_FILE)
    print(f'  Saved: pfc.nc')
else:
    print(f'\nUsing cached PFC geometry: pfc.nc')

# ── initialize firefly workspace ───────────────────────────────────────────────
print(f'\nInitializing firefly workspace from mmesh.nc ...')
firefly_geometry.init_workspace('mmesh.nc')

print(f'Setting PFC geometry from pfc.nc ...')
firefly_geometry.set_pfc('pfc.nc')

# ── run heat load proxy ────────────────────────────────────────────────────────
hload_output = f'heat_load_proxy_{file_tag}.nc'
if os.path.exists(hload_output):
    print(f'\nLoading cached heat load proxy: {hload_output}')
    hload_data = Dataset.loadnc(hload_output)
    summary = None
else:
    print(f'\nRunning heat_load_proxy  '
          f'(n0={args.n0:.1e}, T0={args.T0:.0f} eV, '
          f'chi={args.chi:.1f} m²/m, N={args.nparticles:,}) ...')
    summary = firefly_tasks.heat_load_proxy(
        args.n0, args.T0, args.chi, args.nparticles,
        tau=args.tau, dphi=args.dphi, dl=args.dl,
        output=hload_output)
    hload_data = Dataset.loadnc(hload_output)

# ── print summary ──────────────────────────────────────────────────────────────
print(f'\n── Heat Load Proxy Summary ───────────────────────────────────')
print(f'   n0   = {args.n0:.2e} m⁻³')
print(f'   T0   = {args.T0:.1f} eV')
print(f'   chi  = {args.chi:.2f} m²/m')
print(f'   N    = {args.nparticles:,} particles')
print()
if summary is not None:
    for surf_key, res in zip(['wall'], summary):
        f_hload = res.get('f_hload', float('nan'))
        q_peak  = res.get('q_peak',  float('nan'))
        print(f'   Surface "{surf_key}":')
        print(f'     Heat load fraction  f_hload = {f_hload:.2f} %')
        print(f'     Peak heat load      q_peak  = {q_peak:.3e} m⁻²')
else:
    print('   (summary not available for cached run)')
print(f'─────────────────────────────────────────────────────────────\n')

# ── plot heat flux distribution ────────────────────────────────────────────────
# Try to plot the heat flux on the vessel; fall back to a summary bar chart
out_png = os.path.join(OUTPUT_DIR, f'heat_flux_{file_tag}.png')

try:
    # The heat_load_proxy output Dataset typically contains a heat flux variable
    # on a 2D (poloidal arc, phi) grid for each PFC surface block.
    varnames = list(hload_data.keys())
    print(f'Heat load proxy output variables: {varnames}')

    # Attempt to find the primary heat flux variable (q or similar)
    q_var = None
    for vname in varnames:
        if vname.lower() in ('q', 'q_hload', 'q_heat', 'heat_flux', 'hload'):
            q_var = vname
            break
    if q_var is None and varnames:
        q_var = varnames[0]   # fallback: first variable

    if q_var is not None:
        q = hload_data[q_var]
        # Plot first block at all phi or first phi
        vals   = q.values
        grid   = q.grid

        fig, ax = plt.subplots(figsize=(8, 4))
        if hasattr(grid, 'domain') and hasattr(grid.domain, 'blocks') and grid.domain.blocks:
            block  = grid.domain.blocks[0]
            v_arr  = vals[0] if vals.ndim > 2 else vals
            # integrate/average over phi to get poloidal profile
            v_mean = v_arr.mean(axis=-1) if v_arr.ndim == 2 else v_arr
            xcoord = block.vcc[:, 0] if hasattr(block, 'vcc') else np.arange(v_mean.size)
            ax.plot(xcoord, v_mean)
            ax.set_xlabel('Poloidal arc / vessel coordinate')
            ax.set_ylabel(f'{q_var} (toroidal average)')
        else:
            ax.set_title('Heat flux data loaded (custom plotting needed)')
        ax.set_title(
            f'Heat flux proxy  n0={args.n0:.1e} T0={args.T0:.0f} eV '
            f'chi={args.chi:.1f}  N={args.nparticles:,}',
            fontsize=9)
        json_info = os.path.basename(JSON_PATH)
        plt.text(0.01, 0.01, json_info, transform=ax.transAxes,
                 fontsize=6, va='bottom', ha='left',
                 bbox=dict(facecolor='white', alpha=0.5, edgecolor='none', pad=1))
        plt.tight_layout()
        plt.savefig(out_png, dpi=150, bbox_inches='tight')
        print(f'Saved: {out_png}')

except Exception as e:
    print(f'Warning: could not generate plot ({e})')
    # Fallback: summary bar chart
    if summary is not None:
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        surfaces = ['wall']
        f_vals   = [res.get('f_hload', 0) for res in summary]
        q_vals   = [res.get('q_peak',  0) for res in summary]
        axes[0].bar(surfaces, f_vals, color='steelblue')
        axes[0].set_ylabel('Heat load fraction [%]')
        axes[0].set_title('Heat load fraction')
        axes[1].bar(surfaces, q_vals, color='tomato')
        axes[1].set_ylabel('Peak heat load [m⁻²]')
        axes[1].set_title('Peak heat load')
        for ax in axes:
            ax.set_xlabel('PFC surface')
        fig.suptitle(
            f'Heat flux proxy  n0={args.n0:.1e} T0={args.T0:.0f} eV '
            f'chi={args.chi:.1f}  N={args.nparticles:,}',
            fontsize=9)
        plt.tight_layout()
        plt.savefig(out_png, dpi=150, bbox_inches='tight')
        print(f'Saved: {out_png}')
