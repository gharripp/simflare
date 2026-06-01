#!/usr/bin/env python3
"""
Step-by-step heat flux diagnostic script for stellarator SOL analysis.

Runs the same physics as heat_flux.py but saves a diagnostic plot at each
major step so that partial failures can be diagnosed visually:

  Step 1 – vessel cross-sections at key phi planes
  Step 2 – LCFS + inner SOL boundary points overlaid on vessel
  Step 3 – magnetic mesh (mmesh) cross-sections (if generation succeeds)
  Step 4 – heat load proxy result on the vessel wall

Usage (same as heat_flux.py):
    python workflows/heat_flux/heat_flux_diagnostic.py \\
        --json /data/.../star_flake.json \\
        --vessel even_bigger_torus \\
        --n0 1e19 --T0 10 --chi 1.0 --nparticles 50000 \\
        --nr 128 --nz 128 --nphi 64 \\
        --nt 36 --np-mesh 180 --delta-r 0.001 \\
        --sol-inner 0.001 --sol-outer 0.003 \\
        --phi-ref 0.0 --dphi 0.5 --dl 0.01 \\
        --vessel even_bigger_torus
"""

import matplotlib
matplotlib.use('Agg')   # must come before pyplot import for headless execution

import argparse
import os
import shutil

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

from flare        import model, tasks
from flare        import mmesh as flare_mmesh
from flare.mmesh.unstructured import Mmesh
from moose.data   import Dataset
from moose.geometry import Polygon2d, Hypersurf3d
from moose.geometry.surfaces.torosurf import Torosurf

from firefly        import geometry as firefly_geometry
from firefly        import tasks    as firefly_tasks

from simsopt._core import load as simsopt_load
from simsopt.geo   import SurfaceXYZTensorFourier

import matplotlib as mpl


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.dirname(os.path.dirname(SCRIPT_DIR))
DATA_DIR   = os.path.join(os.path.dirname(REPO_ROOT), 'data')

# ── argument parsing ──────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--json',        required=True, metavar='FILE')
parser.add_argument('--vessel',      default='even_bigger_torus',
                    choices=['json', 'extended', 'origami', 'big_torus', 'even_bigger_torus'])
parser.add_argument('--n0',          type=float, default=1e19)
parser.add_argument('--T0',          type=float, default=10.0)
parser.add_argument('--chi',         type=float, default=1.0)
parser.add_argument('--nparticles',  type=int,   default=50000)
parser.add_argument('--tau',         type=float, default=5e-7)
parser.add_argument('--nr',          type=int,   default=128)
parser.add_argument('--nz',          type=int,   default=128)
parser.add_argument('--nphi',        type=int,   default=64)
parser.add_argument('--nt',          type=int,   default=36)
parser.add_argument('--np-mesh',     type=int,   default=180, dest='np_mesh')
parser.add_argument('--delta-r',     type=float, default=0.005, dest='delta_r')
parser.add_argument('--sol-inner',   type=float, default=0.001, dest='sol_inner')
parser.add_argument('--sol-outer',   type=float, default=0.003, dest='sol_outer')
parser.add_argument('--phi-ref',     type=float, default=0.0)
parser.add_argument('--dphi',        type=float, default=0.5)
parser.add_argument('--dl',          type=float, default=0.01)
parser.add_argument('--rinc',        type=float, default=0.0,
                    help='Radial increment factor (geometric layer spacing, default 0=uniform)')
args = parser.parse_args()

JSON_PATH   = os.path.abspath(args.json)
VESSEL_FILE = (None if args.vessel == 'json' else
               os.path.join(DATA_DIR, 'boundries', f'{args.vessel}_vessel.kisslinger'))

config_tag = os.path.basename(os.path.dirname(JSON_PATH))
file_tag   = (f'n0={args.n0:.0e}_T0={args.T0:.0f}eV_chi={args.chi:.1f}'
              f'_N{args.nparticles}_vessel-{args.vessel}')
OUTPUT_DIR = os.path.join(REPO_ROOT, 'runs', 'heat_flux', config_tag)
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f'Output directory: {OUTPUT_DIR}')

shutil.copy(JSON_PATH, os.path.join(OUTPUT_DIR, os.path.basename(JSON_PATH)))


def savefig(name, fig=None):
    path = os.path.join(OUTPUT_DIR, name)
    (fig or plt).savefig(path, dpi=150, bbox_inches='tight')
    print(f'  [saved] {name}')
    plt.close('all')


# ── vessel CSV→Kisslinger conversion ─────────────────────────────────────────
def _ensure_kisslinger(path, out_dir):
    with open(path) as fh:
        first_line = fh.readline()
    if ',' not in first_line:
        return path, 'cm'
    out = os.path.join(out_dir,
                       os.path.splitext(os.path.basename(path))[0] + '_ks.kisslinger')
    if not os.path.exists(out):
        df       = pd.read_csv(path)
        phi_vals = sorted(df['Phi_Deg'].unique())
        nphi     = len(phi_vals)
        npts     = int(df.groupby('Phi_Deg').size().iloc[0])
        nfp_v    = round(180.0 / phi_vals[-1]) if phi_vals[-1] > 0 else 1
        name_k   = os.path.splitext(os.path.basename(path))[0]
        df_s     = df.sort_values(['Phi_Deg', 'Point_Index'])
        r_cm     = df_s['R_mm'].values / 10.0
        z_cm     = df_s['Z_mm'].values / 10.0
        with open(out, 'w') as fh:
            fh.write(f'{name_k}\n{nphi} {npts + 1} {nfp_v} 0.0 0.0\n')
            for i, phi in enumerate(phi_vals):
                fh.write(f'{phi:.3f}\n')
                sl   = slice(i * npts, (i + 1) * npts)
                r_sl = r_cm[sl];  z_sl = z_cm[sl]
                lines = '\n'.join(
                    f'  {r:.10f} {z:.10f}' for r, z in zip(
                        np.append(r_sl, r_sl[0]), np.append(z_sl, z_sl[0])))
                fh.write(lines + '\n')
    return out, 'cm'


if VESSEL_FILE is not None:
    VESSEL_FILE, VESSEL_UNITS = _ensure_kisslinger(VESSEL_FILE, OUTPUT_DIR)

# ── helpers for JSON vessel SDF ───────────────────────────────────────────────
_SDF_CLASSES = {'PillPipeSDF', 'RennaissanceSDF', 'TorusSDF'}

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
    raise RuntimeError(f'Unknown vessel SDF class: {cls}')

def _sdf_to_kisslinger(pp, out_path, n_phi=64, n_pts=256, grid_res=400):
    if os.path.exists(out_path):
        print(f'  Using cached JSON vessel Kisslinger: {os.path.basename(out_path)}')
        return out_path
    cls = type(pp).__name__
    R_min, R_max, Z_max, nfp_v = _sdf_bounds(pp)
    phi_deg_range = 360.0 / nfp_v
    phi_vals_ks = np.linspace(0, phi_deg_range, n_phi)
    print(f'  Generating Kisslinger from JSON {cls} '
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
print(f'\n[Step 0] Loading simsopt JSON: {os.path.basename(JSON_PATH)} ...')
data    = simsopt_load(JSON_PATH)
bs_surf = data[0][0] if isinstance(data[0], (list, tuple)) else data[0]
bs   = bs_surf.biotsavart
surf = bs_surf.surface
nfp  = surf.nfp

def _count_coils(field):
    if hasattr(field, 'coils'):
        return len(field.coils)
    return sum(_count_coils(bf) for bf in getattr(field, 'Bfields', []))

print(f'  nfp={nfp}, {_count_coils(bs)} coils, mpol={surf.mpol} ntor={surf.ntor}')

# ── compute high-res LCFS surface ─────────────────────────────────────────────
surf_hi = SurfaceXYZTensorFourier(
    mpol=surf.mpol, ntor=surf.ntor, nfp=surf.nfp, stellsym=surf.stellsym,
    quadpoints_phi=np.linspace(0, 1, 128, endpoint=False),
    quadpoints_theta=np.linspace(0, 1, 256, endpoint=False))
surf_hi.x = surf.x.copy()
gamma    = surf_hi.gamma()                     # (nphi, ntheta, 3)
phis_deg = np.linspace(0, 360, 128, endpoint=False)

# ── load/generate vessel ───────────────────────────────────────────────────────
if args.vessel == 'json':
    _pp = _find_vessel_sdf(data)
    if _pp is None:
        raise RuntimeError('--vessel json: no vessel SDF found in JSON.')
    VESSEL_FILE = _sdf_to_kisslinger(
        _pp, os.path.join(OUTPUT_DIR, 'vessel_from_json_ks.kisslinger'))
    VESSEL_UNITS = 'cm'

vessel = Torosurf.loadtxt(VESSEL_FILE, units=VESSEL_UNITS)

vc0    = vessel.rzslice(0.0, units='m').nodes
margin = 0.10
Rlo = vc0[:, 0].min();  Rhi = vc0[:, 0].max()
Zlo = vc0[:, 1].min();  Zhi = vc0[:, 1].max()
rmin = Rlo - margin * (Rhi - Rlo);  rmax = Rhi + margin * (Rhi - Rlo)
zmin = Zlo - margin * (Zhi - Zlo);  zmax = Zhi + margin * (Zhi - Zlo)
print(f'  Vessel at phi=0°:  R=[{Rlo:.3f}, {Rhi:.3f}] m  Z=[{Zlo:.3f}, {Zhi:.3f}] m')

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Vessel cross-sections at multiple phi angles
# ─────────────────────────────────────────────────────────────────────────────
print('\n[Step 1] Plotting vessel cross-sections ...')
half_period = 180.0 / nfp          # e.g. 90° for nfp=2
plot_phis   = [0.0, half_period / 4, half_period / 2, half_period]
fig, axes   = plt.subplots(1, len(plot_phis), figsize=(5 * len(plot_phis), 5))
fig.suptitle(f'Vessel cross-sections — {args.vessel}', fontsize=11)

for ax, phi_d in zip(axes, plot_phis):
    # vessel
    try:
        vslice = vessel.rzslice(phi_d, units='m')
        R_v, Z_v = vslice.nodes[:, 0], vslice.nodes[:, 1]
        ax.plot(np.append(R_v, R_v[0]), np.append(Z_v, Z_v[0]),
                'k-', linewidth=1.5, label='Vessel')
    except Exception as e:
        ax.text(0.5, 0.5, f'vessel err:\n{e}', transform=ax.transAxes,
                ha='center', va='center', fontsize=7)

    # LCFS at this phi
    idx_phi = int(np.argmin(np.abs(phis_deg - phi_d)))
    g_sl = gamma[idx_phi]
    R_l  = np.sqrt(g_sl[:, 0]**2 + g_sl[:, 1]**2)
    Z_l  = g_sl[:, 2]
    ax.plot(np.append(R_l, R_l[0]), np.append(Z_l, Z_l[0]),
            'r-', linewidth=1.2, label='LCFS')
    ax.plot(np.mean(R_l), np.mean(Z_l), 'b+', ms=8, label='Axis (proxy)')

    ax.set_xlabel('R [m]');  ax.set_ylabel('Z [m]')
    ax.set_title(f'φ = {phi_d:.1f}°')
    ax.set_aspect('equal', adjustable='box')
    ax.legend(fontsize=7, loc='upper right')

plt.tight_layout()
savefig('step1_vessel_crosssections.png')

# ── generate mgrid ─────────────────────────────────────────────────────────────
MGRID_FILE = os.path.join(OUTPUT_DIR,
                           f'mgrid_nr{args.nr}_nz{args.nz}_nphi{args.nphi}.nc')
if os.path.exists(MGRID_FILE):
    print(f'\nUsing cached mgrid: {os.path.basename(MGRID_FILE)}')
else:
    print(f'\nGenerating mgrid (nr={args.nr}, nz={args.nz}, nphi={args.nphi}) ...')
    bs.to_mgrid(MGRID_FILE, nr=args.nr, nz=args.nz, nphi=args.nphi,
                rmin=rmin, rmax=rmax, zmin=zmin, zmax=zmax, nfp=nfp)
    print(f'  Saved: {os.path.basename(MGRID_FILE)}')

# ── magnetic axis file ─────────────────────────────────────────────────────────
AXIS_FILE = os.path.join(OUTPUT_DIR, 'magnetic_axis.dat')
if not os.path.exists(AXIS_FILE):
    n_phi_ax   = 64
    phi_ax_deg = np.linspace(0, 360.0 / nfp, n_phi_ax, endpoint=False)
    with open(AXIS_FILE, 'w') as f_ax:
        f_ax.write(f'{n_phi_ax} {nfp}\n')
        for phi_d in phi_ax_deg:
            idx_a = int(np.argmin(np.abs(phis_deg - phi_d)))
            g_a   = gamma[idx_a]
            R_a   = float(np.mean(np.sqrt(g_a[:, 0]**2 + g_a[:, 1]**2)))
            Z_a   = float(np.mean(g_a[:, 2]))
            f_ax.write(f'{R_a:.6f}  {Z_a:.6f}  {phi_d:.4f}\n')
    print(f'\nGenerated magnetic axis: {os.path.basename(AXIS_FILE)}')
else:
    print(f'\nUsing cached axis: {os.path.basename(AXIS_FILE)}')

# ── initialize FLARE model ────────────────────────────────────────────────────
print(f'\nInitializing FLARE model ...')
boundary = {'wall': model.Torosurf(VESSEL_FILE, stellarator_symmetry=True, units=VESSEL_UNITS)}
equi3d   = model.Equi3d_Mgrid(MGRID_FILE, amplitudes=np.ones(1))
model.init(boundary, equi3d, AXIS_FILE)

# ── find inner SOL boundary points ────────────────────────────────────────────
print(f'\nFinding inner SOL boundary at phi_ref={args.phi_ref}° ...')
idx_phi = int(np.argmin(np.abs(phis_deg - args.phi_ref)))
g_slice = gamma[idx_phi]
R_lcfs  = np.sqrt(g_slice[:, 0]**2 + g_slice[:, 1]**2)
Z_lcfs  = g_slice[:, 2]

score   = R_lcfs - 5.0 * np.abs(Z_lcfs)
idx_out = int(np.argmax(score))
R_out   = float(R_lcfs[idx_out])
Z_out   = float(Z_lcfs[idx_out])
print(f'  Outboard midplane: R={R_out:.4f} m, Z={Z_out:.4f} m')

R_p1 = R_out + args.sol_outer   # further from LCFS
R_p2 = R_out + args.sol_inner   # closer to LCFS
print(f'  p1 = ({R_p1:.4f}, {Z_out:.4f}, {args.phi_ref:.1f}°)')
print(f'  p2 = ({R_p2:.4f}, {Z_out:.4f}, {args.phi_ref:.1f}°)')

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — LCFS + inner boundary points on vessel
# ─────────────────────────────────────────────────────────────────────────────
print('\n[Step 2] Plotting LCFS and inner SOL boundary ...')
fig, axes = plt.subplots(1, 2, figsize=(13, 6))
fig.suptitle(f'LCFS and inner SOL boundary  (phi_ref={args.phi_ref:.1f}°)', fontsize=11)

for ax, phi_d in zip(axes, [args.phi_ref, args.phi_ref + half_period / 2]):
    phi_d = phi_d % half_period

    try:
        vslice = vessel.rzslice(phi_d, units='m')
        R_v, Z_v = vslice.nodes[:, 0], vslice.nodes[:, 1]
        ax.fill(R_v, Z_v, color='lightgrey', alpha=0.4, label='Vessel interior')
        ax.plot(np.append(R_v, R_v[0]), np.append(Z_v, Z_v[0]), 'k-', lw=1.5)
    except Exception:
        pass

    idx_phi = int(np.argmin(np.abs(phis_deg - phi_d)))
    g_sl    = gamma[idx_phi]
    R_l     = np.sqrt(g_sl[:, 0]**2 + g_sl[:, 1]**2)
    Z_l     = g_sl[:, 2]
    ax.fill(R_l, Z_l, color='mistyrose', alpha=0.5)
    ax.plot(np.append(R_l, R_l[0]), np.append(Z_l, Z_l[0]),
            'r-', lw=1.5, label='LCFS')

    ax.plot(np.mean(R_l), np.mean(Z_l), 'b+', ms=10, mew=2, label='Axis (proxy)')

    if abs(phi_d - args.phi_ref) < 1.0:
        ax.plot(R_p1, Z_out, 'g*', ms=12, label=f'p1 ({args.sol_outer*100:.1f} cm)')
        ax.plot(R_p2, Z_out, 'ms', ms=10, label=f'p2 ({args.sol_inner*100:.1f} cm)')
        ax.annotate(f'p1  Δr={args.sol_outer*100:.1f} cm',
                    (R_p1, Z_out), textcoords='offset points', xytext=(6, 4), fontsize=8)
        ax.annotate(f'p2  Δr={args.sol_inner*100:.1f} cm',
                    (R_p2, Z_out), textcoords='offset points', xytext=(6, -12), fontsize=8)

    ax.set_xlabel('R [m]');  ax.set_ylabel('Z [m]')
    ax.set_title(f'φ = {phi_d:.1f}°')
    ax.set_aspect('equal', adjustable='box')
    ax.legend(fontsize=8, loc='upper right')

plt.tight_layout()
savefig('step2_lcfs_inner_boundary.png')

# ── change to output dir (FLARE writes relative to cwd) ───────────────────────
os.chdir(OUTPUT_DIR)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — magnetic mesh generation and visualization
# ─────────────────────────────────────────────────────────────────────────────
MMESH_FILE      = os.path.join(OUTPUT_DIR, 'mmesh.nc')
MMESH_FILE_ERR  = os.path.join(OUTPUT_DIR, 'mmesh_error.nc')
MMESH_TAG       = (f'nt{args.nt}_np{args.np_mesh}_dr{args.delta_r:.4f}'
                   f'_rinc{args.rinc:.3f}_p1R{R_p1:.4f}_phiref{args.phi_ref:.1f}')
MMESH_TAG_FILE  = os.path.join(OUTPUT_DIR, 'mmesh_params.txt')

def _active_mmesh_file():
    """Return whichever mmesh file FLARE produced (mmesh.nc or mmesh_error.nc)."""
    if os.path.exists(MMESH_FILE):
        return MMESH_FILE
    if os.path.exists(MMESH_FILE_ERR):
        return MMESH_FILE_ERR
    return None

def _mmesh_params_changed():
    if _active_mmesh_file() is None or not os.path.exists(MMESH_TAG_FILE):
        return True
    with open(MMESH_TAG_FILE) as f:
        return f.read().strip() != MMESH_TAG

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
    f'rinc = {args.rinc:.4f}\n'
    f'divmax = 0.9\n'
    f'divavg = 0.9\n'
    f'/'
)

mmesh_tasks    = np.full(6, True, dtype=bool)
mmesh_tasks[1] = False   # subtask 2 requires 2D equilibrium — skip for 3D
mmesh_tasks[3] = False   # subtask 4 requires divertor plate config — skip
mmesh_tasks[4] = False
mmesh_tasks[5] = False

def _report_mmesh_stats(nc_path):
    """Open mmesh netCDF and print tube count statistics."""
    try:
        import netCDF4 as nc
        ds = nc.Dataset(nc_path, 'r')
        ntubes = None
        nphi   = None
        n_incomplete = None
        for vname in ds.dimensions:
            if 'tube' in vname.lower():
                ntubes = ds.dimensions[vname].size
            if vname.lower() in ('nphi', 'phi'):
                nphi = ds.dimensions[vname].size
        for vname in ds.variables:
            if 'tube' in vname.lower() and ntubes is None:
                ntubes = ds.variables[vname].shape[0]
        # check for a status or complete flag if it exists
        for vname in ds.variables:
            v = ds.variables[vname]
            if 'status' in vname.lower() or 'complete' in vname.lower():
                arr = v[:]
                n_incomplete = int(np.sum(arr == 0))
        ds.close()
        if ntubes is not None:
            print(f'  Tube count in mesh: {ntubes:,}', end='')
            if nphi is not None:
                print(f'  (nphi={nphi})', end='')
            print()
        if n_incomplete is not None and ntubes is not None:
            pct = 100.0 * n_incomplete / max(ntubes, 1)
            print(f'  Incomplete/wall-terminated tubes: {n_incomplete:,} / {ntubes:,} = {pct:.1f}%')
    except Exception as e:
        print(f'  (tube stats unavailable: {e})')


mmesh_ok = False
if not _mmesh_params_changed():
    active_mmesh = _active_mmesh_file()
    print(f'\n[Step 3] Using cached mmesh: {os.path.basename(active_mmesh)}')
    _report_mmesh_stats(active_mmesh)
    mmesh_ok = True
else:
    print(f'\n[Step 3] Generating magnetic mesh '
          f'(nt={args.nt}, np={args.np_mesh}, delta_r={args.delta_r}, '
          f'rinc={args.rinc}) ...')
    print('  MmeshParameters:')
    for line in mmesh_params.splitlines()[1:-1]:
        print(f'    {line.strip()}')
    print('  NOTE: mmesh generation runs inside FLARE (Fortran). It prints')
    print('  "INCOMPLETE TUBE" lines for wall-terminating flux tubes — these')
    print('  are normal for SOL meshes. This step typically takes 10-60 min.')
    print('  ---- FLARE output starts below ----')
    try:
        flare_mmesh.generator(mmesh_params, mmesh_tasks)
        print('  ---- FLARE output ends ----')
        with open(MMESH_TAG_FILE, 'w') as f:
            f.write(MMESH_TAG)
        active_mmesh = _active_mmesh_file()
        if active_mmesh is None:
            raise RuntimeError('generator ran but neither mmesh.nc nor mmesh_error.nc was created')
        print(f'  Mesh saved as: {os.path.basename(active_mmesh)}')
        _report_mmesh_stats(active_mmesh)
        # FLARE saves mmesh_error.nc (not mmesh.nc) when tubes hit the wall,
        # which is always the case for SOL meshes — this is expected.
        if active_mmesh == MMESH_FILE_ERR:
            print('  (wall-intercepting tubes present — normal for SOL calculations)')
        mmesh_ok = True
    except Exception as e:
        print(f'\n  [FAILED] mmesh generation: {e}')
        print('  Saving what was computed before failure ...')
        active_mmesh = _active_mmesh_file()
        if active_mmesh is not None:
            _report_mmesh_stats(active_mmesh)
        active_mmesh = None

# ── visualize the magnetic mesh (if available) ────────────────────────────────
if mmesh_ok and active_mmesh is not None:
    print('\n[Step 3] Visualizing mmesh cross-sections ...')
    try:
        mmesh = Mmesh.loadnc(active_mmesh)
        phi_arr = mmesh.phi      # toroidal angles [deg] stored in mmesh

        # pick 4 evenly-spaced toroidal indices
        n_show    = 4
        iphi_list = np.linspace(0, mmesh.nphi - 1, n_show, dtype=int)

        fig, axes = plt.subplots(1, n_show, figsize=(5 * n_show, 6))
        fig.suptitle(f'Magnetic mesh cross-sections (mmesh)  '
                     f'delta_r={args.delta_r} m, '
                     f'phi_ref={args.phi_ref:.1f}°', fontsize=10)

        for ax, iphi in zip(axes, iphi_list):
            phi_d = float(phi_arr[iphi])

            # vessel cross-section at this phi
            try:
                vslice = vessel.rzslice(phi_d % half_period, units='m')
                R_v, Z_v = vslice.nodes[:, 0], vslice.nodes[:, 1]
                ax.fill(R_v, Z_v, color='lightgrey', alpha=0.3)
                ax.plot(np.append(R_v, R_v[0]), np.append(Z_v, Z_v[0]),
                        'k-', lw=1.2, label='Vessel')
            except Exception:
                pass

            # LCFS cross-section at this phi
            idx_phi = int(np.argmin(np.abs(phis_deg - phi_d % half_period)))
            g_sl = gamma[idx_phi]
            R_l  = np.sqrt(g_sl[:, 0]**2 + g_sl[:, 1]**2)
            Z_l  = g_sl[:, 2]
            ax.plot(np.append(R_l, R_l[0]), np.append(Z_l, Z_l[0]),
                    'r-', lw=1.2, label='LCFS')

            # mmesh flux-tube cross-section
            rzmesh = mmesh.rzmesh(iphi, 0)
            rzmesh.view(ax=ax, color='cornflowerblue', linewidth=0.4, label='Flux tubes')

            ax.set_xlabel('R [m]');  ax.set_ylabel('Z [m]')
            ax.set_title(f'φ = {phi_d:.1f}°')
            ax.set_aspect('equal', adjustable='box')
            if ax is axes[0]:
                ax.legend(fontsize=8, loc='upper right')

        plt.tight_layout()
        savefig('step3_mmesh_crosssections.png')

        # --- inner boundary detail ---
        inner_phis = mmesh.phi[[0, mmesh.nphi // 2]]
        fig, axes  = plt.subplots(1, 2, figsize=(12, 6))
        fig.suptitle('Inner SOL boundary detail (close-up)', fontsize=10)

        for ax, iphi in zip(axes, [0, mmesh.nphi // 2]):
            phi_d = float(phi_arr[iphi])
            rzmesh = mmesh.rzmesh(iphi, 0)

            # inner boundary from mmesh
            try:
                ib = mmesh.inner_boundary()
                ib_sl = ib.rzslice(phi_d % half_period, units='m')
                R_ib, Z_ib = ib_sl.nodes[:, 0], ib_sl.nodes[:, 1]
                ax.plot(R_ib, Z_ib, 'g-', lw=2, label='Inner boundary')
            except Exception:
                pass

            # all field line nodes at this phi (scatter of node positions)
            nodes = rzmesh.nodes   # (nnodes, 2) in meters
            ax.scatter(nodes[:, 0], nodes[:, 1], s=2, color='steelblue',
                       alpha=0.5, label='Mesh nodes')

            # LCFS
            idx_phi = int(np.argmin(np.abs(phis_deg - phi_d % half_period)))
            g_sl = gamma[idx_phi]
            R_l  = np.sqrt(g_sl[:, 0]**2 + g_sl[:, 1]**2)
            Z_l  = g_sl[:, 2]
            ax.plot(np.append(R_l, R_l[0]), np.append(Z_l, Z_l[0]),
                    'r-', lw=1.5, label='LCFS')

            # p1 / p2 points
            ax.plot(R_p1, Z_out, 'g*', ms=10)
            ax.plot(R_p2, Z_out, 'ms', ms=8)

            ax.set_xlabel('R [m]');  ax.set_ylabel('Z [m]')
            ax.set_title(f'φ = {phi_d:.1f}° — inner SOL detail')
            ax.set_aspect('equal', adjustable='box')
            ax.legend(fontsize=8, loc='upper right')

            # zoom to near-LCFS region
            R_zoom = R_p1 + 0.05
            Z_span = 0.15
            ax.set_xlim(R_out - 0.05, R_zoom)
            ax.set_ylim(Z_out - Z_span, Z_out + Z_span)

        plt.tight_layout()
        savefig('step3_inner_boundary_detail.png')

    except Exception as e:
        print(f'  [WARNING] mmesh visualization failed: {e}')
else:
    print('\n[Step 3] mmesh not available — skipping mesh visualization.')

if not mmesh_ok:
    print('\nmmesh generation failed — stopping here.')
    print('Diagnostic plots saved for steps 1-2.')
    print('Next steps to try:')
    print('  - Change --phi-ref 22.5 (different toroidal starting point)')
    print('  - Use a smaller vessel (--vessel origami or --vessel big_torus)')
    print('  - Reduce --np-mesh (e.g. 90) to lower poloidal resolution')
    raise SystemExit(1)

# ── create PFC file ────────────────────────────────────────────────────────────
PFC_FILE = os.path.join(OUTPUT_DIR, 'pfc.nc')
if not os.path.exists(PFC_FILE):
    print(f'\nCreating PFC from vessel ...')
    vessel_surf = Torosurf.loadtxt(VESSEL_FILE, units=VESSEL_UNITS)
    pfc = Hypersurf3d({'wall': vessel_surf})
    pfc.savenc(PFC_FILE)
    print(f'  Saved: pfc.nc')
else:
    print(f'\nUsing cached PFC: pfc.nc')

# ── initialize firefly workspace ───────────────────────────────────────────────
print(f'\nInitializing Firefly workspace from {os.path.basename(active_mmesh)} ...')
print('  (this reads the mmesh and builds particle transport structures)')
firefly_geometry.init_workspace(os.path.basename(active_mmesh))
print('  Workspace initialised.')
firefly_geometry.set_pfc('pfc.nc')
print('  PFC geometry loaded.')

# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — heat load proxy and output plots
# ─────────────────────────────────────────────────────────────────────────────
hload_output = f'heat_load_proxy_{file_tag}.nc'
print(f'\n[Step 4] Running heat_load_proxy '
      f'(n0={args.n0:.1e}, T0={args.T0:.0f} eV, '
      f'chi={args.chi:.1f}, N={args.nparticles:,}) ...')
print('  NOTE: Firefly traces test particles through the SOL. Progress is')
print('  printed by the Fortran layer below. This can take several minutes.')

if os.path.exists(hload_output):
    print(f'  Using cached: {hload_output}')
    hload_data = Dataset.loadnc(hload_output)
    summary    = None
else:
    summary    = firefly_tasks.heat_load_proxy(
        args.n0, args.T0, args.chi, args.nparticles,
        tau=args.tau, dphi=args.dphi, dl=args.dl,
        output=hload_output)
    hload_data = Dataset.loadnc(hload_output)

print('\n── Heat Load Proxy Summary ────────────────────────────────')
if summary is not None:
    for surf_key, res in zip(['wall'], summary):
        print(f'  Surface "{surf_key}":')
        print(f'    f_hload = {res.get("f_hload", float("nan")):.2f} %')
        print(f'    q_peak  = {res.get("q_peak",  float("nan")):.3e} m⁻²')
else:
    print('  (cached run — summary not available)')
print('────────────────────────────────────────────────────────────')

# ── heat flux plots ────────────────────────────────────────────────────────────
out_png = f'step4_heat_flux_{file_tag}.png'
try:
    varnames = list(hload_data.keys())
    print(f'\nHeat load variables in output: {varnames}')

    q_var = None
    for vname in varnames:
        if vname.lower() in ('hload', 'q', 'q_hload', 'heat_flux'):
            q_var = vname
            break
    if q_var is None and varnames:
        q_var = varnames[0]
    print(f'  Plotting variable: {q_var}')

    q = hload_data[q_var]
    domain = q.grid.domain

    n_blocks = len(domain.blocks)
    n_cols   = min(n_blocks, 3)
    n_rows   = (n_blocks + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows),
                             squeeze=False)
    fig.suptitle(f'Heat load proxy — {q_var}\n'
                 f'n0={args.n0:.1e} m⁻³, T0={args.T0:.0f} eV, '
                 f'chi={args.chi:.1f} m²/s, N={args.nparticles:,}',
                 fontsize=10)

    for iblock in range(n_blocks):
        ax    = axes.flat[iblock]
        block = domain.blocks[iblock]
        vals  = q.values[iblock]   # (npol, nphi) or similar

        if vals.ndim == 2:
            # integrate over phi (mean) to get poloidal profile
            v_pol = vals.mean(axis=-1)
            # use arc-length coordinate along the first poloidal column
            if hasattr(block, 'vcc') and block.vcc.ndim == 2:
                x_coord = block.vcc[:, 0]   # first coordinate (arc length or angle)
            else:
                x_coord = np.arange(len(v_pol))
            ax.plot(x_coord, v_pol, 'b-', lw=1.5)
            ax.fill_between(x_coord, 0, v_pol, alpha=0.25)
            ax.set_xlabel(getattr(block, 'vlabel', 'Poloidal coordinate'))

            # also show 2D heatmap
            if iblock == 0:
                # add inset heatmap
                ax_ins = ax.inset_axes([0.55, 0.55, 0.42, 0.42])
                im = ax_ins.imshow(vals.T, aspect='auto', origin='lower',
                                   cmap='hot_r')
                ax_ins.set_title('2D heatmap', fontsize=7)
                plt.colorbar(im, ax=ax_ins, fraction=0.046, pad=0.04)
        else:
            v_pol = vals.ravel()
            ax.plot(v_pol, 'b-', lw=1)

        ax.set_ylabel(f'{q_var} [m⁻²]')
        ax.set_title(f'Surface block {iblock}')
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)

    # hide empty axes
    for iblock in range(n_blocks, n_rows * n_cols):
        axes.flat[iblock].set_visible(False)

    plt.tight_layout()
    savefig(out_png)

except Exception as e:
    print(f'  [WARNING] heat flux plot failed: {e}')
    import traceback; traceback.print_exc()
    if summary is not None:
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        surfaces = ['wall']
        axes[0].bar(surfaces, [res.get('f_hload', 0) for res in summary])
        axes[0].set_ylabel('Heat load fraction [%]')
        axes[1].bar(surfaces, [res.get('q_peak', 0) for res in summary], color='tomato')
        axes[1].set_ylabel('Peak heat load [m⁻²]')
        for ax in axes:
            ax.set_xlabel('PFC surface')
        plt.tight_layout()
        savefig(out_png)

print(f'\nAll done.  Plots in {OUTPUT_DIR}/')
