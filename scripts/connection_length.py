#!/usr/bin/env python3
"""
Compute and plot connection length in an R-Z cross-section from a simsopt
archive JSON.  The mgrid is generated on-the-fly from the JSON's BiotSavart
field so the domain is always matched to the configuration.

Run with the simflare conda environment:
    conda run -n simflare python3 scripts/connection_length.py \\
        --json data/archive_may13/all_in_one_array/output/<dir>/design_opt_final.json

    conda run -n simflare python3 scripts/connection_length.py \\
        --json path/to/design_opt_final.json --vessel origami --phi 0.7854 \\
        --res 128 --nr 32 --nz 32 --nphi 32
"""

import argparse
import os
import shutil

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ── flare imports ─────────────────────────────────────────────────────────────
from flare        import model, tasks
from moose.data   import Dataset
from moose.grids  import R3grid
from moose.tools  import remove_nodes2d

# ── moose/vessel imports (before os.chdir) ───────────────────────────────────
from moose.geometry          import Polygon2d
from moose.geometry.surfaces.torosurf import Torosurf

from simsopt._core import load as simsopt_load
from simsopt.geo   import SurfaceXYZTensorFourier

# ── paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.dirname(SCRIPT_DIR)
DATA_DIR   = os.path.join(REPO_ROOT, 'data')

# ── argument parsing ──────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--json',   required=True, metavar='FILE',
                    help='Path to simsopt archive JSON (design_opt_final.json)')
parser.add_argument('--vessel', default='extended', choices=['extended', 'origami', 'big_torus'],
                    help='Vessel boundary file (default: extended)')
parser.add_argument('--phi',    type=float, default=0.0, metavar='RAD',
                    help='Toroidal angle of R-Z slice [rad] (default: 0)')
parser.add_argument('--res',    type=int,   default=256, metavar='N',
                    help='R-Z grid resolution N×N before masking (default: 256)')
parser.add_argument('--maxlen', type=float, default=50.0, metavar='M',
                    help='Max field-line length [m] (default: 50)')
parser.add_argument('--nr',     type=int,   default=64,
                    help='Mgrid radial points (default: 64)')
parser.add_argument('--nz',     type=int,   default=64,
                    help='Mgrid z points (default: 64)')
parser.add_argument('--nphi',   type=int,   default=64,
                    help='Mgrid toroidal planes per field period (default: 64)')
args = parser.parse_args()

JSON_PATH   = os.path.abspath(args.json)
VESSEL_FILE = os.path.join(DATA_DIR, 'boundries',
                            f'{args.vessel}_vessel.kisslinger')
phi_deg = np.degrees(args.phi)

# ── output directory (stable — no timestamp so re-runs overwrite/extend) ──────
config_tag = os.path.basename(os.path.dirname(JSON_PATH))
file_tag   = f'phi{args.phi:.4f}_res{args.res}_max{args.maxlen:.0f}m_vessel-{args.vessel}'
OUTPUT_DIR = os.path.join(REPO_ROOT, 'output', 'connection_length', config_tag)
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f'Output directory: {OUTPUT_DIR}')

# ── copy input data to output folder ─────────────────────────────────────────
shutil.copy(JSON_PATH,   os.path.join(OUTPUT_DIR, os.path.basename(JSON_PATH)))
shutil.copy(VESSEL_FILE, os.path.join(OUTPUT_DIR, os.path.basename(VESSEL_FILE)))
print(f'Copied: {os.path.basename(JSON_PATH)}, {os.path.basename(VESSEL_FILE)}')

# ── convert CSV vessel to Kisslinger format if needed ────────────────────────
def _ensure_kisslinger(path, out_dir):
    """Return a Kisslinger-format vessel file, converting from CSV on first call.

    The big_torus vessel is stored as a CSV (Phi_Deg, Point_Index, R_mm, Z_mm)
    rather than the standard Kisslinger format used by the other vessels.
    This converts it to Kisslinger (R/Z in cm) and caches the result.
    """
    with open(path) as fh:
        first_line = fh.readline()
    if ',' not in first_line:
        return path, 'cm'   # already Kisslinger, units are cm

    out = os.path.join(out_dir,
                       os.path.splitext(os.path.basename(path))[0] + '_ks.kisslinger')
    if not os.path.exists(out):
        print(f'  Converting CSV vessel → Kisslinger: {os.path.basename(out)} ...')
        df      = pd.read_csv(path)
        phi_vals = sorted(df['Phi_Deg'].unique())
        nphi    = len(phi_vals)
        npts    = int(df.groupby('Phi_Deg').size().iloc[0])
        nfp_v   = round(360.0 / phi_vals[-1]) if phi_vals[-1] > 0 else 1
        name    = os.path.splitext(os.path.basename(path))[0]
        df_s    = df.sort_values(['Phi_Deg', 'Point_Index'])
        r_cm    = df_s['R_mm'].values / 10.0
        z_cm    = df_s['Z_mm'].values / 10.0
        with open(out, 'w') as fh:
            fh.write(f'{name}\n{nphi} {npts} {nfp_v} 0.0 0.0\n')
            for i, phi in enumerate(phi_vals):
                fh.write(f'{phi:.3f}\n')
                sl = slice(i * npts, (i + 1) * npts)
                lines = '\n'.join(
                    f'  {r:.10f} {z:.10f}' for r, z in zip(r_cm[sl], z_cm[sl]))
                fh.write(lines + '\n')
        print(f'    Done ({nphi} planes × {npts} pts, nfp={nfp_v})')
    else:
        print(f'  Using cached Kisslinger vessel: {os.path.basename(out)}')
    return out, 'cm'

VESSEL_FILE, VESSEL_UNITS = _ensure_kisslinger(VESSEL_FILE, OUTPUT_DIR)

# ── load simsopt JSON ─────────────────────────────────────────────────────────
print(f'\nLoading simsopt JSON: {os.path.basename(JSON_PATH)} ...')

data    = simsopt_load(JSON_PATH)
# graph[0] is a BoozerSurface directly (old flat format) or a list wrapping one (new nested format)
bs_surf = data[0][0] if isinstance(data[0], (list, tuple)) else data[0]
bs   = bs_surf.biotsavart
surf = bs_surf.surface
nfp  = surf.nfp

def _count_coils(field):
    if hasattr(field, 'coils'):
        return len(field.coils)
    return sum(_count_coils(bf) for bf in getattr(field, 'Bfields', []))

print(f'  nfp={nfp},  {_count_coils(bs)} coils,  surface mpol={surf.mpol} ntor={surf.ntor}')

# ── extract X-points (PeriodicFieldLine curves) ───────────────────────────────
def _xpoint_rz_at_phi(curve, phi_rad):
    """Return (R, Z) of a periodic field-line curve at a given toroidal angle."""
    gamma = curve.gamma()                         # (N, 3) XYZ [m]
    phi_c = np.unwrap(np.arctan2(gamma[:, 1], gamma[:, 0]))  # monotone phi
    R_c   = np.sqrt(gamma[:, 0]**2 + gamma[:, 1]**2)
    Z_c   = gamma[:, 2]
    # fold phi_rad into the range covered by the curve (handles nfp periodicity)
    phi_span = phi_c[-1] - phi_c[0]
    phi_target = phi_c[0] + (phi_rad - phi_c[0]) % phi_span
    idx = int(np.argmin(np.abs(phi_c - phi_target)))
    return float(R_c[idx]), float(Z_c[idx])

xpoint_markers = []
for item in data:
    if not isinstance(item, (list, tuple)):
        item = [item]
    for obj in item:
        if type(obj).__name__ == 'PeriodicFieldLine':
            try:
                r_xp, z_xp = _xpoint_rz_at_phi(obj.curve, args.phi)
                xpoint_markers.append((r_xp, z_xp))
                print(f'  X-point ({type(obj).__name__}): R={r_xp:.4f} m  Z={z_xp:.4f} m  (at phi={args.phi:.4f} rad)')
            except Exception as e:
                print(f'  Warning: could not evaluate X-point curve ({e})')

if not xpoint_markers:
    print('  No PeriodicFieldLine (X-point) objects found in JSON')



# ── load vessel → mgrid domain bounds ────────────────────────────────────────
vessel         = Torosurf.loadtxt(VESSEL_FILE, units=VESSEL_UNITS)
# use phi=0 for domain bounds — gives tightest box valid for all phi slices
vessel_contour0 = vessel.rzslice(0.0, units='m')
vc0 = vessel_contour0.nodes   # (nv, 2): R, Z [m]

margin = 0.10
Rlo = vc0[:, 0].min();  Rhi = vc0[:, 0].max()
Zlo = vc0[:, 1].min();  Zhi = vc0[:, 1].max()
rmin = Rlo - margin * (Rhi - Rlo);  rmax = Rhi + margin * (Rhi - Rlo)
zmin = Zlo - margin * (Zhi - Zlo);  zmax = Zhi + margin * (Zhi - Zlo)
print(f'\nVessel at phi=0°:  R=[{Rlo:.3f}, {Rhi:.3f}] m   Z=[{Zlo:.3f}, {Zhi:.3f}] m')
print(f'Mgrid domain:      R=[{rmin:.3f}, {rmax:.3f}] m   Z=[{zmin:.3f}, {zmax:.3f}] m')

# ── generate mgrid (skip if already exists for the same resolution) ───────────
MGRID_FILE = os.path.join(OUTPUT_DIR,
                           f'mgrid_nr{args.nr}_nz{args.nz}_nphi{args.nphi}.nc')
if os.path.exists(MGRID_FILE):
    print(f'\nUsing cached mgrid: {os.path.basename(MGRID_FILE)}')
else:
    print(f'\nGenerating mgrid  (nr={args.nr}, nz={args.nz}, nphi={args.nphi}) ...')
    bs.to_mgrid(MGRID_FILE, nr=args.nr, nz=args.nz, nphi=args.nphi,
                rmin=rmin, rmax=rmax, zmin=zmin, zmax=zmax, nfp=nfp)
    print(f'  Saved: {os.path.basename(MGRID_FILE)}')

# ── vessel contour at requested phi (for grid masking and plot) ───────────────
vessel_contour = vessel.rzslice(phi_deg, units='m')
vc = vessel_contour.nodes   # (nv, 2): R, Z [m]

Rlo_s, Rhi_s = vc[:, 0].min(), vc[:, 0].max()
Zlo_s, Zhi_s = vc[:, 1].min(), vc[:, 1].max()
print(f'\nVessel at phi={args.phi:.4f} rad ({phi_deg:.2f}°): '
      f'R=[{Rlo_s:.3f}, {Rhi_s:.3f}] m   Z=[{Zlo_s:.3f}, {Zhi_s:.3f}] m')

# small margin so grid encloses the vessel contour completely
gmargin = 0.05
Rlo_g = Rlo_s - gmargin * (Rhi_s - Rlo_s);  Rhi_g = Rhi_s + gmargin * (Rhi_s - Rlo_s)
Zlo_g = Zlo_s - gmargin * (Zhi_s - Zlo_s);  Zhi_g = Zhi_s + gmargin * (Zhi_s - Zlo_s)

# ── LCFS overlay from loaded surface ─────────────────────────────────────────
lcfs_r, lcfs_z = None, None
try:
    surf_hi = SurfaceXYZTensorFourier(
        mpol=surf.mpol, ntor=surf.ntor, nfp=surf.nfp, stellsym=surf.stellsym,
        quadpoints_phi=np.linspace(0, 1, 128, endpoint=False),
        quadpoints_theta=np.linspace(0, 1, 256, endpoint=False))
    surf_hi.x = surf.x.copy()
    phis_deg  = np.linspace(0, 360, 128, endpoint=False)
    idx       = np.argmin(np.abs(phis_deg - phi_deg))
    gamma     = surf_hi.gamma()
    lcfs_r    = np.sqrt(gamma[idx, :, 0]**2 + gamma[idx, :, 1]**2)
    lcfs_z    = gamma[idx, :, 2]
    lcfs_r    = np.append(lcfs_r, lcfs_r[0])
    lcfs_z    = np.append(lcfs_z, lcfs_z[0])
    print('  LCFS extracted from surface')
except Exception as e:
    print(f'  Warning: could not extract LCFS ({e})')

# build Polygon2d for grid masking (drop repeated closing point)
lcfs_polygon = None
if lcfs_r is not None:
    lcfs_polygon = Polygon2d(np.column_stack([lcfs_r[:-1], lcfs_z[:-1]]))

# ── change to output dir (flare writes grid/dat files relative to cwd) ───────
os.chdir(OUTPUT_DIR)



# ── initialize flare model programmatically ───────────────────────────────────
print(f'\nInitializing flare model ...')
boundary = {'wall': model.Torosurf(VESSEL_FILE, stellarator_symmetry=True, units=VESSEL_UNITS)}
equi3d   = model.Equi3d_Mgrid(MGRID_FILE, amplitudes=np.ones(1))
model.init(boundary, equi3d)

# ── R-Z grid clipped to vessel interior ──────────────────────────────────────
r_pts  = np.linspace(Rlo_g, Rhi_g, args.res)
z_pts  = np.linspace(Zlo_g, Zhi_g, args.res)
rzmesh = R3grid.rzmesh(r_pts, z_pts, phi_deg)
rzmesh.domain = remove_nodes2d(rzmesh.domain,
                               remove_inside=lcfs_polygon,
                               remove_outside=vessel_contour)
n_nodes = rzmesh.domain.nodes.shape[0]

grid_file = f'rzslice_{file_tag}.grid'
dat_file  = f'rzslice_{file_tag}.dat'

if os.path.exists(dat_file):
    print(f'Loading cached: {dat_file}')
    d = Dataset.loadtxt(dat_file)
else:
    rzmesh.savetxt(grid_file)
    print(f'Grid: {n_nodes:,} nodes inside vessel  (from {args.res}² = {args.res**2:,})')

    # ── field-line connection length ──────────────────────────────────────────
    print(f'Tracing field lines  (max {args.maxlen} m) ...')
    tasks.fieldline_connection(grid_file, args.maxlen, output=dat_file, ierr=True)
    d = Dataset.loadtxt(dat_file)
ierr_bwd = d['ierr_bwd'].values.flatten().astype(int)
ierr_fwd = d['ierr_fwd'].values.flatten().astype(int)
SUCCESS_CODES = {0, -1001, -1002, -1003, -1004}
n_total  = len(ierr_bwd)
fail_b   = ~np.isin(ierr_bwd, list(SUCCESS_CODES))
fail_f   = ~np.isin(ierr_fwd, list(SUCCESS_CODES))
n_fail_b = int(fail_b.sum())
n_fail_f = int(fail_f.sum())
n_fail   = int((fail_b | fail_f).sum())

IERR_LABELS = {
     0:     'success (reached end / max arc-length)',
    -1001:  'hit boundary (normal divertor/wall strike)',
    -1002:  'reached max arc-length',
    -1003:  'reached max poloidal turns',
    -1004:  'below min psiN',
     1:     'ODE: excess work',
     2:     'ODE: excess accuracy requested',
     3:     'ODE: illegal input',
     4:     'ODE: repeated error-test failures',
     5:     'ODE: repeated convergence failures',
     6:     'ODE: error weight became zero',
     7:     'ODE: step size too small (Bt ≈ 0)',
}

print(f'\n── Field-line tracing summary ────────────────────────────────')
print(f'   Total nodes traced : {n_total:>6,}')
print(f'   Failed (bwd or fwd): {n_fail:>6,}  ({100*n_fail/n_total:.1f} %)')
if n_fail > 0:
    print(f'   Failed backward    : {n_fail_b:>6,}')
    print(f'   Failed forward     : {n_fail_f:>6,}')
    print()
    for direction, codes, mask in [('bwd', ierr_bwd, fail_b),
                                    ('fwd', ierr_fwd, fail_f)]:
        unique, counts = np.unique(codes[mask], return_counts=True)
        if len(unique):
            print(f'   ODE failure codes ({direction}):')
            for code, count in zip(unique, counts):
                label = IERR_LABELS.get(int(code), f'unknown code {int(code)}')
                print(f'     {int(code):6d}  {label:<42s}  {count:>6,}  ({100*count/n_total:.1f} %)')
print(f'──────────────────────────────────────────────────────────────\n')

# ── plot ──────────────────────────────────────────────────────────────────────
viridis = mpl.colormaps['viridis'].copy()
viridis.colors[0] = [1, 1, 1]   # wall-adjacent (Lc ≈ 0) → white

lc_vals = d['Lc'].values.flatten()
lc_max  = float(lc_vals.max())
lc_min  = float(lc_vals[lc_vals > 0].min()) if (lc_vals > 0).any() else 1.0

fig, ax = plt.subplots(figsize=(5, 6))
plt.sca(ax)
#d['Lc'].plot(vmin=lc_min, vmax=lc_max, extend='max', cmap=viridis, vlabel=r'$L_c$ [m]')
d['Lc'].plot(vmin=lc_min, vmax=lc_max, cmap=viridis, vlabel=r'$L_c$ [m]')

ax.plot(vc[:, 0], vc[:, 1], 'k-', lw=0.8, label='vessel')
if lcfs_r is not None:
    ax.fill(lcfs_r, lcfs_z, color='white', zorder=2)
    ax.plot(lcfs_r, lcfs_z, 'k--', lw=0.8, label='LCFS', zorder=3)
for i, (r_xp, z_xp) in enumerate(xpoint_markers):
    label = 'X-point' if i == 0 else None
    ax.plot(r_xp, z_xp, 'rx', ms=8, mew=1.5, label=label, zorder=5)

# delete inital colorbar (from xarray plotting) so we can add a custom one with the right size
ax.collections[0].colorbar.remove()

#reduce size of colorbar 
cbar = plt.colorbar(ax.collections[0], label =r'$L_c$ [m]', ax=ax, pad=0.05, shrink=0.5)
cbar.ax.tick_params(labelsize=12)

#add .json info in the bottom left corner
json_info = f'{os.path.basename(JSON_PATH)}'
plt.text(0.01, 0.01, json_info, transform=ax.transAxes, fontsize=6, verticalalignment='bottom', horizontalalignment='left', bbox=dict(facecolor='white', alpha=0.5, edgecolor='none', pad=1))

ax.legend(fontsize=7, loc='upper left', framealpha=0.7)
ax.set_xlabel('R [m]')
ax.set_ylabel('Z [m]')
ax.set_title(f'$L_c$   φ={args.phi:.4f} rad ({phi_deg:.2f}°)   {args.vessel}   max {args.maxlen:.0f} m',
             fontsize=8)
ax.set_aspect('equal')

out_png = os.path.join(OUTPUT_DIR, f'connection_length_{file_tag}.png')
plt.tight_layout()
plt.savefig(out_png, dpi=150, bbox_inches='tight')
print(f'Saved: {out_png}')
