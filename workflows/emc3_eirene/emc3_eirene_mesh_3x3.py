#!/usr/bin/env python3
"""
EMC3-EIRENE 3×3 magnetic-mesh cross-section plot (structured / FLARE-native mesh).

Reads FLARE's ``geometry/grid3D.dat`` and draws the mesh on top of the vessel +
simsopt optimisation surface at 9 toroidal angles across one stellarator-symmetric
half-period.  Guiding contours (``gc*.dat``) and inner-boundary curves are overlaid
on **every** panel in distinct colours for reference.

Output: ``<run_dir>/mesh_3x3.pdf``

Usage (from repo root):
    python workflows/emc3_eirene/emc3_eirene_mesh_3x3.py \\
        --run-dir runs/emc3_eirene/orginal_designA_scaled \\
        --json    /data/.../designA_after_scaled.json \\
        --vessel  /data/.../boundries/extended_vessel.kisslinger
"""

import argparse
import glob
import os
import sys

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.dirname(os.path.dirname(SCRIPT_DIR))

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--run-dir', required=True, metavar='DIR',
                    help='EMC3-EIRENE run directory (contains geometry/grid3D.dat)')
parser.add_argument('--json', default=None, metavar='FILE',
                    help='simsopt archive JSON (for optimisation surface overlay)')
parser.add_argument('--vessel', default=None, metavar='FILE',
                    help='vessel kisslinger file (R/Z in cm); auto-detected if omitted')
parser.add_argument('--n-show', type=int, default=9,
                    help='number of phi slices to display (3×3 = 9)')
args = parser.parse_args()

RUN_DIR   = os.path.abspath(args.run_dir)
GEO_DIR   = os.path.join(RUN_DIR, 'geometry')
GRID_FILE = os.path.join(GEO_DIR, 'grid3D.dat')
OUT_PDF   = os.path.join(RUN_DIR, 'mesh_3x3.pdf')
if not os.path.exists(GRID_FILE):
    sys.exit(f'ERROR: grid3D.dat not found at {GRID_FILE}')

# ── auto-detect vessel if not supplied ────────────────────────────────────────
vessel_file = args.vessel
if vessel_file is None:
    # try vessel written by setup.py next to the JSON
    _candidates = [
        os.path.join(RUN_DIR, 'vessel_from_json.kisslinger'),
    ] + glob.glob(os.path.join(RUN_DIR, '*.kisslinger'))
    for c in _candidates:
        if os.path.exists(c):
            vessel_file = c
            print(f'  Auto-detected vessel: {os.path.basename(vessel_file)}')
            break
    if vessel_file is None:
        print('  WARNING: no vessel file found; vessel outline will be omitted.')

from preprocessing.kisslinger import vessel_contour_at_phi


# ── colour palette for guiding contours ──────────────────────────────────────
# gc*.dat files + inner boundaries — assign a distinct colour to each curve.
GC_CMAP = plt.get_cmap('plasma')


def _gc_color(i, n_total):
    """Map curve index i (0-based) to a colour from the plasma colourmap."""
    if n_total <= 1:
        return GC_CMAP(0.7)
    return GC_CMAP(0.15 + 0.7 * i / (n_total - 1))


def read_grid_3d_flare(path):
    """Parse FLARE's grid3D.dat (single zone, no leading NZONET line).

    Returns R, Z (NTOR, NRAD, NPOL) in metres and phi_planes (NTOR,) in degrees.
    """
    with open(path) as fh:
        toks = fh.readline().split()
        NRAD, NPOL, NTOR = int(toks[0]), int(toks[1]), int(toks[2])
        N = NRAD * NPOL
        phi = np.zeros(NTOR)
        R = np.zeros((NTOR, NRAD, NPOL))
        Z = np.zeros((NTOR, NRAD, NPOL))
        for K in range(NTOR):
            phi[K] = float(fh.readline().strip())
            vals = []
            while len(vals) < N:
                vals.extend(float(x) for x in fh.readline().split())
            R[K] = np.array(vals[:N]).reshape(NPOL, NRAD).T
            vals = []
            while len(vals) < N:
                vals.extend(float(x) for x in fh.readline().split())
            Z[K] = np.array(vals[:N]).reshape(NPOL, NRAD).T
    dead = (R == 0.0) & (Z == 0.0)
    R[dead] = np.nan
    Z[dead] = np.nan
    return R * 0.01, Z * 0.01, phi    # cm → m


def load_opt_surface(json_path, phi_targets_deg):
    """Load the simsopt optimisation surface (NOT the LCFS) at each target phi."""
    out = {}
    try:
        from simsopt._core import load as simsopt_load
        from simsopt.geo import SurfaceXYZTensorFourier
        data = simsopt_load(json_path)
        bssurf = data[0][0] if isinstance(data[0], (list, tuple)) else data[0]
        surf = bssurf.surface
        hi = SurfaceXYZTensorFourier(
            mpol=surf.mpol, ntor=surf.ntor, nfp=surf.nfp, stellsym=surf.stellsym,
            quadpoints_phi=np.linspace(0, 1, 256, endpoint=False),
            quadpoints_theta=np.linspace(0, 1, 256, endpoint=False))
        hi.x = surf.x.copy()
        gamma = hi.gamma()
        phis = np.linspace(0, 360, 256, endpoint=False)
        for phi in phi_targets_deg:
            g = gamma[int(np.argmin(np.abs(phis - (phi % 360.0))))]
            out[phi] = (np.hypot(g[:, 0], g[:, 1]), g[:, 2])
    except Exception as e:
        print(f'  WARNING: optimisation surface load failed ({e})')
    return out


def load_guiding_contours(geo_dir):
    """Load gc*.dat + inner-boundary curves (metres).

    Returns list of (label, R_array, Z_array) sorted from outermost gc
    down to inner boundaries.
    """
    gc_files = sorted(
        glob.glob(os.path.join(geo_dir, 'gc*.dat')),
        key=lambda p: int(''.join(c for c in os.path.basename(p) if c.isdigit()) or 0),
        reverse=True,   # gc4 (outermost) first → plasma-colourmap goes outward→inward
    )
    ib_files = [os.path.join(geo_dir, n) for n in
                ('1st_inner_boundary0.dat', '2nd_inner_boundary0.dat')]
    all_files = gc_files + [f for f in ib_files if os.path.exists(f)]
    out = []
    for f in all_files:
        if not os.path.exists(f):
            continue
        try:
            d = np.loadtxt(f, comments=['#', '*'])
            if d.ndim == 2 and d.shape[1] >= 2:
                label = os.path.basename(f).replace('.dat', '')
                out.append((label, d[:, 0], d[:, 1]))
        except Exception:
            pass
    return out


# ── read mesh ─────────────────────────────────────────────────────────────────
print(f'Reading {GRID_FILE} ...')
R_mesh, Z_mesh, phi_mesh = read_grid_3d_flare(GRID_FILE)
NTOR, NRAD, NPOL = R_mesh.shape
print(f'  grid3D: NTOR={NTOR}, NRAD={NRAD}, NPOL={NPOL}; '
      f'phi [{phi_mesh[0]:.1f}, {phi_mesh[-1]:.1f}]°')

N_SHOW = args.n_show
NCOLS  = int(round(np.sqrt(N_SHOW)))
NROWS  = (N_SHOW + NCOLS - 1) // NCOLS
iphi_list = [int(round(k)) for k in np.linspace(0, NTOR - 1, N_SHOW)]

gc_curves = load_guiding_contours(GEO_DIR)
n_gc = len(gc_curves)
print(f'  {n_gc} guiding/boundary contours loaded')

# ── map each gc curve to a mesh radial index at the base plane ────────────────
# The gc*.dat curves are 2-D cross-sections at the base phi.  We find the
# radial ring in the mesh (at the panel closest to the base phi) whose mean R
# best matches each gc curve's mean R — these indices are then used on every
# panel so the drawn rings correctly follow field lines to each subplot's phi.
_base_phi_approx = 0.5 * (phi_mesh[0] + phi_mesh[-1])
_iphi_base = min(range(NTOR), key=lambda k: abs(phi_mesh[k] - _base_phi_approx))

def _gc_radial_indices(gc_curves, R_mesh, iphi_base):
    """Return a mesh radial index for each gc curve, matched by mean R."""
    if not gc_curves:
        return []
    mesh_R_mean = np.nanmean(R_mesh[iphi_base], axis=1)   # (NRAD,) mean over NPOL
    indices = []
    for _, gR, _ in gc_curves:
        gc_R = np.nanmean(gR)
        indices.append(int(np.argmin(np.abs(mesh_R_mean - gc_R))))
    return indices

gc_ir_indices = _gc_radial_indices(gc_curves, R_mesh, _iphi_base)

# Fallback: if no gc files, evenly sample the mesh radial dimension
if not gc_ir_indices:
    n_sample = 5
    gc_ir_indices = [int(round(k)) for k in np.linspace(0, NRAD - 1, n_sample)]
    gc_colors = [_gc_color(i, n_sample) for i in range(n_sample)]
    gc_curves  = [(f'ir={ir}', None, None) for ir in gc_ir_indices]
    n_gc = n_sample

print(f'  Guiding radial indices (mesh): {gc_ir_indices}')

opt_surf_data = {}
if args.json and os.path.exists(args.json):
    opt_surf_data = load_opt_surface(args.json, [phi_mesh[i] for i in iphi_list])

# ── load vessel + compute global axis limits ──────────────────────────────────
all_vR, all_vZ = [], []
vessel_contours = {}
if vessel_file and os.path.exists(vessel_file):
    for iphi in iphi_list:
        try:
            vR, vZ, _ = vessel_contour_at_phi(vessel_file, phi_mesh[iphi])
            if vR is not None and len(vR) > 0:
                vessel_contours[iphi] = (vR, vZ)
                all_vR.append(vR)
                all_vZ.append(vZ)
        except Exception:
            pass

if all_vR:
    vR_g = np.concatenate(all_vR)
    vZ_g = np.concatenate(all_vZ)
    pad_r = 0.04 * (vR_g.max() - vR_g.min())
    pad_z = 0.04 * (vZ_g.max() - vZ_g.min())
    xlim = (vR_g.min() - pad_r, vR_g.max() + pad_r)
    ylim = (vZ_g.min() - pad_z, vZ_g.max() + pad_z)
else:
    # fall back to mesh extent, with generous padding to avoid clipping
    mesh_R = R_mesh[np.isfinite(R_mesh)]
    mesh_Z = Z_mesh[np.isfinite(Z_mesh)]
    pad_r = 0.15 * (mesh_R.max() - mesh_R.min())
    pad_z = 0.15 * (mesh_Z.max() - mesh_Z.min())
    xlim = (mesh_R.min() - pad_r, mesh_R.max() + pad_r)
    ylim = (mesh_Z.min() - pad_z, mesh_Z.max() + pad_z)

# ── figure layout ─────────────────────────────────────────────────────────────
R_span, Z_span = xlim[1] - xlim[0], ylim[1] - ylim[0]
cell_w = 2.79
cell_h = cell_w * Z_span / R_span * 0.80
lm, rm, tm, bm = 0.55, 0.55, 0.75, 0.45
fw = NCOLS * cell_w + lm + rm
fh = NROWS * cell_h + tm + bm
l, r = lm / fw, 1.0 - rm / fw
t, b = 1.0 - tm / fh, bm / fh

fig, axes = plt.subplots(NROWS, NCOLS, figsize=(fw, fh), sharex=True, sharey=True,
                         gridspec_kw={'hspace': 0, 'wspace': 0}, squeeze=False)

gc_colors = [_gc_color(i, n_gc) for i in range(n_gc)]

for i, iphi in enumerate(iphi_list):
    ax = axes[i // NCOLS][i % NCOLS]
    pd = phi_mesh[iphi]

    # vessel
    if iphi in vessel_contours:
        vR, vZ = vessel_contours[iphi]
        ax.fill(vR, vZ, color='lightgrey', alpha=0.25, zorder=1)
        ax.plot(np.append(vR, vR[0]), np.append(vZ, vZ[0]),
                color='dimgrey', lw=0.8, zorder=2)

    # optimisation surface (NOT the LCFS)
    if pd in opt_surf_data:
        Rl, Zl = opt_surf_data[pd]
        ax.fill(np.append(Rl, Rl[0]), np.append(Zl, Zl[0]),
                color='white', zorder=3)
        ax.plot(np.append(Rl, Rl[0]), np.append(Zl, Zl[0]),
                color='black', ls='--', lw=0.8, zorder=4)

    # mesh flux tubes (radial + poloidal lines)
    Rs, Zs = R_mesh[iphi], Z_mesh[iphi]
    px, py = [], []
    for ir in range(NRAD):
        px.extend(list(Rs[ir]) + [Rs[ir, 0], np.nan])
        py.extend(list(Zs[ir]) + [Zs[ir, 0], np.nan])
    ax.plot(px, py, color='cornflowerblue', lw=0.25, alpha=0.6,
            rasterized=True, zorder=5)
    rx, ry = [], []
    for ip in range(NPOL):
        rx.extend(list(Rs[:, ip]) + [np.nan])
        ry.extend(list(Zs[:, ip]) + [np.nan])
    ax.plot(rx, ry, color='cornflowerblue', lw=0.25, alpha=0.6,
            rasterized=True, zorder=5)

    # guiding contours: radial rings from the mesh at this phi, each in its own colour
    for j, ir in enumerate(gc_ir_indices):
        Rg = R_mesh[iphi, ir, :]
        Zg = Z_mesh[iphi, ir, :]
        # close the poloidal loop and drop NaN segments
        Rg = np.append(Rg, Rg[0])
        Zg = np.append(Zg, Zg[0])
        mask = np.isfinite(Rg) & np.isfinite(Zg)
        if mask.any():
            ax.plot(Rg[mask], Zg[mask],
                    color=gc_colors[j], lw=0.7, alpha=0.9, zorder=6)

    ax.text(0.03, 0.97, f'φ = {pd:.1f}°', transform=ax.transAxes, fontsize=7,
            va='top', ha='left',
            bbox=dict(facecolor='white', alpha=0.65, edgecolor='none', pad=2), zorder=7)
    ax.set_xlabel('R [m]', fontsize=7)
    ax.set_ylabel('Z [m]', fontsize=7)
    ax.tick_params(labelsize=6)
    ax.label_outer()

for i in range(N_SHOW, NROWS * NCOLS):
    axes[i // NCOLS][i % NCOLS].set_visible(False)

axes[0, 0].set_xlim(xlim)
axes[0, 0].set_ylim(ylim)
fig.subplots_adjust(left=l, right=r, top=t, bottom=b, hspace=0, wspace=0)

# ── legend ────────────────────────────────────────────────────────────────────
leg_handles = [
    Line2D([0], [0], color='dimgrey', lw=0.8, label='Vessel'),
    Line2D([0], [0], color='black', ls='--', lw=0.8, label='Opt. surface'),
    Line2D([0], [0], color='cornflowerblue', lw=0.8, label='Mesh'),
]
# one legend entry per guiding contour, colour-coded
for j, ((label, _, _), ir) in enumerate(zip(gc_curves, gc_ir_indices)):
    nice = label.replace('_inner_boundary0', ' inner bdy').replace('gc', 'GC ')
    leg_handles.append(
        Line2D([0], [0], color=gc_colors[j], lw=0.8, label=f'{nice} (ir={ir})')
    )

n_leg = len(leg_handles)
ncol_leg = min(n_leg, 6)
fig.legend(handles=leg_handles, fontsize=6.5, ncol=ncol_leg,
           bbox_to_anchor=((l + r) / 2, b - 0.01), bbox_transform=fig.transFigure,
           loc='upper center', framealpha=0.8)

fig.savefig(OUT_PDF, dpi=200)
print(f'Wrote {OUT_PDF}')
