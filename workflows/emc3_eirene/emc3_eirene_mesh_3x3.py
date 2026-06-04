#!/usr/bin/env python3
"""
EMC3-EIRENE 3×3 magnetic-mesh cross-section plot (structured / FLARE-native mesh).

Reads FLARE's ``geometry/grid3D.dat`` (the EMC3 grid written by ``flare mgen`` /
``flare_mmesh.generator`` for the *structured* generic-layout mesh) and draws the mesh
on top of the vessel + LCFS at 9 toroidal angles across one stellarator-symmetric
half-period.  Style mirrors ``workflows/emc3_lite/emc3_lite_mesh_3x3.py`` (vessel grey
fill + black outline, LCFS white fill + dashed outline, mesh cornflower-blue lines),
and additionally overlays the guiding contours (``gc*.dat``) and inner boundaries used
to build the structured base mesh.

FLARE's ``grid3D.dat`` differs from EMC3-Lite's ``GRID_3D.txt`` only in that it has **no
leading NZONET line** — it starts directly with ``NRAD NPOL NTOR``.

Output: ``<run_dir>/mesh_3x3.pdf``

Usage (from repo root):
    python workflows/emc3_eirene/emc3_eirene_mesh_3x3.py \\
        --run-dir runs/emc3_eirene/orginal_designA_scaled \\
        --json    /data/common/raffael.wendlinger/data/orginal_designA_scaled/designA_after_scaled.json \\
        --vessel  /data/common/raffael.wendlinger/data/boundries/extended_vessel.kisslinger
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
                    help='simsopt archive JSON (for LCFS overlay)')
parser.add_argument('--vessel', default=None, metavar='FILE',
                    help='vessel kisslinger file (R/Z in cm)')
parser.add_argument('--n-show', type=int, default=9,
                    help='number of phi slices to display (3×3 = 9)')
parser.add_argument('--base-phi', type=float, default=None,
                    help='toroidal angle [deg] of the base plane where the guiding '
                         'contours are defined (default: mid of the phi range). The '
                         'gc overlay is only drawn on the nearest panel.')
args = parser.parse_args()

RUN_DIR   = os.path.abspath(args.run_dir)
GEO_DIR   = os.path.join(RUN_DIR, 'geometry')
GRID_FILE = os.path.join(GEO_DIR, 'grid3D.dat')
OUT_PDF   = os.path.join(RUN_DIR, 'mesh_3x3.pdf')
if not os.path.exists(GRID_FILE):
    sys.exit(f'ERROR: grid3D.dat not found at {GRID_FILE}\n'
             f'Run the structured EMC3-EIRENE setup first.')

from preprocessing.kisslinger import vessel_contour_at_phi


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
            R[K] = np.array(vals[:N]).reshape(NPOL, NRAD).T   # Fortran col-major
            vals = []
            while len(vals) < N:
                vals.extend(float(x) for x in fh.readline().split())
            Z[K] = np.array(vals[:N]).reshape(NPOL, NRAD).T
    dead = (R == 0.0) & (Z == 0.0)
    R[dead] = np.nan
    Z[dead] = np.nan
    return R * 0.01, Z * 0.01, phi    # cm → m


def load_lcfs(json_path, phi_targets_deg):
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
        print(f'  WARNING: LCFS load failed ({e})')
    return out


def load_guiding_contours(geo_dir):
    """Load gc*.dat + inner-boundary .dat curves (metres) for overlay."""
    out = []
    files = (sorted(glob.glob(os.path.join(geo_dir, 'gc*.dat')),
                    key=lambda p: int(''.join(c for c in os.path.basename(p)
                                              if c.isdigit()) or 0))
             + [os.path.join(geo_dir, n) for n in
                ('1st_inner_boundary0.dat', '2nd_inner_boundary0.dat')])
    for f in files:
        if not os.path.exists(f):
            continue
        try:
            d = np.loadtxt(f, comments=['#', '*'])
            if d.ndim == 2 and d.shape[1] >= 2:
                out.append((os.path.basename(f), d[:, 0], d[:, 1]))
        except Exception:
            pass
    return out


# ── read mesh ──────────────────────────────────────────────────────────────────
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
# guiding contours are defined only at the base plane → overlay on the nearest panel
base_phi = args.base_phi if args.base_phi is not None else 0.5 * (phi_mesh[0] + phi_mesh[-1])
iphi_gc = min(iphi_list, key=lambda k: abs(phi_mesh[k] - base_phi))
print(f'  {len(gc_curves)} guiding/boundary contours (overlaid at base plane '
      f'phi={phi_mesh[iphi_gc]:.1f}°)')

lcfs_data = {}
if args.json and os.path.exists(args.json):
    lcfs_data = load_lcfs(args.json, [phi_mesh[i] for i in iphi_list])

# vessel contours + global bounds
all_vR, all_vZ = [], []
vessel_contours = {}
if args.vessel and os.path.exists(args.vessel):
    for iphi in iphi_list:
        try:
            vR, vZ, _ = vessel_contour_at_phi(args.vessel, phi_mesh[iphi])
            if vR is not None:
                vessel_contours[iphi] = (vR, vZ)
                all_vR.append(vR); all_vZ.append(vZ)
        except Exception:
            pass

if all_vR:
    vR_g = np.concatenate(all_vR); vZ_g = np.concatenate(all_vZ)
    pad_r = 0.03 * (vR_g.max() - vR_g.min())
    pad_z = 0.03 * (vZ_g.max() - vZ_g.min())
    xlim = (vR_g.min() - pad_r, vR_g.max() + pad_r)
    ylim = (vZ_g.min() - pad_z, vZ_g.max() + pad_z)
else:
    xlim = (np.nanmin(R_mesh), np.nanmax(R_mesh))
    ylim = (np.nanmin(Z_mesh), np.nanmax(Z_mesh))

# ── figure layout (mirrors FLARE/emc3_lite mmesh 3×3) ────────────────────────────
R_span, Z_span = xlim[1] - xlim[0], ylim[1] - ylim[0]
cell_w = 2.79
cell_h = cell_w * Z_span / R_span * 0.80
lm, rm, tm, bm = 0.55, 0.55, 0.75, 0.38
fw = NCOLS * cell_w + lm + rm
fh = NROWS * cell_h + tm + bm
l, r = lm / fw, 1.0 - rm / fw
t, b = 1.0 - tm / fh, bm / fh

fig, axes = plt.subplots(NROWS, NCOLS, figsize=(fw, fh), sharex=True, sharey=True,
                         gridspec_kw={'hspace': 0, 'wspace': 0}, squeeze=False)

for i, iphi in enumerate(iphi_list):
    ax = axes[i // NCOLS][i % NCOLS]
    pd = phi_mesh[iphi]

    if iphi in vessel_contours:
        vR, vZ = vessel_contours[iphi]
        ax.fill(vR, vZ, color='lightgrey', alpha=0.25)
        ax.plot(np.append(vR, vR[0]), np.append(vZ, vZ[0]), 'k-', lw=0.8)

    if pd in lcfs_data:
        Rl, Zl = lcfs_data[pd]
        ax.fill(np.append(Rl, Rl[0]), np.append(Zl, Zl[0]), color='white', zorder=2)
        ax.plot(np.append(Rl, Rl[0]), np.append(Zl, Zl[0]), 'k--', lw=0.8, zorder=3)

    Rs, Zs = R_mesh[iphi], Z_mesh[iphi]
    px, py = [], []
    for ir in range(NRAD):
        px.extend(list(Rs[ir]) + [Rs[ir, 0], np.nan])
        py.extend(list(Zs[ir]) + [Zs[ir, 0], np.nan])
    ax.plot(px, py, color='cornflowerblue', lw=0.25, alpha=0.6, rasterized=True, zorder=4)
    rx, ry = [], []
    for ip in range(NPOL):
        rx.extend(list(Rs[:, ip]) + [np.nan])
        ry.extend(list(Zs[:, ip]) + [np.nan])
    ax.plot(rx, ry, color='cornflowerblue', lw=0.25, alpha=0.6, rasterized=True, zorder=4)

    # guiding contours are defined only at the base plane → overlay there only
    if iphi == iphi_gc:
        for _, gR, gZ in gc_curves:
            ax.plot(gR, gZ, color='darkorange', lw=0.5, alpha=0.8, zorder=5)

    ax.text(0.03, 0.97, f'φ = {pd:.1f}°', transform=ax.transAxes, fontsize=7,
            va='top', ha='left',
            bbox=dict(facecolor='white', alpha=0.65, edgecolor='none', pad=2), zorder=6)
    ax.set_xlabel('R [m]', fontsize=7)
    ax.set_ylabel('Z [m]', fontsize=7)
    ax.tick_params(labelsize=6)
    ax.label_outer()

for i in range(N_SHOW, NROWS * NCOLS):
    axes[i // NCOLS][i % NCOLS].set_visible(False)

axes[0, 0].set_xlim(xlim)
axes[0, 0].set_ylim(ylim)
fig.subplots_adjust(left=l, right=r, top=t, bottom=b, hspace=0, wspace=0)

leg = [
    Line2D([0], [0], color='k', lw=0.8, label='Vessel'),
    Line2D([0], [0], color='k', ls='--', lw=0.8, label='LCFS'),
    Line2D([0], [0], color='cornflowerblue', lw=0.8, label='Mesh'),
    Line2D([0], [0], color='darkorange', lw=0.8, label='Guiding contours'),
]
fig.legend(handles=leg, fontsize=7, ncol=4,
           bbox_to_anchor=((l + r) / 2, b - 0.01), bbox_transform=fig.transFigure,
           loc='upper center', framealpha=0.8)

fig.savefig(OUT_PDF, dpi=200)
print(f'Wrote {OUT_PDF}')
