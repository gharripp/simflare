#!/usr/bin/env python3
"""
EMC3-Lite 3×3 magnetic-mesh cross-section plot.

Reads GRID_3D.txt (the 3D flux-tube mesh written by EMC3-Lite's MESH step) and
draws the mesh on top of the vessel + LCFS at 9 toroidal angles spread across
one stellarator-symmetric half-period.  Style matches the FLARE mmesh 3×3 plot
in `workflows/heat_flux/firefly_heat_flux.py`:

  • Vessel contour from WALL_DIV/vessel.kisslinger — solid black, light-grey fill
  • LCFS from the simsopt JSON — white fill, dashed black outline
  • Mesh edges — cornflower-blue lines, drawn from GRID_3D.txt

Output: OUTPUT/mesh_3x3.pdf

Prerequisites: the full EMC3-Lite pipeline must have produced GRID_3D.txt
(linked to IN_FILES/GRID_3D.txt).

Usage
-----
    python workflows/emc3_lite/emc3_lite_mesh_3x3.py \\
        --json    /data/common/raffael.wendlinger/data/jellyfish/singular.json \\
        --run-dir runs/emc3_lite/singular
"""

import argparse
import os
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.dirname(os.path.dirname(SCRIPT_DIR))
parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--json', default=None, metavar='FILE',
                    help='simsopt archive JSON (for LCFS overlay)')
parser.add_argument('--run-dir',
                    default=os.path.join(REPO_ROOT, 'runs', 'emc3_lite', 'designA_after_scaled'),
                    metavar='DIR', help='EMC3-Lite run directory')
parser.add_argument('--n-show', type=int, default=9,
                    help='Number of phi slices to display (3×3 = 9)')
args = parser.parse_args()

RUN_DIR     = os.path.abspath(args.run_dir)
OUT_DIR     = os.path.join(RUN_DIR, 'OUTPUT')
GRID_FILE   = os.path.join(RUN_DIR, 'IN_FILES', 'GRID_3D.txt')
if not os.path.exists(GRID_FILE):
    GRID_FILE = os.path.join(RUN_DIR, 'GRID_3D.txt')
VESSEL_FILE = os.path.join(RUN_DIR, 'WALL_DIV', 'vessel.kisslinger')

if not os.path.exists(GRID_FILE):
    sys.exit(f'ERROR: GRID_3D.txt not found at {GRID_FILE}\n'
             f'Run the EMC3-Lite pipeline first.')

# ── helpers ────────────────────────────────────────────────────────────────────
from preprocessing.kisslinger import vessel_contour_at_phi


def read_grid_3d(path):
    """Parse EMC3-Lite's GRID_3D.txt (single zone).

    Returns
    -------
    R, Z : ndarray, shape (NTOR, NRAD, NPOL)
        Mesh-node R, Z coordinates in metres (cm → m conversion done here).
    phi_planes : ndarray, shape (NTOR,)
        Toroidal angles in degrees.
    """
    with open(path) as fh:
        nzonet = int(fh.readline().split()[0])
        if nzonet != 1:
            print(f'  WARNING: NZONET={nzonet}; only zone 0 will be plotted')
        # SRF_RADI SRF_POLO SRF_TORO BSF_TYPE BSF_TYPE
        toks = fh.readline().split()
        NRAD, NPOL, NTOR = int(toks[0]), int(toks[1]), int(toks[2])

        phi  = np.zeros(NTOR)
        # Fortran column-major: SRF_POLO is "slow", SRF_RADI is "fast"
        # Total nodes per plane = NRAD * NPOL
        N_per_plane = NRAD * NPOL
        R = np.zeros((NTOR, NRAD, NPOL))
        Z = np.zeros((NTOR, NRAD, NPOL))

        for K in range(NTOR):
            phi[K] = float(fh.readline().strip())
            # Read NRAD*NPOL R values (free-format, may span many lines)
            vals = []
            while len(vals) < N_per_plane:
                vals.extend(float(x) for x in fh.readline().split())
            arr_R = np.array(vals[:N_per_plane])
            R[K]  = arr_R.reshape(NPOL, NRAD).T   # Fortran column-major → (NRAD, NPOL)

            vals = []
            while len(vals) < N_per_plane:
                vals.extend(float(x) for x in fh.readline().split())
            arr_Z = np.array(vals[:N_per_plane])
            Z[K]  = arr_Z.reshape(NPOL, NRAD).T

    # EMC3-Lite marks "non-existing" field lines (those that left the domain or
    # back-folded radially) by zeroing the node and all radial nodes beyond it
    # to (0,0) — see mesh_3d.f.  Mask those sentinels to NaN so they are neither
    # drawn nor connected (otherwise every dead node sprouts a line to R=0).
    dead = (R == 0.0) & (Z == 0.0)
    R[dead] = np.nan
    Z[dead] = np.nan

    return R * 0.01, Z * 0.01, phi   # cm → m


# ── read mesh ──────────────────────────────────────────────────────────────────
print(f'Reading {GRID_FILE} ...')
R_mesh, Z_mesh, phi_mesh = read_grid_3d(GRID_FILE)
NTOR, NRAD, NPOL = R_mesh.shape
print(f'  GRID_3D: NTOR={NTOR}, NRAD={NRAD}, NPOL={NPOL}')
print(f'  phi range: [{phi_mesh[0]:.2f}, {phi_mesh[-1]:.2f}]°')

# Select 9 evenly spaced phi indices (exclude last to avoid empty half-open)
N_SHOW = args.n_show
NCOLS  = int(round(np.sqrt(N_SHOW)))
NROWS  = (N_SHOW + NCOLS - 1) // NCOLS
iphi_list = [int(round(k)) for k in np.linspace(0, NTOR - 2, N_SHOW)]

# ── load vessel + LCFS ────────────────────────────────────────────────────────
def load_lcfs(json_path, phi_targets_deg):
    """Return dict {phi_deg → (R[m], Z[m])} from simsopt surface."""
    out = {}
    try:
        from simsopt._core import load as simsopt_load
        from simsopt.geo   import SurfaceXYZTensorFourier
        data   = simsopt_load(json_path)
        bssurf = data[0][0] if isinstance(data[0], (list, tuple)) else data[0]
        surf   = bssurf.surface
        surf_hi = SurfaceXYZTensorFourier(
            mpol=surf.mpol, ntor=surf.ntor, nfp=surf.nfp, stellsym=surf.stellsym,
            quadpoints_phi=np.linspace(0, 1, 256, endpoint=False),
            quadpoints_theta=np.linspace(0, 1, 256, endpoint=False))
        surf_hi.x = surf.x.copy()
        gamma    = surf_hi.gamma()
        phis_deg = np.linspace(0, 360, 256, endpoint=False)
        for phi in phi_targets_deg:
            idx = int(np.argmin(np.abs(phis_deg - phi)))
            g   = gamma[idx]
            R   = np.sqrt(g[:, 0]**2 + g[:, 1]**2)
            Z   = g[:, 2]
            out[phi] = (R, Z)
    except Exception as e:
        print(f'  WARNING: LCFS load failed ({e})')
    return out

lcfs_data = {}
if args.json and os.path.exists(args.json):
    lcfs_data = load_lcfs(args.json, [phi_mesh[i] for i in iphi_list])
    if lcfs_data:
        print(f'LCFS loaded from {os.path.basename(args.json)}')

# Vessel: load contour at each shown phi and also compute global bounding box
all_vR, all_vZ = [], []
vessel_contours = {}   # iphi → (R, Z) or None
for iphi in iphi_list:
    pd = phi_mesh[iphi]
    try:
        vR, vZ, _ = vessel_contour_at_phi(VESSEL_FILE, pd)
        if vR is not None:
            vessel_contours[iphi] = (vR, vZ)
            all_vR.append(vR); all_vZ.append(vZ)
    except Exception:
        pass

if all_vR:
    vR_g = np.concatenate(all_vR);  vZ_g = np.concatenate(all_vZ)
    pad_r = 0.03 * (vR_g.max() - vR_g.min())
    pad_z = 0.03 * (vZ_g.max() - vZ_g.min())
    xlim = (vR_g.min() - pad_r, vR_g.max() + pad_r)
    ylim = (vZ_g.min() - pad_z, vZ_g.max() + pad_z)
else:
    xlim = (np.nanmin(R_mesh), np.nanmax(R_mesh))
    ylim = (np.nanmin(Z_mesh), np.nanmax(Z_mesh))

# ── figure layout (mirrors FLARE mmesh 3×3) ───────────────────────────────────
R_span = xlim[1] - xlim[0]
Z_span = ylim[1] - ylim[0]
cell_w = 2.79
cell_h = cell_w * Z_span / R_span * 0.80
lm, rm, tm, bm = 0.55, 0.55, 0.75, 0.38
fw = NCOLS * cell_w + lm + rm
fh = NROWS * cell_h + tm + bm
l  = lm / fw;  r  = 1.0 - rm / fw
t  = 1.0 - tm / fh;  b  = bm / fh

fig, axes = plt.subplots(NROWS, NCOLS, figsize=(fw, fh),
                         sharex=True, sharey=True,
                         gridspec_kw={'hspace': 0, 'wspace': 0},
                         squeeze=False)

for i, iphi in enumerate(iphi_list):
    ax = axes[i // NCOLS][i % NCOLS]
    pd = phi_mesh[iphi]

    # Vessel — light-grey fill + black outline
    if iphi in vessel_contours:
        vR, vZ = vessel_contours[iphi]
        ax.fill(vR, vZ, color='lightgrey', alpha=0.25)
        ax.plot(np.append(vR, vR[0]), np.append(vZ, vZ[0]), 'k-', lw=0.8)

    # LCFS — white fill on top of vessel, dashed outline
    if pd in lcfs_data:
        Rl, Zl = lcfs_data[pd]
        ax.fill(np.append(Rl, Rl[0]), np.append(Zl, Zl[0]),
                color='white', zorder=2)
        ax.plot(np.append(Rl, Rl[0]), np.append(Zl, Zl[0]),
                'k--', lw=0.8, zorder=3)

    # Mesh edges — radial lines + poloidal lines (cornflower blue, thin)
    # R_mesh[iphi] shape = (NRAD, NPOL)
    Rs = R_mesh[iphi]
    Zs = Z_mesh[iphi]

    # Poloidal lines: closed loops at each radial index
    pol_lines_x = []
    pol_lines_y = []
    for ir in range(NRAD):
        pol_lines_x.extend(list(Rs[ir]) + [Rs[ir, 0], np.nan])
        pol_lines_y.extend(list(Zs[ir]) + [Zs[ir, 0], np.nan])
    ax.plot(pol_lines_x, pol_lines_y,
            color='cornflowerblue', lw=0.25, alpha=0.6,
            rasterized=True, zorder=4)

    # Radial lines: from inner to outer surface at each poloidal index
    rad_lines_x = []
    rad_lines_y = []
    for ip in range(NPOL):
        rad_lines_x.extend(list(Rs[:, ip]) + [np.nan])
        rad_lines_y.extend(list(Zs[:, ip]) + [np.nan])
    ax.plot(rad_lines_x, rad_lines_y,
            color='cornflowerblue', lw=0.25, alpha=0.6,
            rasterized=True, zorder=4)

    ax.text(0.03, 0.97, f'φ = {pd:.1f}°',
            transform=ax.transAxes, fontsize=7, va='top', ha='left',
            bbox=dict(facecolor='white', alpha=0.65, edgecolor='none', pad=2),
            zorder=5)
    ax.set_xlabel('R [m]', fontsize=7)
    ax.set_ylabel('Z [m]', fontsize=7)
    ax.tick_params(labelsize=6)
    ax.label_outer()

# hide unused panels
for i in range(N_SHOW, NROWS * NCOLS):
    axes[i // NCOLS][i % NCOLS].set_visible(False)

axes[0, 0].set_xlim(xlim)
axes[0, 0].set_ylim(ylim)
fig.subplots_adjust(left=l, right=r, top=t, bottom=b, hspace=0, wspace=0)

# Legend at bottom centre
leg_handles = [
    Line2D([0], [0], color='k',            lw=0.8, label='Vessel'),
    Line2D([0], [0], color='k', ls='--',   lw=0.8, label='LCFS'),
    Line2D([0], [0], color='cornflowerblue', lw=0.8, label='Mesh'),
]
fig.legend(handles=leg_handles, fontsize=7, ncol=3,
           bbox_to_anchor=((l + r) / 2, b - 0.01),
           bbox_transform=fig.transFigure,
           loc='upper center', framealpha=0.8)

run_name = os.path.basename(RUN_DIR)
fig.suptitle(f'EMC3-Lite mesh  —  {run_name}',
             fontsize=10, x=(l + r) / 2, y=(t + 1.0) / 2)

out_pdf = os.path.join(OUT_DIR, 'mesh_3x3.pdf')
plt.savefig(out_pdf, bbox_inches='tight')
plt.close()
print(f'\nSaved: {out_pdf}')
