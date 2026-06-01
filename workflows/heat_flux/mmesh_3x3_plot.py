#!/usr/bin/env python3
"""
Assemble a 3×3 magnetic mesh cross-section plot from pre-computed phi-slice data.

Run after all mmesh_phi_slice.py tasks have completed (via mmesh_3x3.sh).
Global R/Z axis limits are derived from the vessel across ALL phi slices so
that every panel shares identical, vessel-enclosing axes.

Output:
    <outdir>/mmesh_3x3.png

Usage (from repo root):
    python workflows/heat_flux/mmesh_3x3_plot.py \\
        --outdir runs/heat_flux/mmesh_3x3_orginal_designs_12345 \\
        --n_phi  9 \\
        --title  "Design A — coarse mesh (np=60, dr=5mm)"
"""

import argparse, os, sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--outdir', required=True, help='Output root (same as passed to mmesh_phi_slice.py)')
parser.add_argument('--n_phi',  default=9, type=int, help='Number of phi slices (default: 9)')
parser.add_argument('--title',  default='Magnetic mesh cross-sections', help='Figure suptitle')
args = parser.parse_args()

# ── load all phi slices ────────────────────────────────────────────────────────
print(f'Loading {args.n_phi} phi slices from {args.outdir}/phi_data/ ...')
slices = []
missing = []
for idx in range(args.n_phi):
    npz = os.path.join(args.outdir, 'phi_data',
                       f'phi{idx:02d}_n{args.n_phi}', 'mmesh_slice.npz')
    if not os.path.exists(npz):
        missing.append(f'phi{idx:02d}')
    else:
        d = np.load(npz, allow_pickle=False)
        slices.append(dict(d))
        print(f'  phi{idx:02d}  φ={float(d["phi_deg"]):.1f}°  '
              f'nodes={len(d["nodes_x"]):,}  edges={len(d["edges"]):,}')

if missing:
    sys.exit(f'ERROR: missing slices: {", ".join(missing)} — run compute first')

# ── global axis limits from ALL vessel slices ─────────────────────────────────
all_vR = np.concatenate([s['vessel_R'] for s in slices if len(s['vessel_R']) > 0])
all_vZ = np.concatenate([s['vessel_Z'] for s in slices if len(s['vessel_Z']) > 0])
if len(all_vR) > 0:
    pad_r  = 0.03 * (all_vR.max() - all_vR.min())
    pad_z  = 0.03 * (all_vZ.max() - all_vZ.min())
    xlim_g = (float(all_vR.min()) - pad_r, float(all_vR.max()) + pad_r)
    ylim_g = (float(all_vZ.min()) - pad_z, float(all_vZ.max()) + pad_z)
else:
    # fallback from node extents
    all_x = np.concatenate([s['nodes_x'] for s in slices])
    all_y = np.concatenate([s['nodes_y'] for s in slices])
    xlim_g = (float(all_x.min()), float(all_x.max()))
    ylim_g = (float(all_y.min()), float(all_y.max()))

print(f'\nGlobal limits:  R=[{xlim_g[0]:.3f}, {xlim_g[1]:.3f}] m  '
      f'Z=[{ylim_g[0]:.3f}, {ylim_g[1]:.3f}] m')

# ── figure geometry (mirrors connection_length_grid_plot.py) ──────────────────
NCOLS  = int(np.ceil(np.sqrt(args.n_phi)))
NROWS  = int(np.ceil(args.n_phi / NCOLS))
data_r = xlim_g[1] - xlim_g[0]
data_z = ylim_g[1] - ylim_g[0]
cell_w = 2.79
cell_h = cell_w * data_z / data_r * 0.80
left_m, right_m, top_m, bot_m = 0.55, 0.55, 0.75, 0.38
figw = NCOLS * cell_w + left_m + right_m
figh = NROWS * cell_h + top_m  + bot_m

fig, axes = plt.subplots(NROWS, NCOLS, figsize=(figw, figh),
                         sharex=True, sharey=True,
                         gridspec_kw={'hspace': 0, 'wspace': 0},
                         squeeze=False)

# ── plot each phi slice ────────────────────────────────────────────────────────
for i, s in enumerate(slices):
    ax    = axes[i // NCOLS][i % NCOLS]
    phi_d = float(s['phi_deg'])
    vR, vZ = s['vessel_R'], s['vessel_Z']
    lR, lZ = s['lcfs_R'],   s['lcfs_Z']
    x,  y  = s['nodes_x'],  s['nodes_y']
    edges  = s['edges']     # (n_edges, 2) int32

    # vessel fill + outline
    if len(vR) > 0:
        ax.fill(vR, vZ, color='lightgrey', alpha=0.25)
        ax.plot(np.append(vR, vR[0]), np.append(vZ, vZ[0]), 'k-', lw=0.8)

    # LCFS (white fill, red outline)
    if len(lR) > 0:
        ax.fill(np.append(lR, lR[0]), np.append(lZ, lZ[0]), color='white', zorder=2)
        ax.plot(np.append(lR, lR[0]), np.append(lZ, lZ[0]), 'r-', lw=0.9, zorder=3)

    # flux-tube wireframe — build nan-separated line segments from edge indices
    if len(edges) > 0:
        lines_x = np.insert(x[edges], 2, np.nan, axis=1)   # (n_edges, 3)
        lines_y = np.insert(y[edges], 2, np.nan, axis=1)
        ax.plot(lines_x.ravel(), lines_y.ravel(),
                color='cornflowerblue', lw=0.25, alpha=0.6, rasterized=True)

    ax.text(0.03, 0.97, f'φ = {phi_d:.1f}°',
            transform=ax.transAxes, fontsize=7, va='top', ha='left',
            bbox=dict(facecolor='white', alpha=0.65, edgecolor='none', pad=2))
    ax.set_xlabel('R [m]', fontsize=7)
    ax.set_ylabel('Z [m]', fontsize=7)
    ax.tick_params(labelsize=6)
    ax.label_outer()

# hide unused panels
for j in range(args.n_phi, NROWS * NCOLS):
    axes[j // NCOLS][j % NCOLS].set_visible(False)

axes[0, 0].set_xlim(xlim_g)
axes[0, 0].set_ylim(ylim_g)

# ── layout & legend ───────────────────────────────────────────────────────────
l = left_m  / figw;  r = 1.0 - right_m / figw
t = 1.0 - top_m / figh;  b = bot_m / figh
fig.subplots_adjust(left=l, right=r, top=t, bottom=b, hspace=0, wspace=0)

fig.legend(
    handles=[
        Line2D([0], [0], color='k',            lw=0.8,  label='Vessel'),
        Line2D([0], [0], color='r',            lw=0.8,  label='LCFS'),
        Line2D([0], [0], color='cornflowerblue', lw=0.8, label='Flux tubes'),
    ],
    fontsize=7, ncol=3,
    bbox_to_anchor=((l + r) / 2, b - 0.01), bbox_transform=fig.transFigure,
    loc='upper center', framealpha=0.8)

fig.suptitle(args.title, fontsize=10, x=(l + r) / 2, y=(t + 1.0) / 2)

# ── save ──────────────────────────────────────────────────────────────────────
out_png = os.path.join(args.outdir, 'mmesh_3x3.png')
plt.savefig(out_png, dpi=150, bbox_inches='tight')
plt.close()
print(f'\nSaved: {out_png}')
