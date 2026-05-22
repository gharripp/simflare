"""
plot_heat_flux.py — post-processing plotter for the origami vessel heat flux
==============================================================================
Reads the heat_load_proxy_*.nc file saved by heat_flux.py and produces
publication-quality figures without re-running the expensive Monte Carlo.

Usage (standalone):
    python plot_heat_flux.py \\
        --hflux-dir /path/to/output/heat_flux/<config_tag> \\
        --json      /path/to/design_opt_final.json

Or called automatically from origami_opt.sbatch after Stage 4.

Outputs (all written to --hflux-dir):
    heat_flux_poloidal.png    — toroidal-average heat flux vs. poloidal arc
    heat_flux_2d.png          — 2-D heat flux map (phi × poloidal arc)
    heat_flux_summary.png     — peak and total heat load bar chart
"""

import argparse
import glob
import os
import sys

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np

# ── argument parsing ──────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--hflux-dir', required=True, metavar='DIR',
                    help='Directory produced by heat_flux.py (contains heat_load_proxy_*.nc)')
parser.add_argument('--json',      default=None,  metavar='FILE',
                    help='Simsopt design JSON (used only for plot titles)')
args = parser.parse_args()

HFLUX_DIR = os.path.abspath(args.hflux_dir)
if not os.path.isdir(HFLUX_DIR):
    sys.exit(f'ERROR: directory not found: {HFLUX_DIR}')

# ── find the heat_load_proxy file ─────────────────────────────────────────────
nc_files = glob.glob(os.path.join(HFLUX_DIR, 'heat_load_proxy_*.nc'))
if not nc_files:
    sys.exit(
        f'No heat_load_proxy_*.nc found in {HFLUX_DIR}\n'
        'Run heat_flux.py (Stage 4) first.'
    )
nc_path = sorted(nc_files)[-1]   # take the most recent if multiple exist
print(f'Loading: {os.path.basename(nc_path)}')

# ── load data ─────────────────────────────────────────────────────────────────
from moose.data import Dataset
hload_data = Dataset.loadnc(nc_path)

varnames = list(hload_data.keys())
print(f'Variables in file: {varnames}')

# identify the primary heat-flux variable
_Q_NAMES = ('q', 'q_hload', 'q_heat', 'heat_flux', 'hload', 'q_wall', 'wall')
q_var = next((v for v in varnames if v.lower() in _Q_NAMES), None)
if q_var is None and varnames:
    q_var = varnames[0]
    print(f'WARNING: no recognised q variable; falling back to "{q_var}"')
if q_var is None:
    sys.exit('ERROR: no variables found in heat_load_proxy file.')

q_obj  = hload_data[q_var]
q_vals = np.array(q_obj.values, dtype=float)   # may be 1-D, 2-D or 3-D

# ── title tag ─────────────────────────────────────────────────────────────────
file_tag = os.path.basename(nc_path).replace('heat_load_proxy_', '').replace('.nc', '')
json_label = os.path.basename(args.json) if args.json else ''
main_title = f'Origami vessel — heat flux proxy\n{file_tag}'

# ── helper: save figure ───────────────────────────────────────────────────────
def _save(fig, stem):
    path = os.path.join(HFLUX_DIR, stem)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    print(f'Saved: {path}')
    plt.close(fig)

# ── plot 1: toroidal-average poloidal profile ─────────────────────────────────
print('\nGenerating poloidal profile plot ...')
fig, ax = plt.subplots(figsize=(7, 4))

if q_vals.ndim >= 2:
    q_mean = q_vals.mean(axis=-1) if q_vals.ndim == 2 else q_vals.mean(axis=(0, -1))
elif q_vals.ndim == 1:
    q_mean = q_vals
else:
    q_mean = q_vals.flatten()

# x-axis: poloidal arc index or real arc length if available
try:
    grid  = q_obj.grid
    block = grid.domain.blocks[0]
    xcoord = block.vcc[:, 0] if hasattr(block, 'vcc') else np.arange(q_mean.size)
    xlabel = 'Poloidal arc coordinate [m]'
except Exception:
    xcoord = np.arange(q_mean.size)
    xlabel = 'Poloidal index'

ax.plot(xcoord, q_mean, color='steelblue', lw=1.5)
ax.fill_between(xcoord, 0, q_mean, alpha=0.15, color='steelblue')
ax.set_xlabel(xlabel)
ax.set_ylabel(f'{q_var}  (toroidal average)')
ax.set_title(main_title, fontsize=9)
if json_label:
    ax.text(0.01, 0.98, json_label, transform=ax.transAxes,
            fontsize=6, va='top', ha='left',
            bbox=dict(facecolor='white', alpha=0.6, edgecolor='none', pad=1))
fig.tight_layout()
_save(fig, 'heat_flux_poloidal.png')

# ── plot 2: 2-D heat flux map (phi × poloidal arc) ───────────────────────────
if q_vals.ndim >= 2:
    print('Generating 2-D heat flux map ...')
    data2d = q_vals if q_vals.ndim == 2 else q_vals[0]   # (n_pol, n_phi) or similar
    fig, ax = plt.subplots(figsize=(8, 4))
    vmax = np.percentile(data2d[data2d > 0], 99) if (data2d > 0).any() else data2d.max()
    vmax = max(vmax, 1e-30)
    im = ax.imshow(
        data2d,
        origin='lower',
        aspect='auto',
        norm=mcolors.LogNorm(vmin=vmax * 1e-4, vmax=vmax),
        cmap='inferno',
    )
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label(q_var)
    ax.set_xlabel('Toroidal index (phi)')
    ax.set_ylabel('Poloidal index')
    ax.set_title(main_title, fontsize=9)
    fig.tight_layout()
    _save(fig, 'heat_flux_2d.png')
else:
    print('Skipping 2-D map (data is 1-D).')

# ── plot 3: summary bar chart (f_hload and q_peak) ───────────────────────────
print('Generating summary bar chart ...')
q_pos = q_vals[q_vals > 0]
q_peak = float(q_pos.max()) if q_pos.size else float('nan')
q_mean_val = float(q_pos.mean()) if q_pos.size else float('nan')
# Rough heat load fraction: fraction of vessel area with non-negligible q
f_hload = float((q_pos > q_peak * 0.01).sum() / q_vals.size * 100) if q_pos.size else float('nan')

fig, axes = plt.subplots(1, 2, figsize=(7, 3.5))
axes[0].bar(['wall'], [f_hload], color='steelblue')
axes[0].set_ylabel('Heat load area fraction [%]')
axes[0].set_title('Wetted fraction (q > 1 % peak)')

axes[1].bar(['wall'], [q_peak], color='tomato')
axes[1].set_ylabel(f'Peak {q_var}')
axes[1].set_title('Peak heat flux')

for ax in axes:
    ax.set_xlabel('Surface')
fig.suptitle(main_title, fontsize=9)
fig.tight_layout()
_save(fig, 'heat_flux_summary.png')

# ── print summary ─────────────────────────────────────────────────────────────
print(f'\n── Heat Flux Summary ─────────────────────────────────────────')
print(f'   Variable      : {q_var}')
print(f'   Peak value    : {q_peak:.3e}')
print(f'   Mean (wetted) : {q_mean_val:.3e}')
print(f'   Wetted frac.  : {f_hload:.1f} %')
print(f'─────────────────────────────────────────────────────────────')
print(f'\nAll plots saved to: {HFLUX_DIR}')
