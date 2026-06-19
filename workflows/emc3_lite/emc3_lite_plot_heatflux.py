#!/usr/bin/env python3
"""
Plot heat-flux / power-deposition from EMC3-Lite's TARGET_PROFILES output.

Reads TARGET_PROFILES written by the CONNECTION keyword and produces:

    OUTPUT/heatflux_2d.pdf    — 2-D map of heat deposition on the target surface
                                (poloidal × toroidal grid, downsampled for display)
    OUTPUT/heatflux_profiles.pdf — toroidal and poloidal profiles of peak/mean
                                   heat deposition

The TARGET_PROFILES file is text (~2 GB for typical runs); reading it takes
1–3 minutes depending on cluster I/O speed.

Usage (from repo root, emsimflare env or simflare env both work):
    python workflows/emc3_lite/emc3_lite_plot_heatflux.py
    python workflows/emc3_lite/emc3_lite_plot_heatflux.py --run-dir runs/emc3_lite_designA
"""

import argparse
import itertools
import os
import sys
import time

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np

# ── paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.dirname(os.path.dirname(SCRIPT_DIR))
# ── args ──────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--run-dir',
                    default=os.path.join(REPO_ROOT, 'runs', 'emc3_lite', 'designA_after_scaled'),
                    metavar='DIR',
                    help='EMC3-Lite run directory (default: runs/emc3_lite/designA_after_scaled)')
parser.add_argument('--downsample', type=int, default=10, metavar='N',
                    help='Downsample factor for the 2-D map (default: 10)')
args = parser.parse_args()

RUN_DIR   = os.path.abspath(args.run_dir)
TP_FILE   = os.path.join(RUN_DIR, 'OUTPUT', 'TARGET_PROFILES')
OUT_DIR   = os.path.join(RUN_DIR, 'OUTPUT')
DS        = args.downsample   # downsample factor for 2-D map

if not os.path.exists(TP_FILE):
    sys.exit(f'ERROR: TARGET_PROFILES not found at {TP_FILE}\n'
             f'Run the EMC3-Lite pipeline first:  python workflows/emc3_lite/emc3_lite_designA_test.py')

# ── parse TARGET_PROFILES ─────────────────────────────────────────────────────
# Format (written by TARGETS.f TARGET_OUT):
#   TOT_ELE  NLIM
#   for each plate LI=1..NLIM:
#     LI  filename
#     POWER ! power
#     NEP  NET
#     RS  values (NEP+1)*(NET+1)  — R corners, format 1P6E13.4E3
#     ZS  values
#     PS  values (phi corners)
#     DEPO_E  NEP*NET values       — heat deposition per cell [W/m²·s or similar]
#
# RS/ZS/PS together account for most of the file; we skip them and read only DEPO_E.

print(f'Reading {TP_FILE} ...')
t0 = time.time()

plate_data = []  # list of dicts, one per plate

with open(TP_FILE) as fh:
    # header
    line = fh.readline()
    tot_ele, nlim = int(line.split()[0]), int(line.split()[1])
    print(f'  TOT_ELE={tot_ele:,}  NLIM={nlim}')

    for li in range(1, nlim + 1):
        # plate filename line
        plate_line = fh.readline()
        filename   = plate_line.strip().split()[-1]

        # power line
        power_line = fh.readline()
        power_W    = float(power_line.split()[0])

        # dimension line
        dim_line = fh.readline()
        nep, net = int(dim_line.split()[0]), int(dim_line.split()[1])
        print(f'  Plate {li}: {filename}  power={power_W:.4e} W  '
              f'NEP={nep}  NET={net}')

        # Skip RS, ZS, PS coordinate arrays (each has (NEP+1)*(NET+1) values)
        n_corner = (nep + 1) * (net + 1)
        lines_per_array = (n_corner + 5) // 6   # 6 values per line
        print(f'  Skipping RS/ZS/PS ({3 * lines_per_array:,} lines) ...')
        for _ in itertools.islice(fh, 3 * lines_per_array):
            pass

        # Read DEPO_E: NEP*NET values
        n_depo = nep * net
        lines_depo = (n_depo + 5) // 6
        print(f'  Reading DEPO_E ({lines_depo:,} lines, {n_depo:,} values) ...')
        depo_raw = []
        for _ in range(lines_depo):
            row = fh.readline()
            if not row:
                break
            depo_raw.extend(float(v) for v in row.split())

        depo = np.array(depo_raw[:n_depo])   # guard against trailing whitespace

        plate_data.append(dict(
            filename=filename, power_W=power_W,
            nep=nep, net=net, depo=depo))

print(f'  Read in {time.time() - t0:.1f} s')

# ── reshape DEPO_E: Fortran column-major (N_P fast, N_T slow) ─────────────────
# TARGET_OUT writes DEPO_E(ND) where ND reorders cells to (N_P, N_T) order with
# N_P (poloidal) as the fast index.  After reading flat, reshape as (NET, NEP).
for pd in plate_data:
    nep, net = pd['nep'], pd['net']
    pd['depo_2d'] = pd['depo'].reshape(net, nep)   # (toroidal, poloidal)

# ── summary print ──────────────────────────────────────────────────────────────
print(f'\n── Heat Deposition Summary ───────────────────────────────────')
total_power = sum(pd['power_W'] for pd in plate_data)
for pd in plate_data:
    d = pd['depo_2d']
    print(f"  Plate: {pd['filename']}")
    print(f"    Total power   : {pd['power_W']:.4e} W")
    print(f"    Peak depo     : {d.max():.4e}")
    print(f"    Mean depo (>0): {d[d>0].mean():.4e}" if (d > 0).any() else '    Mean depo: N/A')
print(f'  TOTAL power across all plates: {total_power:.4e} W')
print(f'─────────────────────────────────────────────────────────────\n')

# ── plot 1 — 2-D heat deposition map ─────────────────────────────────────────
for i_plt, pd in enumerate(plate_data):
    d    = pd['depo_2d']           # (NET, NEP)
    nep, net = pd['nep'], pd['net']
    name = os.path.basename(pd['filename'])

    # downsample for display
    d_ds = d[::DS, ::DS]
    pol_idx = np.linspace(0, 1, d_ds.shape[1])   # normalised poloidal [0,1]
    tor_idx = np.linspace(0, 1, d_ds.shape[0])   # normalised toroidal [0,1]

    d_plot = np.where(d_ds > 0, d_ds, np.nan)
    vmin = float(np.nanpercentile(d_plot, 5))  if not np.all(np.isnan(d_plot)) else 0.0
    vmax = float(np.nanpercentile(d_plot, 99)) if not np.all(np.isnan(d_plot)) else 1.0

    cmap = plt.cm.inferno.copy()
    cmap.set_bad(color='#222222')

    fig, ax = plt.subplots(figsize=(9, 5))
    pcm = ax.pcolormesh(tor_idx, pol_idx, d_plot.T,
                        cmap=cmap, vmin=max(vmin, 1e-30), vmax=vmax,
                        shading='auto', rasterized=True)
    cbar = fig.colorbar(pcm, ax=ax, pad=0.02)
    cbar.set_label('Heat deposition [arb.]', fontsize=10)
    cbar.ax.tick_params(labelsize=8)

    ax.set_xlabel('Toroidal coordinate (normalised)', fontsize=10)
    ax.set_ylabel('Poloidal coordinate (normalised)', fontsize=10)
    ax.set_title(f'EMC3-Lite heat deposition — {name}\n'
                 f'Total power = {pd["power_W"]:.3e} W   '
                 f'NEP×NET = {nep}×{net}  (displayed 1:{DS})',
                 fontsize=9)
    ax.tick_params(labelsize=8)

    plt.tight_layout()
    tag  = name.replace('/', '_').replace('.', '_')
    png2d = os.path.join(OUT_DIR, f'heatflux_2d_{tag}.pdf')
    plt.savefig(png2d, bbox_inches='tight')
    plt.close()
    print(f'Saved: {png2d}')

# ── plot 2 — poloidal and toroidal profiles ───────────────────────────────────
for pd in plate_data:
    d    = pd['depo_2d']           # (NET, NEP)
    nep, net = pd['nep'], pd['net']
    name = os.path.basename(pd['filename'])

    # Toroidal profile: peak and mean along poloidal direction
    tor_peak = d.max(axis=1)        # (NET,)
    tor_mean = np.where(d > 0, d, np.nan)
    tor_mean = np.nanmean(tor_mean, axis=1)

    # Poloidal profile: toroidal average and peak
    pol_peak = d.max(axis=0)        # (NEP,)
    pol_mean = np.where(d > 0, d, np.nan)
    pol_mean = np.nanmean(pol_mean, axis=0)

    tor_x = np.linspace(0, 1, net)
    pol_x = np.linspace(0, 1, nep)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(tor_x, tor_peak, 'C1-',  lw=1.2, label='Peak (over poloidal)')
    axes[0].plot(tor_x, tor_mean, 'C0--', lw=1.0, label='Mean (over poloidal)')
    axes[0].set_xlabel('Toroidal coordinate (normalised)', fontsize=10)
    axes[0].set_ylabel('Heat deposition [arb.]', fontsize=10)
    axes[0].set_title('Toroidal profile', fontsize=10)
    axes[0].legend(fontsize=8)
    axes[0].tick_params(labelsize=8)

    axes[1].plot(pol_x, pol_peak, 'C1-',  lw=1.2, label='Peak (over toroidal)')
    axes[1].plot(pol_x, pol_mean, 'C0--', lw=1.0, label='Mean (over toroidal)')
    axes[1].set_xlabel('Poloidal coordinate (normalised)', fontsize=10)
    axes[1].set_ylabel('Heat deposition [arb.]', fontsize=10)
    axes[1].set_title('Poloidal profile', fontsize=10)
    axes[1].legend(fontsize=8)
    axes[1].tick_params(labelsize=8)

    fig.suptitle(f'EMC3-Lite heat deposition profiles — {name}\n'
                 f'Total power = {pd["power_W"]:.3e} W',
                 fontsize=9)
    plt.tight_layout()
    tag = name.replace('/', '_').replace('.', '_')
    png_prof = os.path.join(OUT_DIR, f'heatflux_profiles_{tag}.pdf')
    plt.savefig(png_prof, bbox_inches='tight')
    plt.close()
    print(f'Saved: {png_prof}')

# ── power bar chart (if multiple plates) ─────────────────────────────────────
if len(plate_data) > 1:
    fig_b, ax_b = plt.subplots(figsize=(max(5, 2 * len(plate_data)), 4))
    names  = [os.path.basename(pd['filename']) for pd in plate_data]
    powers = [pd['power_W'] for pd in plate_data]
    ax_b.bar(names, powers, color='steelblue')
    ax_b.set_ylabel('Deposited power [W]', fontsize=10)
    ax_b.set_title(f'EMC3-Lite — power per plate\n{os.path.basename(RUN_DIR)}', fontsize=9)
    ax_b.tick_params(axis='x', labelrotation=20, labelsize=7)
    plt.tight_layout()
    bar_png = os.path.join(OUT_DIR, 'heatflux_power_bar.pdf')
    plt.savefig(bar_png, bbox_inches='tight')
    plt.close()
    print(f'Saved: {bar_png}')
