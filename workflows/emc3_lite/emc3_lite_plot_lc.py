#!/usr/bin/env python3
"""
Plot the EMC3-Lite connection-length output (LC.txt) as a 2-D cross-section map.

Reads LC.txt written by EMC3-Lite's CONNECTION keyword and the vessel Kisslinger
file from the same run directory.  Produces one PDF:

    OUTPUT/lc_map.pdf   — scatter plot of L_c [m] in the (R, Z) plane at the
                          toroidal angle stored in LC.txt, with the vessel
                          cross-section overlaid.

Units: LC.txt stores R, Z in cm and Lc in cm.  All are converted to metres here.

Usage (from repo root):
    python workflows/emc3_lite/emc3_lite_plot_lc.py
    python workflows/emc3_lite/emc3_lite_plot_lc.py --run-dir runs/emc3_lite_designA
    python workflows/emc3_lite/emc3_lite_plot_lc.py --lc-max 20   # cap colorbar at 20 m
"""

import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.dirname(os.path.dirname(SCRIPT_DIR))
parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--run-dir', default=os.path.join(REPO_ROOT, 'runs', 'emc3_lite', 'designA_after_scaled'),
                    metavar='DIR', help='EMC3-Lite run directory')
parser.add_argument('--lc-max', type=float, default=None,
                    help='Colour-scale upper limit for Lc [m] (default: 99th percentile)')
parser.add_argument('--lc-file', default=None,
                    help='Override path to LC.txt (default: OUTPUT/LC.txt inside --run-dir)')
if __name__ == '__main__':
    args = parser.parse_args()
else:
    args = None   # imported as module — caller handles its own args


def read_lc_txt(path):
    """Parse an EMC3-Lite LC.txt file.

    Returns
    -------
    RR, ZZ : ndarray, shape (NPOL+1, NRAD)
        Node coordinates in metres (converted from cm).
    LC : ndarray, shape (NPOL, NRAD-1)
        Cell-averaged connection length in metres (converted from cm).
        Zero entries are invalid / inside-plasma cells.
    phi_deg : float
        Toroidal angle of the cross-section in degrees.
    """
    with open(path) as fh:
        lines = fh.readlines()

    header       = lines[0].split()
    NRAD         = int(header[0])
    NPOL_PLUS1   = int(header[1])
    phi_deg      = float(header[2])
    NPOL         = NPOL_PLUS1 - 1

    tokens   = ' '.join(lines[1:]).split()
    n_nodes  = NRAD * NPOL_PLUS1
    n_cells  = (NRAD - 1) * NPOL

    CM2M = 0.01   # EMC3-Lite internal unit is cm; convert all to metres
    RR = np.array([float(t) for t in tokens[:n_nodes]]).reshape(NPOL_PLUS1, NRAD) * CM2M
    ZZ = np.array([float(t) for t in tokens[n_nodes:2*n_nodes]]).reshape(NPOL_PLUS1, NRAD) * CM2M
    LC = np.array([float(t) for t in tokens[2*n_nodes:2*n_nodes+n_cells]]).reshape(NPOL, NRAD-1) * CM2M

    return RR, ZZ, LC, phi_deg


def read_vessel_phi(path, target_phi_deg):
    """Return (R, Z) vessel contour in metres for the nearest phi plane."""
    try:
        with open(path) as fh:
            lines_v = fh.readlines()
        hdr  = lines_v[1].split()
        ntol = int(hdr[0]); npol = int(hdr[1])
        idx  = 2
        best_phi, best_R, best_Z = None, None, None
        for _ in range(ntol):
            phi = float(lines_v[idx]); idx += 1
            Rs, Zs = [], []
            for _ in range(npol):
                v = lines_v[idx].split(); idx += 1
                Rs.append(float(v[0])); Zs.append(float(v[1]))
            if best_phi is None or abs(phi - target_phi_deg) < abs(best_phi - target_phi_deg):
                best_phi = phi
                best_R   = np.array(Rs) * 0.01   # cm → m
                best_Z   = np.array(Zs) * 0.01
        return best_R, best_Z, best_phi
    except Exception as exc:
        print(f'  WARNING: vessel read failed ({exc})')
        return None, None, None


def plot_lc_slice(ax, RR, ZZ, LC, phi_deg, lc_max=None,
                  vessel_R=None, vessel_Z=None, vessel_phi=None,
                  cmap=None, norm=None, show_cbar=True, title=True):
    """Plot one LC cross-section on *ax*.  Returns the scatter PathCollection."""
    # Cell-centre coordinates (cm → m already done in read_lc_txt)
    R_cell = 0.5 * (RR[:-1, :-1] + RR[1:, 1:])
    Z_cell = 0.5 * (ZZ[:-1, :-1] + ZZ[1:, 1:])

    # Only show cells with valid (> 0) connection lengths; skip inner-plasma zeros
    valid  = LC > 0
    R_v, Z_v, C_v = R_cell[valid], Z_cell[valid], LC[valid]

    if norm is None:
        lc_max_ = lc_max if lc_max else np.percentile(C_v, 99) if C_v.size else 1.0
        lc_min_ = C_v.min() if C_v.size else 0.0
        norm = plt.Normalize(vmin=lc_min_, vmax=lc_max_)

    cmap = cmap or plt.cm.viridis
    pt_size = max(0.3, 2500 / max(R_v.size, 1))

    sc = ax.scatter(R_v, Z_v, c=C_v, cmap=cmap, norm=norm,
                    s=pt_size, marker='s', linewidths=0, rasterized=True)

    if vessel_R is not None:
        Rv = np.append(vessel_R, vessel_R[0])
        Zv = np.append(vessel_Z, vessel_Z[0])
        ax.plot(Rv, Zv, 'k-', lw=0.8, zorder=5)

    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('R [m]', fontsize=8)
    ax.set_ylabel('Z [m]', fontsize=8)
    ax.tick_params(labelsize=7)

    if title:
        ax.set_title(f'φ = {phi_deg:.1f}°', fontsize=9)

    return sc, norm


if __name__ == '__main__':
    # ── single-panel plot ──────────────────────────────────────────────────────
    RUN_DIR     = os.path.abspath(args.run_dir)
    LC_FILE     = args.lc_file or os.path.join(RUN_DIR, 'OUTPUT', 'LC.txt')
    VESSEL_FILE = os.path.join(RUN_DIR, 'WALL_DIV', 'vessel.kisslinger')
    OUT_DIR     = os.path.join(RUN_DIR, 'OUTPUT')

    if not os.path.exists(LC_FILE):
        sys.exit(f'ERROR: LC.txt not found at {LC_FILE}')

    print(f'Reading {LC_FILE} ...')
    RR, ZZ, LC, phi_deg = read_lc_txt(LC_FILE)
    valid_lc = LC[LC > 0]
    print(f'  Grid: {LC.shape[1]} radial × {LC.shape[0]} poloidal cells,  φ={phi_deg:.2f}°')
    if valid_lc.size:
        print(f'  Lc range: [{valid_lc.min():.3f}, {valid_lc.max():.1f}] m  '
              f'({(LC == 0).sum()} zero/inside-plasma cells hidden)')

    vessel_R, vessel_Z, vessel_phi = None, None, None
    if os.path.exists(VESSEL_FILE):
        vessel_R, vessel_Z, vessel_phi = read_vessel_phi(VESSEL_FILE, phi_deg)
        if vessel_R is not None:
            print(f'  Vessel at phi={vessel_phi:.1f}° ({len(vessel_R)} points) — coordinates in m')

    fig, ax = plt.subplots(figsize=(5, 6))
    sc, norm = plot_lc_slice(ax, RR, ZZ, LC, phi_deg,
                             lc_max=args.lc_max,
                             vessel_R=vessel_R, vessel_Z=vessel_Z,
                             vessel_phi=vessel_phi,
                             title=False)

    cbar = fig.colorbar(sc, ax=ax, pad=0.03, shrink=0.8)
    cbar.set_label(r'$L_c$ [m]', fontsize=11)
    cbar.ax.tick_params(labelsize=8)

    run_name = os.path.basename(RUN_DIR)
    ax.set_title(f'EMC3-Lite  $L_c$  —  {run_name}\nφ = {phi_deg:.1f}°', fontsize=9)
    ax.text(0.02, 0.02, run_name, transform=ax.transAxes,
            fontsize=6, va='bottom', ha='left',
            bbox=dict(facecolor='white', alpha=0.6, edgecolor='none', pad=1))

    plt.tight_layout()
    out_pdf = os.path.join(OUT_DIR, 'lc_map.pdf')
    plt.savefig(out_pdf, bbox_inches='tight')
    plt.close()
    print(f'\nSaved: {out_pdf}')
