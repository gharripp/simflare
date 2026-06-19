#!/usr/bin/env python3
"""
Patch geometry/grid3D.dat to enforce Z-symmetry at the toroidal boundary planes
(phi=0 and phi=last).

FLARE traces outer-SOL field lines from the domain midpoint in both directions.
For complex plasma shapes (e.g. jellyfish) the traced endpoints at phi=0° and
phi=90° accumulate small Z-asymmetries (~0.1–4.4 mm in the outer SOL).
EMC3's MAPP_P requires stellarator-symmetric cell-mirror pairs within ~1 mm;
exceeding that tolerance causes the run to crash with IERR=-2.

This script:
  1. Reads grid3D.dat (FLARE ASCII format).
  2. For the first and last phi planes, finds poloidal mirror pairs (same R, |Z|)
     and enforces exact Z-symmetry by averaging.
  3. Writes the patched file (backups the original as grid3D.dat.orig).

Usage (from repo root, emsimflare env):
  python workflows/emc3_eirene/patch_grid3d_symmetry.py \\
      --geometry-dir runs/emc3_eirene/jellyfish/geometry

The setup.py workflow now also calls this automatically after FLARE mesh
generation (see the STRUCTURED block).
"""

import argparse
import os
import sys
import shutil
import numpy as np


# ── I/O helpers ──────────────────────────────────────────────────────────────

def read_grid3d(path):
    """Return (nr, npol, nt, planes) where planes[it] = (phi_deg, R, Z) and
    R, Z have shape (npol, nr)."""
    with open(path) as f:
        h = f.readline().split()
        nr, npol, nt = int(h[0]), int(h[1]), int(h[2])
        planes = []
        for _ in range(nt):
            phi_val = float(f.readline().strip())
            vals = []
            while len(vals) < nr * npol:
                vals.extend(f.readline().split())
            R = np.array([float(v) for v in vals]).reshape(npol, nr)
            vals = []
            while len(vals) < nr * npol:
                vals.extend(f.readline().split())
            Z = np.array([float(v) for v in vals]).reshape(npol, nr)
            planes.append([phi_val, R, Z])
    return nr, npol, nt, planes


def write_grid3d(path, nr, npol, nt, planes):
    """Write grid3D.dat in FLARE's ASCII format (5 values per line)."""
    with open(path, 'w') as f:
        f.write(f'{nr:10d}{npol:7d}{nt:7d}\n')
        for phi_val, R, Z in planes:
            f.write(f'  {phi_val:.8E}\n')
            for arr in (R.flatten(), Z.flatten()):
                for i in range(0, len(arr), 5):
                    f.write('  ' + '  '.join(f'{v:.11E}' for v in arr[i:i+5]) + '\n')


# ── symmetrisation ─────────────────────────────────────────────────────────────

def symmetrize_plane(R_in, Z_in, label='', verbose=True):
    """Enforce Z-symmetry on one (npol, nr) cross-section.

    For each radial layer ir, finds poloidal mirror pairs (same R, opposite-sign
    Z) and averages them so that |Z(ip)| == |Z(ip_m)| exactly.  R is also
    averaged to remove any tiny radial bias.

    Returns (R_new, Z_new, max_before_cm, max_after_cm).
    """
    npol, nr = R_in.shape
    R_new = R_in.copy()
    Z_new = Z_in.copy()

    Z_threshold = 0.05          # cm — nodes within ±threshold of Z=0 are skipped
    R_weight    = 0.01          # weight for R deviation in the mirror-search cost

    global_max_before = 0.0
    global_max_after  = 0.0
    total_pairs = 0

    for ir in range(nr):
        R_col = R_in[:, ir].copy()
        Z_col = Z_in[:, ir].copy()

        upper = np.where(Z_col >  Z_threshold)[0]
        lower = np.where(Z_col < -Z_threshold)[0]
        if len(upper) == 0 or len(lower) == 0:
            continue

        # Cost matrix: for each upper ip find best mirror in lower half
        R_up = R_col[upper][:, None]       # (n_up, 1)
        Z_up = Z_col[upper][:, None]
        R_lo = R_col[lower][None, :]       # (1, n_lo)
        Z_lo = Z_col[lower][None, :]

        cost = np.abs(Z_up + Z_lo) + R_weight * np.abs(R_up - R_lo)
        mirror_lo_idx = np.argmin(cost, axis=1)   # best lower match for each upper

        processed = set()
        for k, ip in enumerate(upper):
            ip_m = int(lower[mirror_lo_idx[k]])
            if ip in processed or ip_m in processed:
                continue

            asym = abs(Z_col[ip] + Z_col[ip_m])
            global_max_before = max(global_max_before, asym)

            Z_sym = (Z_col[ip] - Z_col[ip_m]) / 2.0
            R_sym = (R_col[ip] + R_col[ip_m]) / 2.0

            Z_new[ip,  ir] =  Z_sym
            Z_new[ip_m,ir] = -Z_sym
            R_new[ip,  ir] =  R_sym
            R_new[ip_m,ir] =  R_sym

            processed.add(ip)
            processed.add(ip_m)
            total_pairs += 1

    # Measure residual asymmetry after patching (use best-mirror cost, same as above)
    for ir in range(nr):
        R_col = R_new[:, ir]
        Z_col = Z_new[:, ir]
        upper = np.where(Z_col >  Z_threshold)[0]
        lower = np.where(Z_col < -Z_threshold)[0]
        if len(upper) == 0 or len(lower) == 0:
            continue
        R_up = R_col[upper][:, None]
        Z_up = Z_col[upper][:, None]
        R_lo = R_col[lower][None, :]
        Z_lo = Z_col[lower][None, :]
        cost = np.abs(Z_up + Z_lo) + R_weight * np.abs(R_up - R_lo)
        best_cost = np.min(cost, axis=1)   # best-match residual for each upper node
        global_max_after = max(global_max_after, best_cost.max())

    if verbose:
        print(f'  {label}: {total_pairs} pairs symmetrised; '
              f'max |Z_top + Z_bot| {global_max_before:.4f} → {global_max_after:.4f} cm')

    return R_new, Z_new, global_max_before, global_max_after


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--geometry-dir', required=True,
                   help='Path to the geometry/ directory containing grid3D.dat')
    p.add_argument('--no-backup', action='store_true',
                   help='Skip writing grid3D.dat.orig backup')
    args = p.parse_args()

    grid_path = os.path.join(args.geometry_dir, 'grid3D.dat')
    if not os.path.exists(grid_path):
        sys.exit(f'ERROR: not found: {grid_path}')

    print(f'Reading {grid_path} …')
    nr, npol, nt, planes = read_grid3d(grid_path)
    print(f'  Grid: {nr}×{npol}×{nt}  (phi {planes[0][0]:.1f}° → {planes[-1][0]:.1f}°)')

    # Backup
    if not args.no_backup:
        bak = grid_path + '.orig'
        if not os.path.exists(bak):
            shutil.copy2(grid_path, bak)
            print(f'  Backup: {bak}')
        else:
            print(f'  Backup already exists: {bak}  (not overwritten)')

    # Patch first and last phi planes
    for label, it in [('phi=first', 0), ('phi=last', nt - 1)]:
        phi_val, R, Z = planes[it]
        R_new, Z_new, mb, ma = symmetrize_plane(R, Z, label=f'{label} (φ={phi_val:.1f}°)')
        planes[it][1] = R_new
        planes[it][2] = Z_new

    print(f'Writing patched {grid_path} …')
    write_grid3d(grid_path, nr, npol, nt, planes)
    print('Done.')


if __name__ == '__main__':
    main()
