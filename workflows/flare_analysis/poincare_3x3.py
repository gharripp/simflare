#!/usr/bin/env python3
"""Generate a 3×3 grid of Poincaré sections for a design.

One ``poincare_map_Rlinspace`` call with ``--n_sections`` traces a set of field
lines once and records Poincaré punctures at several toroidal angles, which are
assembled into a square grid (vessel + LCFS overlaid per section).

The magnetic field comes from a simsopt design JSON (no default — ``--json`` is
required).  The vessel defaults to the ``extended`` boundary file; ``--vessel
json`` extracts the design's own vessel SDF (errors if absent).

Example:
    python workflows/flare_analysis/poincare_3x3.py \\
        --json /data/common/raffael.wendlinger/data/star_flake/star_flake.json \\
        --outdir runs/flare_analysis/<run>/poincare
"""

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')

# ── paths ───────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
DATA_DIR = os.path.join(os.path.dirname(REPO_ROOT), 'data')

# ── args ────────────────────────────────────────────────────────────────────
p = argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--json', required=True, help='simsopt design JSON (magnetic field)')
p.add_argument('--vessel', default='extended',
               help="vessel boundary stem, or 'json' for the design SDF (default: extended)")
p.add_argument('--outdir', default=None, help='output dir (default: <repo>/runs/flare_analysis/poincare)')
p.add_argument('--mgrid_dir', default=None, help='shared mgrid cache dir (default: outdir)')
p.add_argument('--nr', type=int, default=128)
p.add_argument('--nz', type=int, default=128)
p.add_argument('--nphi', type=int, default=64)
p.add_argument('--n_sections', type=int, default=9, help='Poincaré sections / subplots (default 9)')
p.add_argument('--nR', type=int, default=40, help='field lines launched (default 40)')
p.add_argument('--npoints', type=int, default=1500, help='punctures per field line (default 1500)')
p.add_argument('--phi0', type=float, default=0.0, help='launch toroidal angle [deg]')
p.add_argument('--bounded', action='store_true', help='terminate field lines at the wall')
p.add_argument('--no_skip', action='store_true', help='recompute even if poincare_maps.dat exists')
args = p.parse_args()

outdir = os.path.abspath(args.outdir or os.path.join(REPO_ROOT, 'runs', 'flare_analysis', 'poincare'))
os.makedirs(outdir, exist_ok=True)

sys.path.insert(0, os.path.join(REPO_ROOT, 'src'))
from preprocessing.flare_model import (setup_flare_model, lcfs_geometry,
                                        lcfs_rz_closed, rzslice_symmetric)
from analysis.poincare import generate_poincare_sections
from plotting.poincare import plot_poincare_grid

# ── setup model (with magnetic axis — Poincaré needs psiN/theta) ────────────
fm = setup_flare_model(
    args.json, args.vessel, work_dir=outdir, data_dir=DATA_DIR,
    mgrid_dir=args.mgrid_dir, nr=args.nr, nz=args.nz, nphi=args.nphi,
    with_axis=True, axis_phi_deg=args.phi0)

# launch R-range: from the axis out past the LCFS edge to capture SOL/islands
geom = lcfs_geometry(fm.surf, phi_deg=args.phi0)
R_start = geom.R_axis
R_end = geom.R_max + 0.10 * (geom.R_max - geom.R_min)
print(f'  launch R∈[{R_start:.4f}, {R_end:.4f}] m  (axis≈{geom.R_axis:.4f}, '
      f'LCFS R∈[{geom.R_min:.4f}, {geom.R_max:.4f}])')

import glob
# poincare_map_Rlinspace(nsections=N) writes one file per section: <stem>_<k>.dat.
# generate_poincare_sections keeps only the 0→180/nfp° fundamental domain.
dat_stem = os.path.join(outdir, 'poincare_maps')
existing = sorted(glob.glob(dat_stem + '_*.dat'))
if args.no_skip or not existing:
    files, section_phis = generate_poincare_sections(
        R_start, R_end, args.nR, fm.nfp, args.n_sections,
        z0=geom.Z_mid, phi0_deg=args.phi0,
        npoints=args.npoints, bounded=args.bounded, output=dat_stem + '.dat')
else:
    print(f'  [skip] {len(existing)} section files exist (pass --no_skip to recompute)')
    files = existing
    half_period = 180.0 / fm.nfp
    step = half_period / max(1, len(files) - 1)
    section_phis = [args.phi0 + k * step for k in range(len(files))]

if not files:
    sys.exit(f'no poincare section files produced in {outdir}')

# ── per-section overlays (index-aligned with the section files) ─────────────
from moose.geometry.surfaces.torosurf import Torosurf
wall = Torosurf.loadtxt(str(fm.vessel_file), units=fm.vessel_units)
vessel_contours = [rzslice_symmetric(wall, phi, units='m') for phi in section_phis]
lcfs_contours = [lcfs_rz_closed(fm.surf, phi) for phi in section_phis]

plot_poincare_grid(
    files, section_phis=section_phis, vessel_contours=vessel_contours,
    lcfs_contours=lcfs_contours,
    title=f'Poincaré sections — {os.path.basename(args.json)}  (vessel: {fm.vessel_label})',
    out_path=os.path.join(outdir, 'poincare_3x3.png'))

print('Done.')
