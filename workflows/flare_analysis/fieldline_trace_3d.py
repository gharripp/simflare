#!/usr/bin/env python3
"""Trace a few magnetic field lines and render them in 3D.

Launches field lines from several major radii (axis → LCFS → SOL) at the
outboard midplane, traces each for a few toroidal turns in both directions, and
saves a 3D view (field lines over a translucent wall) plus an R-Z projection.

``--json`` is required; vessel defaults to ``extended`` (``--vessel json`` for
the design SDF).
"""

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
DATA_DIR = os.path.join(os.path.dirname(REPO_ROOT), 'data')

p = argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--json', required=True)
p.add_argument('--vessel', default='extended')
p.add_argument('--outdir', default=None)
p.add_argument('--mgrid_dir', default=None)
p.add_argument('--nr', type=int, default=128)
p.add_argument('--nz', type=int, default=128)
p.add_argument('--nphi', type=int, default=64)
p.add_argument('--n_turns', type=float, default=10.0, help='toroidal turns per direction (default 10)')
p.add_argument('--n_lines', type=int, default=4, help='launch points axis→edge (default 4)')
p.add_argument('--steps_per_deg', type=float, default=1.0)
p.add_argument('--phi0', type=float, default=0.0, help='launch toroidal angle [deg]')
p.add_argument('--n_lcfs', type=int, default=4,
               help='number of LCFS RZ reference slices over the rendered wedge (default 4; 0 to disable)')
p.add_argument('--wall_phi_span', type=float, default=90.0,
               help='toroidal extent [deg] of the vessel wedge to render (default 90; 360 for full torus)')
args = p.parse_args()

outdir = os.path.abspath(args.outdir or os.path.join(REPO_ROOT, 'runs', 'flare_analysis', 'fieldline_trace'))
os.makedirs(outdir, exist_ok=True)

sys.path.insert(0, os.path.join(REPO_ROOT, 'src'))
from preprocessing.flare_model import (setup_flare_model, lcfs_geometry,
                                        lcfs_rz_closed, wall_surface_xyz)
from analysis.fieldline_3d import trace_fieldlines
from plotting.fieldline_3d import plot_fieldlines_3d, plot_fieldline_poloidal

# field-line tracing needs the boundary (to stop at the wall) but not the axis
fm = setup_flare_model(
    args.json, args.vessel, work_dir=outdir, data_dir=DATA_DIR,
    mgrid_dir=args.mgrid_dir, nr=args.nr, nz=args.nz, nphi=args.nphi,
    with_axis=False)

geom = lcfs_geometry(fm.surf, phi_deg=args.phi0)
# launch points from just inside the axis radius out to just past the LCFS edge
R_lo = geom.R_axis + 0.25 * (geom.R_out - geom.R_axis)
R_hi = geom.R_out + 0.04 * (geom.R_max - geom.R_min)
launch = [(float(R), geom.Z_mid, args.phi0)
          for R in np.linspace(R_lo, R_hi, args.n_lines)]
print(f'  launch points (R, Z={geom.Z_mid:.3f}, phi={args.phi0:.1f}): '
      f'{[round(R, 4) for R, _, _ in launch]}')

traces = trace_fieldlines(
    launch, n_turns=args.n_turns, nfp=fm.nfp,
    steps_per_deg=args.steps_per_deg, both_directions=True,
    stop_at_boundary=True)

# render only a toroidal wedge of the vessel (default 90°) as translucent context
phi_lo = args.phi0
phi_hi = args.phi0 + args.wall_phi_span
# scale toroidal sampling to the wedge so resolution stays ~constant per degree
n_phi_wall = max(2, int(round(181 * args.wall_phi_span / 360.0)))
wall = wall_surface_xyz(fm.vessel_file, units=fm.vessel_units,
                        n_phi=n_phi_wall, n_theta=160,
                        phi_start_deg=phi_lo, phi_end_deg=phi_hi)
print(f'  vessel wedge: phi∈[{phi_lo:.1f}, {phi_hi:.1f}] deg')

# a few LCFS R-Z slices spread across the rendered wedge, as a 3D shape reference
lcfs_slices = []
if args.n_lcfs > 0:
    for phi_deg in np.linspace(phi_lo, phi_hi, args.n_lcfs):
        rz = lcfs_rz_closed(fm.surf, float(phi_deg))
        if rz is not None:
            lcfs_slices.append((float(phi_deg), rz[0], rz[1]))
    print(f'  LCFS reference slices at phi [deg]: '
          f'{[round(s[0], 1) for s in lcfs_slices]}')

title = f'Field-line traces — {os.path.basename(args.json)}  (vessel: {fm.vessel_label})'
plot_fieldlines_3d(traces, title=title, wall=wall, lcfs_slices=lcfs_slices,
                   out_path=os.path.join(outdir, 'fieldline_trace_3d.png'),
                   views=[(25, -60), (25, 30), (25, 120), (25, 210), (75, -60), (-25, -60)])
plot_fieldline_poloidal(traces, title=title,
                        out_path=os.path.join(outdir, 'fieldline_trace_rz.png'))
print('Done.')
