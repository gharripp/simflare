#!/usr/bin/env python3
"""Field-line strike points and strike-point density (2D + 3D).

Follows the FLARE recipe: generate launch points on the LCFS with
``fluxsurf3d_grid``, add artificial cross-field diffusion, trace to the wall
with strike-point output, and post-process into a density field.  Produces a 2D
(toroidal/poloidal angle) scatter + density heatmap and a 3D wall rendering
coloured by strike-point density.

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
p.add_argument('--sp_nphi', type=int, default=45, help='launch-grid toroidal pts (default 45)')
p.add_argument('--sp_ntheta', type=int, default=180, help='launch-grid poloidal pts (default 180)')
p.add_argument('--diffusion', type=float, default=1.0e-5, help='cross-field diffusion (default 1e-5)')
p.add_argument('--hmax', type=float, default=0.0175, help='max integration step [rad] (~1deg)')
p.add_argument('--dphi', type=float, default=0.4, help='density toroidal resolution [deg]')
p.add_argument('--maxlen', type=float, default=100.0, help='max field-line length [m] (lcmax, default 100)')
p.add_argument('--patch', type=int, default=1, help='boundary patch index for strike points')
p.add_argument('--phi0', type=float, default=0.0)
p.add_argument('--wall_nphi', type=int, default=181, help='wall-render toroidal slices')
p.add_argument('--wall_ntheta', type=int, default=200, help='wall-render poloidal pts')
p.add_argument('--no_skip', action='store_true')
args = p.parse_args()

outdir = os.path.abspath(args.outdir or os.path.join(REPO_ROOT, 'runs', 'flare_analysis', 'strike_points'))
os.makedirs(outdir, exist_ok=True)

sys.path.insert(0, os.path.join(REPO_ROOT, 'src'))
from preprocessing.flare_model import setup_flare_model, lcfs_geometry, wall_surface_xyz
from analysis.strike_points import (compute_strike_points, gather_strike_points,
                                     density_on_grid)
from plotting.strike_points import plot_strike_points_2d, plot_strike_density_3d

# launch points on a flux surface → needs the magnetic axis for the theta grid
fm = setup_flare_model(
    args.json, args.vessel, work_dir=outdir, data_dir=DATA_DIR,
    mgrid_dir=args.mgrid_dir, nr=args.nr, nz=args.nz, nphi=args.nphi,
    with_axis=True, axis_phi_deg=args.phi0)

geom = lcfs_geometry(fm.surf, phi_deg=args.phi0)
reference = (geom.R_out, geom.Z_mid, args.phi0)
print(f'  flux-surface reference point: {reference}')

lc_file = os.path.join(outdir, 'lc.dat')
if args.no_skip or not os.path.isfile(lc_file):
    compute_strike_points(
        reference, fm.nfp, nphi=args.sp_nphi, ntheta=args.sp_ntheta,
        diffusion=args.diffusion, hmax=args.hmax, dphi=args.dphi,
        maxlen=args.maxlen,
        grid_file=os.path.join(outdir, 'fluxsurf3d.grid'),
        lc_file=lc_file,
        density_file=os.path.join(outdir, 'strike_point_density.nc'))
else:
    print(f'  [skip] {lc_file} exists (pass --no_skip to recompute)')

# ── gather strike points and build a (phi, theta) density aligned to the wall ─
strike = gather_strike_points(lc_file, patch=args.patch)
wall = wall_surface_xyz(fm.vessel_file, units=fm.vessel_units,
                        n_phi=args.wall_nphi, n_theta=args.wall_ntheta)
phi_edges = wall['phi_deg']            # n_phi node positions → n_phi-1 cells
theta_edges = np.append(wall['theta_deg'], 360.0)  # close the poloidal loop

all_phi = np.concatenate([strike['fwd_phi'], strike['bwd_phi']]) if \
    (strike['fwd_phi'].size or strike['bwd_phi'].size) else np.empty(0)
all_v = np.concatenate([strike['fwd_v'], strike['bwd_v']]) if all_phi.size else np.empty(0)
density_cells = density_on_grid(all_phi, all_v, phi_edges, theta_edges)

title = f'Strike points — {os.path.basename(args.json)}  (vessel: {fm.vessel_label})'
plot_strike_points_2d(
    strike, density_cells, phi_edges, theta_edges, title=title,
    out_path=os.path.join(outdir, 'strike_points_2d.png'))

# plot_surface facecolors need one value per quad: (nθ-1, nφ-1).  Use the wall
# theta NODES directly as bin edges (no wrap-around) so the cell count matches.
density_3d = density_on_grid(all_phi, all_v, phi_edges, wall['theta_deg'])
plot_strike_density_3d(
    wall, density_3d, title=title,
    out_path=os.path.join(outdir, 'strike_point_density_3d.png'))
print('Done.')
