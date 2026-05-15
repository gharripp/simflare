#!/usr/bin/env python3
"""
Compute and plot connection length as a 3×3 grid of R-Z cross-sections at 9
phi slices evenly spanning 0 → π/2, for every optimised config in a dataset.

Mirrors the logic in connection_length.py exactly — one mgrid per config
generated on-the-fly from the JSON's BiotSavart field — but loops over 9
phi values and assembles the results into a single figure.

Run examples:
    # single specific JSON
    conda run -n simflare python3 scripts/connection_length_grid.py \\
        --json data/archive_may13/all_in_one_array/output/<dir>/design_opt_final.json

    # single debug config (first one found in dataset)
    conda run -n simflare python3 scripts/connection_length_grid.py --debug

    # first 10 configs
    conda run -n simflare python3 scripts/connection_length_grid.py --first10

    # all configs (slow — use lower --res and --nr/nz/nphi for speed)
    conda run -n simflare python3 scripts/connection_length_grid.py

    # custom dataset, origami vessel, lower resolution
    conda run -n simflare python3 scripts/connection_length_grid.py \\
        --dataset data/archive_may13/all_in_one_array/output \\
        --vessel origami --res 64 --nr 32 --nz 32 --nphi 32
"""

import argparse
import os
import sys
import tempfile

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# ── paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.dirname(SCRIPT_DIR)
DATA_DIR   = os.path.join(REPO_ROOT, 'data')

# ── argument parsing ──────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--json',    default=None, metavar='FILE',
                    help='Path to a single design_opt_final.json; skips dataset iteration')
parser.add_argument('--dataset', default=None, metavar='DIR',
                    help='Root directory containing per-config output folders '
                         '(default: data/archive_may13/all_in_one_array/output)')
parser.add_argument('--vessel', default='extended', choices=['extended', 'origami'],
                    help='Vessel boundary file (default: extended)')
parser.add_argument('--res',    type=int,   default=128, metavar='N',
                    help='R-Z grid resolution N×N per slice (default: 128)')
parser.add_argument('--maxlen', type=float, default=50.0, metavar='M',
                    help='Max field-line length [m] (default: 50)')
parser.add_argument('--nr',     type=int,   default=64,
                    help='Mgrid radial points (default: 64)')
parser.add_argument('--nz',     type=int,   default=64,
                    help='Mgrid z points (default: 64)')
parser.add_argument('--nphi',   type=int,   default=64,
                    help='Mgrid toroidal planes per field period (default: 64)')
parser.add_argument('--n_phi',  type=int,   default=9,
                    help='Number of phi slices spanning 0 → π/2 (default: 9)')
parser.add_argument('--debug',   action='store_true',
                    help='Process only the first config found, then exit')
parser.add_argument('--first10', action='store_true',
                    help='Process only the first 10 configs')
parser.add_argument('--no_skip', action='store_true',
                    help='Recompute even if the output PNG already exists')
args = parser.parse_args()

DATASET_DIR = args.dataset or os.path.join(REPO_ROOT,
              'data', 'archive_may13', 'all_in_one_array', 'output')
VESSEL_FILE = os.path.join(DATA_DIR, 'boundries',
                            f'{args.vessel}_vessel.kisslinger')

# phi grid: n_phi values from 0 to π/2, converted to degrees for flare
PHI_RAD = np.linspace(0, np.pi / 2, args.n_phi)
PHI_DEG = np.degrees(PHI_RAD)

# ── moose/simsopt imports (before any os.chdir) ───────────────────────────────
from simsopt._core import load as simsopt_load
from simsopt.geo   import SurfaceXYZTensorFourier
from moose.geometry          import Polygon2d
from moose.geometry.surfaces.torosurf import Torosurf

# ── preload vessel surface (shared across all configs) ────────────────────────
vessel = Torosurf.loadtxt(VESSEL_FILE, units='cm')

# use phi=0 for mgrid domain bounds — tightest box valid for all phi slices
vessel_contour0 = vessel.rzslice(0.0, units='m')
vc0 = vessel_contour0.nodes   # (nv, 2): R, Z [m]

mgrid_margin = 0.10
Rlo0, Rhi0 = vc0[:, 0].min(), vc0[:, 0].max()
Zlo0, Zhi0 = vc0[:, 1].min(), vc0[:, 1].max()
rmin = Rlo0 - mgrid_margin * (Rhi0 - Rlo0);  rmax = Rhi0 + mgrid_margin * (Rhi0 - Rlo0)
zmin = Zlo0 - mgrid_margin * (Zhi0 - Zlo0);  zmax = Zhi0 + mgrid_margin * (Zhi0 - Zlo0)
print(f'Vessel at phi=0°:  R=[{Rlo0:.3f}, {Rhi0:.3f}] m   Z=[{Zlo0:.3f}, {Zhi0:.3f}] m')
print(f'Mgrid domain:      R=[{rmin:.3f}, {rmax:.3f}] m   Z=[{zmin:.3f}, {zmax:.3f}] m')

# ── viridis colormap with white at extremes (same as connection_length.py) ────
viridis = mpl.colormaps['viridis'].copy()
viridis.colors[0]  = [1, 1, 1]   # very short   → white
viridis.colors[-1] = [1, 1, 1]   # at max length → white

# ── collect config directories ────────────────────────────────────────────────
if args.json:
    json_abs = os.path.abspath(args.json)
    if not os.path.isfile(json_abs):
        sys.exit(f'JSON not found: {json_abs}')
    # treat the containing directory as the single config
    config_dirs = [os.path.dirname(json_abs)]
    print(f'[json] Processing single config: {config_dirs[0]}')
else:
    all_entries = sorted(
        os.path.join(DATASET_DIR, e)
        for e in os.listdir(DATASET_DIR)
        if os.path.isdir(os.path.join(DATASET_DIR, e))
           and os.path.isfile(os.path.join(DATASET_DIR, e, 'design_opt_final.json'))
    )
    if not all_entries:
        sys.exit(f'No config directories found in {DATASET_DIR}')
    if args.debug:
        config_dirs = all_entries[:1]
        print(f'[debug] Processing single config: {config_dirs[0]}')
    elif args.first10:
        config_dirs = all_entries[:10]
        print(f'[first10] Processing {len(config_dirs)} configs')
    else:
        config_dirs = all_entries
        print(f'Processing {len(config_dirs)} configs')

# ── main loop over configs ────────────────────────────────────────────────────
ncols = int(np.ceil(np.sqrt(args.n_phi)))
nrows = int(np.ceil(args.n_phi / ncols))

for i_cfg, config_path in enumerate(config_dirs):
    entry     = os.path.basename(config_path)
    json_path = os.path.join(config_path, 'design_opt_final.json')
    out_png   = os.path.join(config_path, f'connection_length_{entry}.png')

    if not args.no_skip and os.path.isfile(out_png):
        print(f'[{i_cfg+1}/{len(config_dirs)}] skipping (exists): {entry}')
        continue

    print(f'\n[{i_cfg+1}/{len(config_dirs)}] {entry}')

    # ── load simsopt JSON ─────────────────────────────────────────────────────
    print('  Loading simsopt JSON ...')
    data = simsopt_load(json_path)
    bs   = data[0][0].biotsavart
    surf = data[0][0].surface
    nfp  = surf.nfp
    print(f'  nfp={nfp},  {len(bs.coils)} coils,  surface mpol={surf.mpol} ntor={surf.ntor}')

    # ── precompute LCFS surface at all phi slices (one gamma() call) ──────────
    surf_hi = SurfaceXYZTensorFourier(
        mpol=surf.mpol, ntor=surf.ntor, nfp=surf.nfp, stellsym=surf.stellsym,
        quadpoints_phi=np.linspace(0, 1, 128, endpoint=False),
        quadpoints_theta=np.linspace(0, 1, 256, endpoint=False))
    surf_hi.x = surf.x.copy()
    gamma       = surf_hi.gamma()           # (128, 256, 3)
    phis_deg_hi = np.linspace(0, 360, 128, endpoint=False)

    # ── flare imports (deferred until after potential skip) ───────────────────
    from flare      import model, tasks
    from moose.data import Dataset
    from moose.grids import R3grid
    from moose.tools import remove_nodes2d

    # use a temp directory as cwd so flare grid/dat files don't pollute anywhere
    with tempfile.TemporaryDirectory(prefix='cl_grid_') as tmpdir:
        orig_cwd = os.getcwd()
        os.chdir(tmpdir)

        # ── generate mgrid from this config's BiotSavart ─────────────────────
        mgrid_file = 'mgrid_generated.nc'
        print(f'  Generating mgrid  (nr={args.nr}, nz={args.nz}, nphi={args.nphi}) ...',
              end='', flush=True)
        bs.to_mgrid(mgrid_file, nr=args.nr, nz=args.nz, nphi=args.nphi,
                    rmin=rmin, rmax=rmax, zmin=zmin, zmax=zmax, nfp=nfp)
        print('  done')

        # ── initialise flare model from mgrid (same as connection_length.py) ─
        boundary = {'wall': model.Torosurf(VESSEL_FILE,
                                           stellarator_symmetry=True, units='cm')}
        equi3d   = model.Equi3d_Mgrid(mgrid_file, amplitudes=np.ones(1))
        model.init(boundary, equi3d)

        # ── figure with n_phi subplots ────────────────────────────────────────
        fig, axes = plt.subplots(nrows, ncols,
                                 figsize=(4.5 * ncols, 5 * nrows),
                                 squeeze=False)

        for i_phi, (phi_rad, phi_deg) in enumerate(zip(PHI_RAD, PHI_DEG)):
            ax = axes[i_phi // ncols][i_phi % ncols]

            # vessel contour at this phi (same as connection_length.py)
            vessel_contour = vessel.rzslice(phi_deg, units='m')
            vc = vessel_contour.nodes          # (nv, 2): R, Z [m]
            Rlo_s, Rhi_s = vc[:, 0].min(), vc[:, 0].max()
            Zlo_s, Zhi_s = vc[:, 1].min(), vc[:, 1].max()
            gmargin = 0.05
            Rlo_g = Rlo_s - gmargin * (Rhi_s - Rlo_s)
            Rhi_g = Rhi_s + gmargin * (Rhi_s - Rlo_s)
            Zlo_g = Zlo_s - gmargin * (Zhi_s - Zlo_s)
            Zhi_g = Zhi_s + gmargin * (Zhi_s - Zlo_s)

            # LCFS at this phi (same as connection_length.py)
            idx      = np.argmin(np.abs(phis_deg_hi - phi_deg))
            lcfs_r   = np.sqrt(gamma[idx, :, 0]**2 + gamma[idx, :, 1]**2)
            lcfs_z   = gamma[idx, :, 2]
            lcfs_r   = np.append(lcfs_r, lcfs_r[0])
            lcfs_z   = np.append(lcfs_z, lcfs_z[0])
            lcfs_polygon = Polygon2d(np.column_stack([lcfs_r[:-1], lcfs_z[:-1]]))

            # R-Z grid masked inside LCFS and outside vessel (same as connection_length.py)
            r_pts  = np.linspace(Rlo_g, Rhi_g, args.res)
            z_pts  = np.linspace(Zlo_g, Zhi_g, args.res)
            rzmesh = R3grid.rzmesh(r_pts, z_pts, phi_deg)
            rzmesh.domain = remove_nodes2d(rzmesh.domain,
                                           remove_inside=lcfs_polygon,
                                           remove_outside=vessel_contour)
            n_nodes = rzmesh.domain.nodes.shape[0]

            grid_file = f'rzslice_phi{i_phi:02d}.grid'
            dat_file  = f'rzslice_phi{i_phi:02d}.dat'
            rzmesh.savetxt(grid_file)
            print(f'  phi={phi_deg:6.2f}°  {n_nodes:,} nodes  tracing ...',
                  end='', flush=True)

            tasks.fieldline_connection(grid_file, args.maxlen,
                                       output=dat_file, ierr=True)
            d = Dataset.loadtxt(dat_file)

            # plot (same style as connection_length.py)
            plt.sca(ax)
            try:
                d['Lc'].plot(vscale='log', cmap=viridis, vlabel=r'$L_c$ [m]')
            except (ValueError, Exception) as e:
                # log scale fails when all Lc are identical / zero / NaN
                ax.text(0.5, 0.5, f'no valid Lc\n({e})',
                        ha='center', va='center', transform=ax.transAxes,
                        fontsize=6, color='red')
            ax.plot(vc[:, 0], vc[:, 1], 'k-',  lw=0.8, label='vessel')
            ax.fill(lcfs_r,   lcfs_z,   color='white', zorder=2)
            ax.plot(lcfs_r,   lcfs_z,   'k--', lw=0.8, label='LCFS', zorder=3)
            ax.legend(fontsize=6, loc='upper right')
            ax.set_xlabel('R [m]', fontsize=7)
            ax.set_ylabel('Z [m]', fontsize=7)
            ax.set_title(f'φ = {phi_rad:.3f} rad  ({phi_deg:.1f}°)', fontsize=8)
            ax.set_aspect('equal')
            ax.tick_params(labelsize=6)
            print('  done')

        # hide unused axes if n_phi is not a perfect square
        for j in range(args.n_phi, nrows * ncols):
            axes[j // ncols][j % ncols].set_visible(False)

        fig.suptitle(
            f'Connection length — vessel={args.vessel}   max={args.maxlen} m\n'
            f'{entry}',
            fontsize=9, y=1.01)
        fig.tight_layout()
        plt.savefig(out_png, dpi=150, bbox_inches='tight')
        plt.close(fig)

        os.chdir(orig_cwd)

    print(f'  → saved: {out_png}')

print('\nDone.')
