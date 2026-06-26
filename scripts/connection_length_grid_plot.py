#!/usr/bin/env python3
"""
Assemble 3×3 connection-length grid plots from pre-computed phi-slice data.

Run after all connection_length_grid_compute.py array tasks have completed.
For each config the script checks that all n_phi .dat files are present, then
reloads the config JSON (for LCFS) and the vessel file (for the contour) and
produces the figure.  The original config folder contents are also copied into
the output directory so the output is a self-contained, enriched dataset.

Output:
    output/connection_length_grid/<entry>/
        Lc_<entry>_nr<NR>_nz<NZ>_nphi<NPHI>.png
        <all files copied from the original config folder>

Run examples:
    # single config
    python scripts/connection_length_grid_plot.py \\
        --json data/archive_may13/all_in_one_array/output/<dir>/design_opt_final.json

    # first 10 configs
    python scripts/connection_length_grid_plot.py --first10

    # full dataset (skips if PNG already exists)
    python scripts/connection_length_grid_plot.py

    # force re-plot even if PNG exists
    python scripts/connection_length_grid_plot.py --no_skip
"""

import argparse
import os
import shutil
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

# ── paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT   = os.path.dirname(SCRIPT_DIR)
DATA_DIR    = os.path.join(os.path.dirname(REPO_ROOT), 'data')
OUTPUT_BASE = os.path.join(REPO_ROOT, 'output', 'connection_length_grid')

# ── argument parsing ──────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--json',    default=None, metavar='FILE',
                    help='Path to a single design_opt_final.json; skips dataset iteration')
parser.add_argument('--dataset', default=None, metavar='DIR',
                    help='Root directory containing per-config output folders '
                         '(default: data/archive_may13/all_in_one_array/output)')
parser.add_argument('--vessel', default='extended',
                    choices=['extended', 'origami', 'big_torus', 'even_bigger_torus', 'json'],
                    help='Vessel boundary (default: extended); "json" extracts PillPipeSDF from the config JSON')
parser.add_argument('--maxlen', type=float, default=50.0, metavar='M',
                    help='Max field-line length [m] used during compute (default: 50)')
parser.add_argument('--res',    type=int,   default=128, metavar='N',
                    help='R-Z grid resolution used during compute (default: 128)')
parser.add_argument('--nr',     type=int,   default=128,
                    help='Mgrid radial points used during compute (default: 128)')
parser.add_argument('--nz',     type=int,   default=128,
                    help='Mgrid z points used during compute (default: 128)')
parser.add_argument('--nphi',   type=int,   default=64,
                    help='Mgrid toroidal planes used during compute (default: 64)')
parser.add_argument('--n_phi',  type=int,   default=9,
                    help='Number of phi slices (must match compute run; default: 9)')
parser.add_argument('--phi_min_deg', type=float, default=0.0,
                    help='First toroidal slice angle in degrees (default: 0)')
parser.add_argument('--phi_max_deg', type=float, default=90.0,
                    help='Last toroidal slice angle in degrees (default: 90)')
parser.add_argument('--r_min', type=float, default=None,
                    help='Optional lower R bound for a traced R-Z zoom grid [m]')
parser.add_argument('--r_max', type=float, default=None,
                    help='Optional upper R bound for a traced R-Z zoom grid [m]')
parser.add_argument('--z_min', type=float, default=None,
                    help='Optional lower Z bound for a traced R-Z zoom grid [m]')
parser.add_argument('--z_max', type=float, default=None,
                    help='Optional upper Z bound for a traced R-Z zoom grid [m]')
parser.add_argument('--debug',   action='store_true',
                    help='Process only the first config found, then exit')
parser.add_argument('--first10', action='store_true',
                    help='Process only the first 10 configs')
parser.add_argument('--no_skip', action='store_true',
                    help='Re-plot even if the PNG already exists')
args = parser.parse_args()

DATASET_DIR = args.dataset or os.path.join(DATA_DIR,
              'archive_may13', 'all_in_one_array', 'output')
if args.vessel != 'json':
    VESSEL_FILE = os.path.join(DATA_DIR, 'boundries',
                               f'{args.vessel}_vessel.kisslinger')
    if not os.path.isfile(VESSEL_FILE):
        sys.exit(f'Vessel file not found: {VESSEL_FILE}')
else:
    VESSEL_FILE = None  # resolved per-config from JSON

if args.phi_max_deg <= args.phi_min_deg:
    sys.exit('--phi_max_deg must be greater than --phi_min_deg')
zoom_values = [args.r_min, args.r_max, args.z_min, args.z_max]
if any(v is not None for v in zoom_values):
    if not all(v is not None for v in zoom_values):
        sys.exit('--r_min, --r_max, --z_min, and --z_max must be supplied together')
    if args.r_max <= args.r_min:
        sys.exit('--r_max must be greater than --r_min')
    if args.z_max <= args.z_min:
        sys.exit('--z_max must be greater than --z_min')

PHI_DEG = np.linspace(args.phi_min_deg, args.phi_max_deg, args.n_phi)
PHI_RAD = np.radians(PHI_DEG)

phi_range_tag = ''
if not (np.isclose(args.phi_min_deg, 0.0) and np.isclose(args.phi_max_deg, 90.0)):
    phi_range_tag = f'_phi{args.phi_min_deg:g}-{args.phi_max_deg:g}'
zoom_tag = ''
if args.r_min is not None:
    zoom_tag = (f'_zoomR{args.r_min:g}-{args.r_max:g}'
                f'_Z{args.z_min:g}-{args.z_max:g}')
res_tag = (f'{args.vessel}_maxlen{args.maxlen:g}_res{args.res}_nr{args.nr}'
           f'_nz{args.nz}_nphi{args.nphi}{phi_range_tag}{zoom_tag}')

# ── imports ───────────────────────────────────────────────────────────────────
from simsopt._core import load as simsopt_load
from simsopt.geo   import SurfaceXYZTensorFourier
from moose.data    import Dataset
from moose.geometry.surfaces.torosurf import Torosurf

# ── vessel (shared across configs when using a boundary file) ────────────────
if args.vessel != 'json':
    vessel = Torosurf.loadtxt(VESSEL_FILE, units='cm')
else:
    vessel = None  # loaded per-config inside the main loop

# ── viridis colormap with white at zero ──────────────────────────────────────
viridis = mpl.colormaps['viridis'].copy()
viridis.colors[0] = [1, 1, 1]

# ── collect config directories ────────────────────────────────────────────────
if args.json:
    json_abs = os.path.abspath(args.json)
    if not os.path.isfile(json_abs):
        sys.exit(f'JSON not found: {json_abs}')
    config_dirs = [os.path.dirname(json_abs)]
    print(f'[json] Single config: {config_dirs[0]}')
else:
    all_entries = sorted(
        os.path.join(DATASET_DIR, e)
        for e in os.listdir(DATASET_DIR)
        if os.path.isdir(os.path.join(DATASET_DIR, e))
           and os.path.isfile(os.path.join(DATASET_DIR, e, 'design_opt_final.json'))
    )
    if not all_entries:
        sys.exit(f'No config dirs found in {DATASET_DIR}')
    if args.debug:
        config_dirs = all_entries[:1]
        print(f'[debug] {config_dirs[0]}')
    elif args.first10:
        config_dirs = all_entries[:10]
        print(f'[first10] {len(config_dirs)} configs')
    else:
        config_dirs = all_entries
        print(f'Processing {len(config_dirs)} configs')

ncols = int(np.ceil(np.sqrt(args.n_phi)))
nrows = int(np.ceil(args.n_phi / ncols))

# ── main loop ─────────────────────────────────────────────────────────────────
for i_cfg, config_path in enumerate(config_dirs):
    entry     = os.path.basename(config_path)
    json_path = os.path.abspath(args.json) if args.json else os.path.join(config_path, 'design_opt_final.json')
    out_dir   = os.path.join(OUTPUT_BASE, entry)
    out_png   = os.path.join(out_dir, f'Lc_{entry}_{res_tag}.png')
    phi_dir   = os.path.join(out_dir, 'phi_data')

    if not args.no_skip and os.path.isfile(out_png):
        print(f'[{i_cfg+1}/{len(config_dirs)}] skipping (PNG exists): {entry}')
        continue

    print(f'\n[{i_cfg+1}/{len(config_dirs)}] {entry}')

    # ── check all phi .dat files are present ──────────────────────────────────
    missing = []
    dat_files = []
    for i_phi in range(args.n_phi):
        dat_tag  = f'phi{i_phi:02d}_n{args.n_phi}_{res_tag}'
        # compute script saves slice.dat + slice.grid together in a per-phi subdir
        dat_path = os.path.join(phi_dir, dat_tag, 'slice.dat')
        dat_files.append(dat_path)
        if not os.path.isfile(dat_path):
            missing.append(f'phi{i_phi:02d}')

    if missing:
        print(f'  [skip] missing phi slices: {", ".join(missing)} '
              f'— run compute script first')
        continue

    # ── load JSON for LCFS reconstruction (and vessel if --vessel json) ──────────
    print('  Loading JSON ...')
    data    = simsopt_load(json_path)
    bs_surf = data[0][0] if isinstance(data[0], (list, tuple)) else data[0]
    surf    = bs_surf.surface

    # High-resolution LCFS surface, sampled densely in the *parameter* phi.  For a
    # SurfaceXYZTensorFourier the toroidal quadpoint is a parameter, NOT the
    # cylindrical angle (the map is nonlinear), so a fixed quadpoint index is not a
    # constant-phi cut.  lcfs_rz_at_phi() extracts a true constant-phi contour by
    # picking, per theta, the densely-sampled node nearest the requested phi.  This
    # must match connection_length_grid_compute.py so the dashed LCFS and the mask
    # used during tracing coincide.
    _LCFS_NPHI = 2048
    _LCFS_NTHETA = 256
    surf_hi = SurfaceXYZTensorFourier(
        mpol=surf.mpol, ntor=surf.ntor, nfp=surf.nfp, stellsym=surf.stellsym,
        quadpoints_phi=np.linspace(0, 1, _LCFS_NPHI, endpoint=False),
        quadpoints_theta=np.linspace(0, 1, _LCFS_NTHETA, endpoint=False))
    surf_hi.x = surf.x.copy()
    _lcfs_gamma = surf_hi.gamma()                                      # (NPHI, NTHETA, 3)
    _lcfs_R   = np.hypot(_lcfs_gamma[:, :, 0], _lcfs_gamma[:, :, 1])
    _lcfs_Z   = _lcfs_gamma[:, :, 2]
    _lcfs_cyl = np.degrees(np.arctan2(_lcfs_gamma[:, :, 1],
                                      _lcfs_gamma[:, :, 0])) % 360.0

    def lcfs_rz_at_phi(phi_deg):
        """True constant-phi LCFS contour (R, Z) at cylindrical angle phi_deg."""
        target = phi_deg % 360.0
        dphi = np.abs((_lcfs_cyl - target + 180.0) % 360.0 - 180.0)
        k = np.argmin(dphi, axis=0)
        th = np.arange(_LCFS_NTHETA)
        return _lcfs_R[k, th], _lcfs_Z[k, th]

    if args.vessel == 'json':
        sys.path.insert(0, SCRIPT_DIR)
        from vessel_utils import vessel_kisslinger_from_json
        vessel_name = 'vessel_from_json'
        if phi_range_tag:
            vessel_name += phi_range_tag
        vessel_ks = os.path.join(out_dir, f'{vessel_name}.kisslinger')
        if not os.path.isfile(vessel_ks):
            os.makedirs(out_dir, exist_ok=True)
            vessel_kisslinger_from_json(data, vessel_ks,
                                        phi_min_deg=args.phi_min_deg,
                                        phi_max_deg=args.phi_max_deg)
        vessel = Torosurf.loadtxt(vessel_ks, units='cm')

    # ── reconstruct phi_data from .dat files + cheap recomputation ───────────
    phi_data = []
    for i_phi, (phi_rad, phi_deg) in enumerate(zip(PHI_RAD, PHI_DEG)):
        vessel_contour = vessel.rzslice(phi_deg, units='m')
        vc = vessel_contour.nodes

        lcfs_r = lcfs_z = None
        try:
            lcfs_r, lcfs_z = lcfs_rz_at_phi(phi_deg)
            lcfs_r = np.append(lcfs_r, lcfs_r[0])
            lcfs_z = np.append(lcfs_z, lcfs_z[0])
        except Exception:
            pass

        d = Dataset.loadtxt(dat_files[i_phi])
        phi_data.append({
            'd':       d,
            'vc':      vc,
            'lcfs_r':  lcfs_r,
            'lcfs_z':  lcfs_z,
            'phi_rad': phi_rad,
            'phi_deg': phi_deg,
        })
        print(f'  loaded phi {i_phi:02d}  ({phi_deg:.1f}°)')

    # ── global Lc range and spatial limits ────────────────────────────────────
    all_lc   = np.concatenate([p['d']['Lc'].values.flatten() for p in phi_data])
    lc_max_g = float(all_lc.max())
    lc_min_g = float(all_lc[all_lc > 0].min()) if (all_lc > 0).any() else 1.0

    all_vc_R = np.concatenate([p['vc'][:, 0] for p in phi_data])
    all_vc_Z = np.concatenate([p['vc'][:, 1] for p in phi_data])
    pad_r = 0.03 * (all_vc_R.max() - all_vc_R.min())
    pad_z = 0.03 * (all_vc_Z.max() - all_vc_Z.min())
    xlim_g = (all_vc_R.min() - pad_r, all_vc_R.max() + pad_r)
    ylim_g = (all_vc_Z.min() - pad_z, all_vc_Z.max() + pad_z)
    if args.r_min is not None:
        xlim_g = (args.r_min, args.r_max)
        ylim_g = (args.z_min, args.z_max)

    # ── figure sizing ─────────────────────────────────────────────────────────
    data_r  = xlim_g[1] - xlim_g[0]
    data_z  = ylim_g[1] - ylim_g[0]
    cell_w  = 2.79
    cell_h  = cell_w * data_z / data_r * 0.80
    left_m  = 0.55
    right_m = 1.65
    top_m   = 0.75
    bot_m   = 0.38
    figw = ncols * cell_w + left_m + right_m
    figh = nrows * cell_h + top_m  + bot_m

    fig, axes = plt.subplots(nrows, ncols, figsize=(figw, figh),
                             sharex=True, sharey=True,
                             gridspec_kw={'hspace': 0, 'wspace': 0},
                             squeeze=False)

    # ── plot subplots ─────────────────────────────────────────────────────────
    for i_phi, pd in enumerate(phi_data):
        ax = axes[i_phi // ncols][i_phi % ncols]

        plt.sca(ax)
        pd['d']['Lc'].plot(vmin=lc_min_g, vmax=lc_max_g,
                           cmap=viridis, vlabel=r'$L_c$ [m]')
        ax.set_title('')
        try:
            ax.collections[0].colorbar.remove()
        except Exception:
            pass

        ax.plot(pd['vc'][:, 0], pd['vc'][:, 1], 'k-',  lw=0.8)
        if pd['lcfs_r'] is not None:
            ax.fill(pd['lcfs_r'], pd['lcfs_z'], color='white', zorder=2)
            ax.plot(pd['lcfs_r'], pd['lcfs_z'], 'k--', lw=0.8, zorder=3)

        ax.text(0.03, 0.97,
                f'φ={pd["phi_rad"]:.3f} rad  ({pd["phi_deg"]:.1f}°)',
                transform=ax.transAxes, fontsize=7, va='top', ha='left',
                bbox=dict(facecolor='white', alpha=0.65, edgecolor='none', pad=2))

        ax.set_xlabel('R [m]', fontsize=7)
        ax.set_ylabel('Z [m]', fontsize=9)
        ax.tick_params(axis='x', labelsize=6)
        ax.tick_params(axis='y', labelsize=8)
        ax.label_outer()

    axes[0, 0].set_xlim(xlim_g)
    axes[0, 0].set_ylim(ylim_g)

    for j in range(args.n_phi, nrows * ncols):
        axes[j // ncols][j % ncols].set_visible(False)

    l = left_m  / figw
    r = 1.0 - right_m / figw
    t = 1.0 - top_m   / figh
    b = bot_m   / figh
    fig.subplots_adjust(left=l, right=r, top=t, bottom=b, hspace=0, wspace=0)

    sm = mpl.cm.ScalarMappable(
        norm=mpl.colors.Normalize(vmin=lc_min_g, vmax=lc_max_g),
        cmap=viridis)
    sm.set_array([])
    cbar_ax = fig.add_axes([r + 0.18/figw, b + 0.04*(t-b),
                             0.22/figw,     0.92*(t-b)])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label(r'$L_c$ [m]', fontsize=9)
    cbar.ax.tick_params(labelsize=7)

    leg_handles = [
        Line2D([0], [0], color='k', lw=0.8,         label='vessel'),
        Line2D([0], [0], color='k', lw=0.8, ls='--', label='LCFS'),
    ]
    fig.legend(handles=leg_handles, fontsize=7, ncol=2,
               bbox_to_anchor=(r + 0.04, 0.97), bbox_transform=fig.transFigure,
               loc='lower right', framealpha=0.7)

    fig.suptitle(
        f'Connection length — vessel={args.vessel}   max={args.maxlen} m\n'
        f'{entry}   ({res_tag})',
        fontsize=11, x=(l + r) / 2, y=(t + 1.0) / 2)

    # ── copy original config contents, then save PNG ──────────────────────────
    shutil.copytree(config_path, out_dir, dirs_exist_ok=True)
    plt.savefig(out_png, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  → saved: {out_png}')

print('\nDone.')
