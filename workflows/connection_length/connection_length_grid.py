#!/usr/bin/env python3
"""
Compute and plot connection length as a 3×3 grid of R-Z cross-sections at 9
phi slices evenly spanning 0 → π/2, for every optimised config in a dataset.

Mirrors the logic in connection_length.py exactly — one mgrid per config
generated on-the-fly from the JSON's BiotSavart field — but loops over 9
phi values and assembles the results into a single figure with one shared
colorbar on the right side of the grid.

The 9 phi-slice traces run in parallel via Python multiprocessing: one
subprocess per phi slice, each with its own isolated FLARE state.  The main
process generates the mgrid once, then gathers results and writes the figure.

Output:
    output/connection_length_grid/<config_name>/
        connection_length_<config_name>_nr<NR>_nz<NZ>_nphi<NPHI>.png

Run examples:
    # single specific JSON
    conda run -n simflare python3 workflows/connection_length/connection_length_grid.py \\
        --json data/archive_may13/all_in_one_array/output/<dir>/design_opt_final.json

    # single debug config (first one found in dataset)
    conda run -n simflare python3 workflows/connection_length/connection_length_grid.py --debug

    # first 10 configs
    conda run -n simflare python3 workflows/connection_length/connection_length_grid.py --first10

    # all configs
    conda run -n simflare python3 workflows/connection_length/connection_length_grid.py

    # custom dataset, lower resolution
    conda run -n simflare python3 workflows/connection_length/connection_length_grid.py \\
        --dataset data/archive_may13/all_in_one_array/output \\
        --vessel origami --res 64 --nr 32 --nz 32 --nphi 32
"""

import argparse
import multiprocessing as mp
import os
import shutil
import sys
import tempfile

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

# ── paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT   = os.path.dirname(os.path.dirname(SCRIPT_DIR))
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
                    help='Vessel boundary file (default: extended)')
parser.add_argument('--res',    type=int,   default=128, metavar='N',
                    help='R-Z grid resolution N×N per slice (default: 128)')
parser.add_argument('--maxlen', type=float, default=50.0, metavar='M',
                    help='Max field-line length [m] (default: 50)')
parser.add_argument('--nr',     type=int,   default=128,
                    help='Mgrid radial points (default: 128)')
parser.add_argument('--nz',     type=int,   default=128,
                    help='Mgrid z points (default: 128)')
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

DATASET_DIR = args.dataset or os.path.join(DATA_DIR,
              'archive_may13', 'all_in_one_array', 'output')
if args.vessel != 'json':
    VESSEL_FILE = os.path.join(DATA_DIR, 'boundries',
                               f'{args.vessel}_vessel.kisslinger')
    if not os.path.isfile(VESSEL_FILE):
        sys.exit(f'Vessel file not found: {VESSEL_FILE}')
else:
    VESSEL_FILE = None  # resolved per-config from JSON

# phi grid: n_phi values from 0 to π/2, converted to degrees for flare
PHI_RAD = np.linspace(0, np.pi / 2, args.n_phi)
PHI_DEG = np.degrees(PHI_RAD)

# ── simsopt / moose imports (main process only — no flare here) ───────────────
from simsopt._core import load as simsopt_load
from simsopt.geo   import SurfaceXYZTensorFourier
from moose.data              import Dataset
from moose.geometry          import Polygon2d
from moose.geometry.surfaces.torosurf import Torosurf

# ── preload vessel surface (skipped for --vessel json; resolved per-config) ──
mgrid_margin = 0.10
if args.vessel != 'json':
    vessel  = Torosurf.loadtxt(VESSEL_FILE, units='cm')
    vc0     = vessel.rzslice(0.0, units='m').nodes
    Rlo0, Rhi0 = vc0[:, 0].min(), vc0[:, 0].max()
    Zlo0, Zhi0 = vc0[:, 1].min(), vc0[:, 1].max()
else:
    vessel = None
    Rlo0 = Rhi0 = Zlo0 = Zhi0 = None  # computed per-config after JSON load
if args.vessel != 'json':
    rmin = Rlo0 - mgrid_margin * (Rhi0 - Rlo0);  rmax = Rhi0 + mgrid_margin * (Rhi0 - Rlo0)
    zmin = Zlo0 - mgrid_margin * (Zhi0 - Zlo0);  zmax = Zhi0 + mgrid_margin * (Zhi0 - Zlo0)
    print(f'Vessel at phi=0°:  R=[{Rlo0:.3f}, {Rhi0:.3f}] m   Z=[{Zlo0:.3f}, {Zhi0:.3f}] m')
    print(f'Mgrid domain:      R=[{rmin:.3f}, {rmax:.3f}] m   Z=[{zmin:.3f}, {zmax:.3f}] m')
else:
    rmin = rmax = zmin = zmax = None   # set per-config below

# ── viridis colormap with white at zero (wall-adjacent) ──────────────────────
viridis = mpl.colormaps['viridis'].copy()
viridis.colors[0] = [1, 1, 1]


def _count_coils(field):
    if hasattr(field, 'coils'):
        return len(field.coils)
    return sum(_count_coils(bf) for bf in getattr(field, 'Bfields', []))


# ── worker function: runs in a subprocess, isolated FLARE state ───────────────
def _trace_phi_slice(wargs: dict) -> int:
    """Trace one phi slice and write a .dat file to shared_dir."""
    import os
    import numpy as np

    # flare + moose imports are local so each subprocess gets a fresh FLARE init
    from flare import model, tasks
    from moose.grids import R3grid
    from moose.tools import remove_nodes2d
    from moose.geometry import Polygon2d
    from moose.geometry.surfaces.torosurf import Torosurf

    i_phi       = wargs['i_phi']
    phi_deg     = wargs['phi_deg']
    shared_dir  = wargs['shared_dir']
    vessel_file = wargs['vessel_file']
    res         = wargs['res']
    maxlen      = wargs['maxlen']
    gamma       = wargs['gamma']
    phis_deg_hi = wargs['phis_deg_hi']
    mgrid_path  = wargs['mgrid_path']

    # each worker gets its own subdirectory to avoid FLARE cwd conflicts
    worker_dir = os.path.join(shared_dir, f'worker_{i_phi:02d}')
    os.makedirs(worker_dir, exist_ok=True)
    os.chdir(worker_dir)

    vessel_w       = Torosurf.loadtxt(vessel_file, units='cm')
    vessel_contour = vessel_w.rzslice(phi_deg, units='m')
    vc = vessel_contour.nodes          # (nv, 2): R, Z [m]
    Rlo_s, Rhi_s = vc[:, 0].min(), vc[:, 0].max()
    Zlo_s, Zhi_s = vc[:, 1].min(), vc[:, 1].max()
    gmargin = 0.05
    Rlo_g = Rlo_s - gmargin * (Rhi_s - Rlo_s)
    Rhi_g = Rhi_s + gmargin * (Rhi_s - Rlo_s)
    Zlo_g = Zlo_s - gmargin * (Zhi_s - Zlo_s)
    Zhi_g = Zhi_s + gmargin * (Zhi_s - Zlo_s)

    lcfs_polygon = None
    try:
        idx    = np.argmin(np.abs(phis_deg_hi - phi_deg))
        lcfs_r = np.sqrt(gamma[idx, :, 0]**2 + gamma[idx, :, 1]**2)
        lcfs_z = gamma[idx, :, 2]
        lcfs_r = np.append(lcfs_r, lcfs_r[0])
        lcfs_z = np.append(lcfs_z, lcfs_z[0])
        lcfs_polygon = Polygon2d(np.column_stack([lcfs_r[:-1], lcfs_z[:-1]]))
    except Exception as e:
        print(f'  [phi={phi_deg:.1f}°] LCFS warning: {e}', flush=True)

    r_pts  = np.linspace(Rlo_g, Rhi_g, res)
    z_pts  = np.linspace(Zlo_g, Zhi_g, res)
    rzmesh = R3grid.rzmesh(r_pts, z_pts, phi_deg)
    rzmesh.domain = remove_nodes2d(rzmesh.domain,
                                   remove_inside=lcfs_polygon,
                                   remove_outside=vessel_contour)
    n_nodes = rzmesh.domain.nodes.shape[0]

    grid_file = os.path.join(worker_dir, f'rzslice_phi{i_phi:02d}.grid')
    dat_file  = os.path.join(shared_dir,  f'rzslice_phi{i_phi:02d}.dat')
    rzmesh.savetxt(grid_file)

    boundary = {'wall': model.Torosurf(vessel_file,
                                       stellarator_symmetry=True, units='cm')}
    equi3d   = model.Equi3d_Mgrid(mgrid_path, amplitudes=np.ones(1))
    model.init(boundary, equi3d)

    print(f'  [phi={phi_deg:6.2f}°]  {n_nodes:,} nodes  tracing ...', flush=True)
    tasks.fieldline_connection(grid_file, maxlen, output=dat_file, ierr=True)
    print(f'  [phi={phi_deg:6.2f}°]  done', flush=True)

    return i_phi


# ── collect config directories ────────────────────────────────────────────────
if args.json:
    json_abs = os.path.abspath(args.json)
    if not os.path.isfile(json_abs):
        sys.exit(f'JSON not found: {json_abs}')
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

ncols   = int(np.ceil(np.sqrt(args.n_phi)))
nrows   = int(np.ceil(args.n_phi / ncols))
res_tag = f'{args.vessel}_maxlen{args.maxlen:g}_res{args.res}_nr{args.nr}_nz{args.nz}_nphi{args.nphi}'

# ── main loop over configs ────────────────────────────────────────────────────
for i_cfg, config_path in enumerate(config_dirs):
    entry     = os.path.basename(config_path)
    json_path = os.path.abspath(args.json) if args.json else os.path.join(config_path, 'design_opt_final.json')
    out_dir   = os.path.join(OUTPUT_BASE, entry)
    out_png   = os.path.join(out_dir, f'Lc_{entry}_{res_tag}.png')

    if not args.no_skip and os.path.isfile(out_png):
        print(f'[{i_cfg+1}/{len(config_dirs)}] skipping (exists): {entry}')
        continue

    print(f'\n[{i_cfg+1}/{len(config_dirs)}] {entry}')

    # ── load simsopt JSON ─────────────────────────────────────────────────────
    print('  Loading simsopt JSON ...')
    data    = simsopt_load(json_path)
    bs_surf = data[0][0] if isinstance(data[0], (list, tuple)) else data[0]
    bs   = bs_surf.biotsavart
    surf = bs_surf.surface
    nfp  = surf.nfp
    print(f'  nfp={nfp},  {_count_coils(bs)} coils,  surface mpol={surf.mpol} ntor={surf.ntor}')

    if args.vessel == 'json':
        from preprocessing.vessel import vessel_kisslinger_from_json
        _vessel_ks = os.path.join(out_dir, 'vessel_from_json.kisslinger')
        if not os.path.isfile(_vessel_ks):
            os.makedirs(out_dir, exist_ok=True)
            vessel_kisslinger_from_json(data, _vessel_ks)
        VESSEL_FILE = _vessel_ks
        vessel  = Torosurf.loadtxt(VESSEL_FILE, units='cm')
        vc0     = vessel.rzslice(0.0, units='m').nodes
        Rlo0, Rhi0 = vc0[:, 0].min(), vc0[:, 0].max()
        Zlo0, Zhi0 = vc0[:, 1].min(), vc0[:, 1].max()
        rmin = Rlo0 - mgrid_margin * (Rhi0 - Rlo0);  rmax = Rhi0 + mgrid_margin * (Rhi0 - Rlo0)
        zmin = Zlo0 - mgrid_margin * (Zhi0 - Zlo0);  zmax = Zhi0 + mgrid_margin * (Zhi0 - Zlo0)
        print(f'  Vessel (from JSON) phi=0°: R=[{Rlo0:.3f}, {Rhi0:.3f}] m  Z=[{Zlo0:.3f}, {Zhi0:.3f}] m')

    surf_hi = SurfaceXYZTensorFourier(
        mpol=surf.mpol, ntor=surf.ntor, nfp=surf.nfp, stellsym=surf.stellsym,
        quadpoints_phi=np.linspace(0, 1, 128, endpoint=False),
        quadpoints_theta=np.linspace(0, 1, 256, endpoint=False))
    surf_hi.x = surf.x.copy()
    gamma       = surf_hi.gamma()           # (128, 256, 3)
    phis_deg_hi = np.linspace(0, 360, 128, endpoint=False)

    # ── generate mgrid (once, shared across all phi-slice workers) ────────────
    shared_dir = tempfile.mkdtemp(prefix='cl_grid_')
    mgrid_path = os.path.join(shared_dir, 'mgrid_generated.nc')
    print(f'  Generating mgrid  (nr={args.nr}, nz={args.nz}, nphi={args.nphi}) ...',
          end='', flush=True)
    bs.to_mgrid(mgrid_path, nr=args.nr, nz=args.nz, nphi=args.nphi,
                rmin=rmin, rmax=rmax, zmin=zmin, zmax=zmax, nfp=nfp)
    print('  done')

    # ── launch one subprocess per phi slice ───────────────────────────────────
    worker_args = [
        {
            'i_phi':       i_phi,
            'phi_deg':     float(PHI_DEG[i_phi]),
            'shared_dir':  shared_dir,
            'vessel_file': VESSEL_FILE,
            'res':         args.res,
            'maxlen':      args.maxlen,
            'gamma':       gamma,
            'phis_deg_hi': phis_deg_hi,
            'mgrid_path':  mgrid_path,
        }
        for i_phi in range(args.n_phi)
    ]

    print(f'  Tracing {args.n_phi} phi slices in parallel ({args.n_phi} workers) ...')
    with mp.Pool(processes=args.n_phi) as pool:
        pool.map(_trace_phi_slice, worker_args)

    # ── reconstruct phi_data from dat files ───────────────────────────────────
    phi_data = []
    for i_phi, (phi_rad, phi_deg) in enumerate(zip(PHI_RAD, PHI_DEG)):
        vessel_contour = vessel.rzslice(phi_deg, units='m')
        vc = vessel_contour.nodes

        lcfs_r = lcfs_z = None
        try:
            idx    = np.argmin(np.abs(phis_deg_hi - phi_deg))
            lcfs_r = np.sqrt(gamma[idx, :, 0]**2 + gamma[idx, :, 1]**2)
            lcfs_z = gamma[idx, :, 2]
            lcfs_r = np.append(lcfs_r, lcfs_r[0])
            lcfs_z = np.append(lcfs_z, lcfs_z[0])
        except Exception:
            pass

        dat_file = os.path.join(shared_dir, f'rzslice_phi{i_phi:02d}.dat')
        d = Dataset.loadtxt(dat_file)

        phi_data.append({
            'd':       d,
            'vc':      vc,
            'lcfs_r':  lcfs_r,
            'lcfs_z':  lcfs_z,
            'phi_rad': phi_rad,
            'phi_deg': phi_deg,
        })

    # ── compute global Lc range and spatial limits ────────────────────────────
    all_lc   = np.concatenate([p['d']['Lc'].values.flatten() for p in phi_data])
    lc_max_g = float(all_lc.max())
    lc_min_g = float(all_lc[all_lc > 0].min()) if (all_lc > 0).any() else 1.0

    all_vc_R = np.concatenate([p['vc'][:, 0] for p in phi_data])
    all_vc_Z = np.concatenate([p['vc'][:, 1] for p in phi_data])
    pad_r = 0.03 * (all_vc_R.max() - all_vc_R.min())
    pad_z = 0.03 * (all_vc_Z.max() - all_vc_Z.min())
    xlim_g = (all_vc_R.min() - pad_r, all_vc_R.max() + pad_r)
    ylim_g = (all_vc_Z.min() - pad_z, all_vc_Z.max() + pad_z)

    # ── figure sizing: each cell has the exact data aspect ratio ──────────────
    data_r  = xlim_g[1] - xlim_g[0]
    data_z  = ylim_g[1] - ylim_g[0]
    cell_w  = 2.79          # 3× the previous 0.93"
    cell_h  = cell_w * data_z / data_r * 0.80   # 20% vertical squeeze
    left_m  = 0.55          # ylabel + ticks
    right_m = 1.65          # colorbar gap
    top_m   = 0.75          # suptitle + legend
    bot_m   = 0.38          # xlabel + ticks
    figw = ncols * cell_w + left_m + right_m
    figh = nrows * cell_h + top_m  + bot_m

    fig, axes = plt.subplots(nrows, ncols, figsize=(figw, figh),
                             sharex=True, sharey=True,
                             gridspec_kw={'hspace': 0, 'wspace': 0},
                             squeeze=False)

    # ── plot all subplots ─────────────────────────────────────────────────────
    for i_phi, pd in enumerate(phi_data):
        ax = axes[i_phi // ncols][i_phi % ncols]

        plt.sca(ax)
        pd['d']['Lc'].plot(vmin=lc_min_g, vmax=lc_max_g,
                           cmap=viridis, vlabel=r'$L_c$ [m]')
        ax.set_title('')    # strip any auto-generated subplot title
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

    # Copy all original config contents into the output folder, then add the plot
    shutil.copytree(config_path, out_dir, dirs_exist_ok=True)
    plt.savefig(out_png, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  → saved: {out_png}')

    shutil.rmtree(shared_dir)

print('\nDone.')
