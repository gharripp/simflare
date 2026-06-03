#!/usr/bin/env python3
"""Strike-point density on the PFCs via FIREFLY field-line reconstruction (fast).

Reuses the cached ``mmesh.nc`` / ``pfc.nc`` from mmesh_3x3.py, launches field lines on
the inner mesh boundary and bins where they strike the wall.  Mirrors the FIREFLY.pdf
"Strike point density (the fast way)" slide.

NOTE: first-pass stub — saves the raw ``strike_point_density.nc`` and a basic preview.

Example:
    conda run -p /data/common/raffael.wendlinger/envs/simflare python \\
        workflows/firefly_analysis/strike_point_density.py \\
        --json data/star_flake/star_flake.json --nprocs 1
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
DATA_DIR = os.path.join(os.path.dirname(REPO_ROOT), 'data')
sys.path.insert(0, os.path.join(REPO_ROOT, 'src'))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--json', required=True)
    p.add_argument('--vessel', default='json')
    p.add_argument('--outdir', default=None)
    p.add_argument('--nr', type=int, default=128)
    p.add_argument('--nz', type=int, default=128)
    p.add_argument('--nphi', type=int, default=64)
    p.add_argument('--nt', type=int, default=36)
    p.add_argument('--np-mesh', type=int, default=180, dest='np_mesh')
    p.add_argument('--delta-r', type=float, default=0.005, dest='delta_r')
    p.add_argument('--dcoeff', type=float, default=1.0e-5,
                   help='artificial field-line diffusion D [m²/m] (default 1e-5)')
    p.add_argument('--nsamples', type=int, default=1000000,
                   help='number of field-line samples (default 1e6)')
    p.add_argument('--dl', type=float, default=0.001, help='step along PFC [m] (default 0.001)')
    p.add_argument('--seed', type=int, default=1024)
    p.add_argument('--nprocs', type=int, default=None)
    args = p.parse_args()

    config_tag = os.path.basename(os.path.dirname(os.path.abspath(args.json)))
    outdir = os.path.abspath(
        args.outdir or os.path.join(REPO_ROOT, 'runs', 'firefly_analysis', config_tag))
    sp_dir = os.path.join(outdir, 'strike_points')
    os.makedirs(sp_dir, exist_ok=True)

    from preprocessing.firefly_model import load_firefly_model
    from firefly import tasks as firefly_tasks
    from moose.data import Dataset

    # reuse the mesh built by the mmesh step (no rebuild / no inner-boundary recompute)
    fm = load_firefly_model(args.json, args.vessel, work_dir=outdir, data_dir=DATA_DIR)
    fm.init_workspace(seed=args.seed)

    out_nc = os.path.join(sp_dir, 'strike_point_density.nc')
    print(f'\nComputing strike-point density (D={args.dcoeff:g}, N={args.nsamples:,}) ...')
    firefly_tasks.strike_point_density(args.dcoeff, args.nsamples, dl=args.dl, output=out_nc)
    print(f'Saved: {out_nc}')

    # ── basic preview: toroidal-vs-poloidal density of the first PFC block ────
    try:
        ds = Dataset.loadnc(out_nc)
        var = ds['p'] if 'p' in ds.keys() else ds[list(ds.keys())[0]]
        vals = np.asarray(var.values[0]) if hasattr(var.values, '__len__') else np.asarray(var.values)
        fig, ax = plt.subplots(figsize=(7, 4))
        im = ax.imshow(np.atleast_2d(vals).T, aspect='auto', origin='lower', cmap='hot')
        ax.set_xlabel('poloidal index'); ax.set_ylabel('toroidal index')
        ax.set_title(f'Strike-point density — {os.path.basename(args.json)}')
        fig.colorbar(im, ax=ax, label='p [m⁻²]')
        out_png = os.path.join(sp_dir, 'strike_point_density.png')
        fig.savefig(out_png, dpi=150, bbox_inches='tight'); plt.close(fig)
        print(f'Saved: {out_png}')
    except Exception as e:
        print(f'  (preview plot skipped: {e})')
    print('Done.')


if __name__ == '__main__':
    main()
