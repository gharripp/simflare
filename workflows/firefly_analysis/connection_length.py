#!/usr/bin/env python3
"""Connection-length plot from FIREFLY field-line reconstruction (the fast way).

Reuses the cached ``mmesh.nc`` / ``pfc.nc`` produced by mmesh_3x3.py, launches a grid
of field lines at a reference toroidal angle and reconstructs their connection length
from the flux-tube mesh (firefly.tasks.connection_length).  Mirrors the FIREFLY.pdf
"Connection length plots (the fast way)" slide.

NOTE: this is a first-pass stub — the launch grid is a simple vessel-masked R-Z mesh at
``--phi-ref``; refine the launch points / colour mapping as needed.

Example:
    conda run -p /data/common/raffael.wendlinger/envs/simflare python \\
        workflows/firefly_analysis/connection_length.py \\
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
    p.add_argument('--phi-ref', type=float, default=0.0, dest='phi_ref')
    p.add_argument('--res', type=int, default=200, help='launch-grid R×Z resolution (default 200)')
    p.add_argument('--max-lc', type=float, default=1e3, dest='max_lc',
                   help='max connection length [m] (default 1000)')
    p.add_argument('--nprocs', type=int, default=None)
    args = p.parse_args()

    config_tag = os.path.basename(os.path.dirname(os.path.abspath(args.json)))
    outdir = os.path.abspath(
        args.outdir or os.path.join(REPO_ROOT, 'runs', 'firefly_analysis', config_tag))
    cl_dir = os.path.join(outdir, 'connection_length')
    os.makedirs(cl_dir, exist_ok=True)

    from preprocessing.firefly_model import load_firefly_model
    from preprocessing.flare_model import lcfs_rz_closed, rzslice_symmetric
    from moose.grids import R3grid
    from moose.tools import remove_nodes2d
    from moose.geometry import Polygon2d
    from moose.geometry.surfaces.torosurf import Torosurf
    from moose.data import Dataset
    from firefly import tasks as firefly_tasks

    # reuse the mesh built by the mmesh step (no rebuild / no inner-boundary recompute)
    fm = load_firefly_model(args.json, args.vessel, work_dir=outdir, data_dir=DATA_DIR)
    fm.init_workspace()

    # ── build a vessel-masked R-Z launch grid at phi_ref ─────────────────────
    vessel = Torosurf.loadtxt(str(fm.vessel_file), units=fm.vessel_units)
    vc = rzslice_symmetric(vessel, args.phi_ref, units='m')
    vessel_poly = Polygon2d(np.column_stack([vc[:, 0], vc[:, 1]]))
    Rlo, Rhi = vc[:, 0].min(), vc[:, 0].max()
    Zlo, Zhi = vc[:, 1].min(), vc[:, 1].max()
    m = 0.05
    r_pts = np.linspace(Rlo - m * (Rhi - Rlo), Rhi + m * (Rhi - Rlo), args.res)
    z_pts = np.linspace(Zlo - m * (Zhi - Zlo), Zhi + m * (Zhi - Zlo), args.res)

    lcfs_poly = None
    lc = lcfs_rz_closed(fm.surf, args.phi_ref)
    if lc is not None:
        lr, lz = lc
        lcfs_poly = Polygon2d(np.column_stack([lr, lz]))

    grid = R3grid.rzmesh(r_pts, z_pts, args.phi_ref)
    grid.domain = remove_nodes2d(grid.domain, remove_inside=lcfs_poly,
                                 remove_outside=vessel_poly)
    grid_file = os.path.join(cl_dir, 'grid.dat')
    grid.savetxt(grid_file)

    # ── reconstruct connection length ────────────────────────────────────────
    lc_out = os.path.join(cl_dir, 'lc.dat')
    print(f'\nReconstructing connection length ({grid.domain.nodes.shape[0]:,} launch points) ...')
    firefly_tasks.connection_length(grid_file, max_lc=args.max_lc, output=lc_out)

    # ── plot ─────────────────────────────────────────────────────────────────
    ds = Dataset.loadtxt(lc_out)
    nodes = grid.domain.nodes
    lc_vals = np.asarray(ds[list(ds.keys())[0]].values).ravel()
    n = min(len(nodes), len(lc_vals))

    fig, ax = plt.subplots(figsize=(6, 6))
    sc = ax.scatter(nodes[:n, 0], nodes[:n, 1], c=np.clip(lc_vals[:n], 1e-2, args.max_lc),
                    s=3, cmap='turbo', norm=matplotlib.colors.LogNorm())
    ax.plot(np.append(vc[:, 0], vc[0, 0]), np.append(vc[:, 1], vc[0, 1]), 'k-', lw=0.8)
    if lc is not None:
        ax.plot(lr, lz, 'r-', lw=0.9)
    ax.set_aspect('equal'); ax.set_xlabel('R [m]'); ax.set_ylabel('Z [m]')
    ax.set_title(f'Connection length — {os.path.basename(args.json)}  (φ={args.phi_ref:.1f}°)')
    fig.colorbar(sc, ax=ax, label='$L_c$ [m]')
    out_png = os.path.join(cl_dir, 'connection_length.png')
    fig.savefig(out_png, dpi=150, bbox_inches='tight'); plt.close(fig)
    print(f'Saved: {out_png}\nDone.')


if __name__ == '__main__':
    main()
