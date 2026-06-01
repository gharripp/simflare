"""Plot a 3×3 grid of Poincaré sections from FLARE poincare_maps output.

FLARE's ``poincare_map_*`` tasks with ``nsections > 1`` write one file per
toroidal section (``poincare_maps_0.dat`` … ``poincare_maps_<N-1>.dat``); each
file holds the puncture points of every traced field line at that section.  We
draw one subplot per file.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_poincare_grid(
    dat_files: list[str],
    section_phis: list[float] | None = None,
    vessel_contours: list[np.ndarray | None] | None = None,
    lcfs_contours: list[tuple[np.ndarray, np.ndarray] | None] | None = None,
    title: str = '',
    marker_size: float = 0.15,
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Assemble a square grid of Poincaré sections — one subplot per file.

    Parameters
    ----------
    dat_files:
        Per-section ``poincare_maps_<k>.dat`` files (sorted by section index).
    section_phis / vessel_contours / lcfs_contours:
        Optional index-aligned lists (one entry per file) for the subplot title
        angle and the vessel / LCFS overlays.  Missing entries are skipped.
    """
    from flare.analysis.poincare_map import loadtxt_maps

    dat_files = list(dat_files)
    n = len(dat_files)
    if n == 0:
        raise FileNotFoundError('no poincare_maps_*.dat files to plot')
    ncols = int(np.ceil(np.sqrt(n)))
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.2 * nrows),
                             squeeze=False)

    for idx, dat in enumerate(dat_files):
        ax = axes[idx // ncols][idx % ncols]
        maps = loadtxt_maps(str(dat))
        pts_list = [m.points[:, 0:2] for m in maps if m.npoints > 0]
        pts = np.vstack(pts_list) if pts_list else np.empty((0, 2))
        if pts.size:
            ax.scatter(pts[:, 0], pts[:, 1], s=marker_size, c='k', linewidths=0)

        if section_phis is not None:
            phi = section_phis[idx]
        elif maps:
            phi = float(maps[0].phiX)
        else:
            phi = float('nan')

        if vessel_contours is not None and vessel_contours[idx] is not None:
            vc = vessel_contours[idx]
            ax.plot(vc[:, 0], vc[:, 1], 'b-', lw=0.7)
        if lcfs_contours is not None and lcfs_contours[idx] is not None:
            lr, lz = lcfs_contours[idx]
            ax.plot(lr, lz, 'r--', lw=0.7)

        ax.set_title(f'φ = {phi:.1f}°', fontsize=8)
        ax.set_xlabel('R [m]', fontsize=7)
        ax.set_ylabel('Z [m]', fontsize=7)
        ax.tick_params(labelsize=6)
        ax.set_aspect('equal')

    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].set_visible(False)

    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()

    if out_path is not None:
        fig.savefig(str(out_path), dpi=150, bbox_inches='tight')
        print(f'  Saved: {Path(out_path).name}')
    return fig
