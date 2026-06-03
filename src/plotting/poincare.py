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
    formats: tuple[str, ...] = ('png', 'pdf'),
) -> plt.Figure:
    """Assemble a square grid of Poincaré sections — one subplot per file.

    Parameters
    ----------
    dat_files:
        Per-section ``poincare_maps_<k>.dat`` files (sorted by section index).
    section_phis / vessel_contours / lcfs_contours:
        Optional index-aligned lists (one entry per file) for the subplot title
        angle and the vessel / LCFS overlays.  Missing entries are skipped.
    formats:
        Image suffixes to write (default both PNG and PDF); ``out_path``'s own
        suffix is replaced by each.
    """
    from flare.analysis.poincare_map import loadtxt_maps

    dat_files = list(dat_files)
    n = len(dat_files)
    if n == 0:
        raise FileNotFoundError('no poincare_maps_*.dat files to plot')
    ncols = int(np.ceil(np.sqrt(n)))
    nrows = int(np.ceil(n / ncols))

    # ── first pass: load punctures and gather a common R-Z extent ────────────
    pts_per_ax: list[np.ndarray] = []
    rlo, rhi = np.inf, -np.inf
    zlo, zhi = np.inf, -np.inf
    for idx, dat in enumerate(dat_files):
        maps = loadtxt_maps(str(dat))
        pts_list = [m.points[:, 0:2] for m in maps if m.npoints > 0]
        pts = np.vstack(pts_list) if pts_list else np.empty((0, 2))
        pts_per_ax.append(pts)
        if pts.size:                       # 1–99% to ignore stray open-line outliers
            rlo = min(rlo, np.percentile(pts[:, 0], 1)); rhi = max(rhi, np.percentile(pts[:, 0], 99))
            zlo = min(zlo, np.percentile(pts[:, 1], 1)); zhi = max(zhi, np.percentile(pts[:, 1], 99))
        if vessel_contours is not None and vessel_contours[idx] is not None:
            vc = vessel_contours[idx]
            rlo = min(rlo, vc[:, 0].min()); rhi = max(rhi, vc[:, 0].max())
            zlo = min(zlo, vc[:, 1].min()); zhi = max(zhi, vc[:, 1].max())
    if not np.isfinite(rlo):               # fallback if nothing was drawable
        rlo, rhi, zlo, zhi = 0.0, 1.0, -0.5, 0.5
    mr = 0.04 * (rhi - rlo); mz = 0.04 * (zhi - zlo)
    xlim = (rlo - mr, rhi + mr); ylim = (zlo - mz, zhi + mz)

    # ── size the figure so equal-aspect cells tile without row/col gaps ──────
    dR, dZ = xlim[1] - xlim[0], ylim[1] - ylim[0]
    cell_h = 3.0
    cell_w = cell_h * (dR / dZ)
    left_m, right_m = 0.55, 0.15
    top_m = 0.5 if title else 0.15
    bot_m = 0.5
    figw = ncols * cell_w + left_m + right_m
    figh = nrows * cell_h + top_m + bot_m

    fig, axes = plt.subplots(nrows, ncols, figsize=(figw, figh),
                             sharex=True, sharey=True,
                             gridspec_kw={'hspace': 0, 'wspace': 0},
                             squeeze=False)

    for idx in range(n):
        ax = axes[idx // ncols][idx % ncols]
        pts = pts_per_ax[idx]
        if pts.size:
            ax.scatter(pts[:, 0], pts[:, 1], s=marker_size, c='k', linewidths=0)

        if section_phis is not None:
            phi = section_phis[idx]
        else:
            phi = float('nan')

        if vessel_contours is not None and vessel_contours[idx] is not None:
            vc = vessel_contours[idx]
            ax.plot(vc[:, 0], vc[:, 1], 'b-', lw=0.7)
        if lcfs_contours is not None and lcfs_contours[idx] is not None:
            lr, lz = lcfs_contours[idx]
            ax.plot(lr, lz, 'r--', lw=0.7)

        # φ label as an in-axes annotation (a title would reintroduce row gaps)
        ax.text(0.03, 0.97, f'φ = {phi:.1f}°', transform=ax.transAxes,
                fontsize=8, va='top', ha='left',
                bbox=dict(facecolor='white', alpha=0.65, edgecolor='none', pad=2))
        ax.set_xlabel('R [m]', fontsize=7)
        ax.set_ylabel('Z [m]', fontsize=7)
        ax.tick_params(labelsize=6)
        ax.set_aspect('equal')
        ax.label_outer()   # hide inner tick labels/axis labels for shared axes

    axes[0, 0].set_xlim(xlim)
    axes[0, 0].set_ylim(ylim)

    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].set_visible(False)

    if title:
        fig.suptitle(title, fontsize=11)
    fig.subplots_adjust(left=left_m / figw, right=1.0 - right_m / figw,
                        top=1.0 - top_m / figh, bottom=bot_m / figh,
                        hspace=0, wspace=0)

    if out_path is not None:
        out_path = Path(out_path)
        for fmt in formats:
            path = out_path.with_suffix(f'.{fmt.lstrip(".")}')
            fig.savefig(str(path), dpi=150)
            print(f'  Saved: {path.name}')
    return fig
