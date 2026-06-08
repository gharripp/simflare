"""Plot a square grid of flux surfaces + manifold legs over the half period.

One subplot per toroidal plane.  Each shows the flux-surface Poincare punctures
(black), the unstable manifold legs (red) and stable manifold legs (blue), with
the vessel wall and LCFS overlaid — same tiling style as
``plotting.poincare.plot_poincare_grid``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _clean_bigsteps(array: np.ndarray, threshold: float) -> np.ndarray:
    """Copy of *array* with NaNs inserted where consecutive points jump > threshold.

    Lets ``plot`` draw a manifold leg as connected tendrils that break across
    mapped segments instead of one line streaking across the plane (mirrors
    pyoculus ``utils.plot.clean_bigsteps``).
    """
    a = np.asarray(array, dtype=float).copy()
    if len(a) < 2:
        return a
    diff = np.linalg.norm(np.diff(a, axis=0), axis=1)
    a[np.where(diff > threshold)[0] + 1, :] = np.nan
    return a


def plot_manifold_grid(
    punctures: list[np.ndarray],
    manifolds: list[dict],
    section_phis: list[float] | None = None,
    vessel_contours: list[np.ndarray | None] | None = None,
    lcfs_contours: list[tuple[np.ndarray, np.ndarray] | None] | None = None,
    fixed_points: list[dict] | None = None,
    title: str = '',
    marker_size: float = 0.15,
    stepsize_limit: float | None = None,
    out_path: str | Path | None = None,
    formats: tuple[str, ...] = ('png', 'pdf'),
) -> plt.Figure:
    """Assemble the grid — one subplot per plane (index-aligned lists).

    Parameters
    ----------
    punctures:
        Per-plane ``(M, 2)`` arrays of flux-surface ``(R, Z)`` punctures [m].
    manifolds:
        Per-plane dicts ``{label: (N, 2) array}``; labels ending in ``unstable``
        are drawn red, ``stable`` blue, as connected curves.
    section_phis / vessel_contours / lcfs_contours / fixed_points:
        Optional index-aligned overlays (plane angle [deg], wall R-Z, LCFS R-Z,
        and ``{label: (R, Z)}`` X-point markers).
    stepsize_limit:
        Break manifold curves where consecutive points jump farther than this
        [m]; ``None`` picks ~8% of the smaller axis span automatically.
    """
    n = len(punctures)
    if n == 0:
        raise ValueError('no planes to plot')
    ncols = int(np.ceil(np.sqrt(n)))
    nrows = int(np.ceil(n / ncols))

    # ── common R-Z extent (punctures 1–99% to drop open-line outliers) ───────
    rlo, rhi = np.inf, -np.inf
    zlo, zhi = np.inf, -np.inf
    for idx in range(n):
        pts = punctures[idx]
        if pts.size:
            rlo = min(rlo, np.percentile(pts[:, 0], 1)); rhi = max(rhi, np.percentile(pts[:, 0], 99))
            zlo = min(zlo, np.percentile(pts[:, 1], 1)); zhi = max(zhi, np.percentile(pts[:, 1], 99))
        if vessel_contours is not None and vessel_contours[idx] is not None:
            vc = vessel_contours[idx]
            rlo = min(rlo, vc[:, 0].min()); rhi = max(rhi, vc[:, 0].max())
            zlo = min(zlo, vc[:, 1].min()); zhi = max(zhi, vc[:, 1].max())
    if not np.isfinite(rlo):
        rlo, rhi, zlo, zhi = 0.0, 1.0, -0.5, 0.5
    mr = 0.04 * (rhi - rlo); mz = 0.04 * (zhi - zlo)
    xlim = (rlo - mr, rhi + mr); ylim = (zlo - mz, zhi + mz)
    if stepsize_limit is None:
        stepsize_limit = 0.08 * min(xlim[1] - xlim[0], ylim[1] - ylim[0])

    # one distinct colour per manifold branch label, consistent across panels
    all_labels = sorted({lbl for md in manifolds if md for lbl in md})
    cmap = plt.get_cmap('tab10' if len(all_labels) <= 10 else 'tab20')
    label_color = {lbl: cmap(i % cmap.N) for i, lbl in enumerate(all_labels)}
    legend_rows = int(np.ceil(len(all_labels) / 4)) if all_labels else 0

    dR, dZ = xlim[1] - xlim[0], ylim[1] - ylim[0]
    cell_h = 3.0
    cell_w = cell_h * (dR / dZ)
    left_m, right_m = 0.55, 0.15
    top_m = 0.5 if title else 0.15
    bot_m = 0.5 + 0.26 * legend_rows
    figw = ncols * cell_w + left_m + right_m
    figh = nrows * cell_h + top_m + bot_m

    fig, axes = plt.subplots(nrows, ncols, figsize=(figw, figh),
                             sharex=True, sharey=True,
                             gridspec_kw={'hspace': 0, 'wspace': 0}, squeeze=False)

    for idx in range(n):
        ax = axes[idx // ncols][idx % ncols]
        pts = punctures[idx]
        if pts.size:
            ax.scatter(pts[:, 0], pts[:, 1], s=marker_size, c='k', linewidths=0)

        for label, leg in (manifolds[idx] or {}).items():
            if leg is None or len(leg) == 0:
                continue
            seg = _clean_bigsteps(leg, stepsize_limit)
            ax.plot(seg[:, 0], seg[:, 1], '-', color=label_color[label], lw=0.6, alpha=0.9)

        if fixed_points is not None and fixed_points[idx]:
            for xrz in fixed_points[idx].values():
                ax.plot(xrz[0], xrz[1], 'kx', ms=4, mew=1.0)

        if vessel_contours is not None and vessel_contours[idx] is not None:
            vc = vessel_contours[idx]
            ax.plot(vc[:, 0], vc[:, 1], color='0.4', lw=0.7)
        if lcfs_contours is not None and lcfs_contours[idx] is not None:
            lr, lz = lcfs_contours[idx]
            ax.plot(lr, lz, 'k--', lw=0.8)   # neutral so it doesn't clash with branch colours

        phi = section_phis[idx] if section_phis is not None else float('nan')
        ax.text(0.03, 0.97, f'φ = {phi:.1f}°', transform=ax.transAxes,
                fontsize=8, va='top', ha='left',
                bbox=dict(facecolor='white', alpha=0.65, edgecolor='none', pad=2))
        ax.set_xlabel('R [m]', fontsize=7)
        ax.set_ylabel('Z [m]', fontsize=7)
        ax.tick_params(labelsize=6)
        ax.set_aspect('equal')
        ax.label_outer()

    # identical limits on every panel (don't rely on sharex/sharey alone)
    for idx in range(n):
        ax = axes[idx // ncols][idx % ncols]
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].set_visible(False)

    if title:
        fig.suptitle(title, fontsize=11)
    fig.subplots_adjust(left=left_m / figw, right=1.0 - right_m / figw,
                        top=1.0 - top_m / figh, bottom=bot_m / figh, hspace=0, wspace=0)

    # one shared legend mapping each branch to its colour
    if all_labels:
        from matplotlib.lines import Line2D
        handles = [Line2D([0], [0], color=label_color[l], lw=1.6) for l in all_labels]
        names = [l.replace('_', ' ') for l in all_labels]
        fig.legend(handles, names, loc='lower center',
                   ncol=min(4, len(all_labels)), fontsize=7, framealpha=0.85,
                   title='manifold branches')

    if out_path is not None:
        out_path = Path(out_path)
        for fmt in formats:
            path = out_path.with_suffix(f'.{fmt.lstrip(".")}')
            fig.savefig(str(path), dpi=150)
            print(f'  Saved: {path.name}')
    return fig
