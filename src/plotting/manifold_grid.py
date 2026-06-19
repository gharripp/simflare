"""3x3 X-point manifold grid renderer.

Faithful extraction of Andrew's vendored `workflows/manifolds/plot_manifolds.py`,
reading the grouped run-dir layout via `analysis.manifold_io.ManifoldPaths`
instead of a flat directory. Renders one panel per phi: manifold dots (or s
-ordered lines), interior Poincaré dots, vessel + optimization-surface cross
sections, fixed points, invariant lines at phi=0, X-point zoom insets, and the
parabolic-cusp local-model overlay.
"""

from __future__ import annotations

import glob
import os
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.manifold_io import ManifoldPaths

_CAT_CMAP = plt.get_cmap('tab20')


def _cat_colors(labels):
    return _CAT_CMAP(np.asarray(labels).astype(int) % _CAT_CMAP.N)


def plot_manifold_grid(run_dir, *, out_path=None, dot_size: float = 5,
                       lines: bool = False, line_width: float = 0.6):
    """Render the 3x3 manifold grid from a manifold run directory.

    Parameters
    ----------
    run_dir:      run directory holding the grouped subfolders (meta/, poincare/, ...).
    out_path:     figure path to save (default ``<run_dir>/manifolds_3x3.png``).
    dot_size:     scatter marker area for classified manifolds (try ~0.5-1 to de-blob).
    lines:        draw classified manifolds as s-ordered LINES instead of dots.
    line_width:   line width when ``lines`` is True.
    """
    paths = ManifoldPaths(run_dir)
    root = paths.root

    # ── metadata ──────────────────────────────────────────────────────────────
    if paths.phis().exists():
        phis = np.atleast_1d(np.loadtxt(paths.phis()))
    else:
        phis = np.linspace(0, 0.5 if 'null=SN' in root.name else 0.25, 9)
    nphi = len(phis)

    xpoint_type = paths.xpoint_type().read_text().strip() if paths.xpoint_type().exists() else ''

    leg_is_stable = {}
    if paths.legs().exists():
        la = np.atleast_2d(np.loadtxt(paths.legs(), delimiter=',', usecols=(0, 4),
                                      dtype=str, skiprows=1))
        leg_is_stable = {int(kk): (kind.strip() == 'stable') for kk, kind in la}

    cusp = None
    if paths.parabolic_cusp().exists():
        lam, th, sig, D = np.loadtxt(paths.parabolic_cusp(), delimiter=',', skiprows=1)
        if lam > 0:        # local model derived for the +1 repeated eigenvalue
            cusp = (float(th), float(sig), float(D))
    CUSP_HALF = 0.02

    # ── per-file drawing helpers (close over style) ──────────────────────────
    def _scatter_file(ax, path, ds, color=None, label=None, alpha=None):
        if not os.path.exists(path):
            return
        d = np.loadtxt(path, delimiter=",")
        if not d.size:
            return
        if d.ndim == 1:
            d = d[None, :]
        d = d[np.ones(d.shape[0], dtype=bool)]
        if d.size == 0:
            return
        xi = 2 if d.shape[1] >= 5 else 1     # manifold [id,s,x,y,z] vs interior [id,x,y,z]
        R, Z = np.hypot(d[:, xi], d[:, xi + 1]), d[:, xi + 2]
        c = _cat_colors(d[:, 0]) if color is None else color
        ax.scatter(R, Z, s=ds, color=c, rasterized=True, label=label, alpha=alpha,
                   edgecolors='none', linewidths=0)

    def _line_file(ax, path, color=None, label=None, alpha=None, lw=0.6, leg_k=0, zorder=None):
        if not os.path.exists(path):
            return
        d = np.loadtxt(path, delimiter=",")
        if not d.size:
            return
        if d.ndim == 1:
            d = d[None, :]
        if d.shape[1] >= 5:                       # [id, s, x, y, z]: order by parameter s
            order = np.argsort(d[:, 1], kind='stable')
            R = np.hypot(d[order, 2], d[order, 3])
            Z = d[order, 4]
        else:                                     # legacy [id, x, y, z]
            df = pd.DataFrame(d[:, :4], columns=['id', 'x', 'y', 'z'])
            df['ret'] = df.groupby('id').cumcount()
            df = df.sort_values(['ret', 'id'])
            R = np.hypot(df['x'].to_numpy(), df['y'].to_numpy())
            Z = df['z'].to_numpy()
        c = color if color is not None else _cat_colors([leg_k])[0]
        ax.plot(R, Z, color=c, lw=lw, label=label, alpha=alpha, rasterized=True, zorder=zorder)

    def draw_panel(ax, i, interior_dot_size=1.0, leg_alpha=1.0, leg_lw=0.5,
                   leg_zorder=0, dot_alpha=None, manif_lw=1.5):
        _scatter_file(ax, paths.interior(i), interior_dot_size, alpha=1.0)
        for f in sorted(glob.glob(str(paths.poincare / f"poincare_*_{i}_*.txt"))):
            m = re.search(r'_(\d+)\.txt$', os.path.basename(f))
            leg_k = int(m.group(1)) if m is not None else 0
            if xpoint_type in ('parabolic', 'snowflake', 'hyperbolic'):
                lbl = None
                if xpoint_type == 'parabolic':
                    col = 'black'
                elif leg_k in leg_is_stable:
                    stable = leg_is_stable[leg_k]
                    col = 'red' if stable else 'blue'
                    lbl = 'stable manifold' if stable else 'unstable manifold'
                else:
                    col = None
                if lines:
                    _line_file(ax, f, color=col, label=lbl, lw=line_width,
                               leg_k=leg_k, zorder=leg_zorder + 1)
                else:
                    _scatter_file(ax, f, dot_size, color=col, label=lbl)
                continue
            _line_file(ax, f, color=None, label=None, alpha=dot_alpha, lw=manif_lw,
                       leg_k=leg_k, zorder=leg_zorder + 1)

        f_v = paths.vessel_cross(i)
        if f_v.exists():
            v = np.atleast_2d(np.loadtxt(f_v, delimiter=',', skiprows=1))
            if v.size:
                ax.plot(v[:, 0], v[:, 1], 'k-', lw=1.0, label='vessel')
        f_s = paths.surface_cross(i)
        if f_s.exists():
            v = np.atleast_2d(np.loadtxt(f_s, delimiter=',', skiprows=1))
            if v.size:
                ax.plot(v[:, 0], v[:, 1], 'r--', lw=1.0, label='optimization surface')

        f_fp = paths.fixed_points_at(i)
        if f_fp.exists():
            fp = np.atleast_2d(np.loadtxt(f_fp, delimiter=',', skiprows=1))
            if fp.size:
                ax.plot(fp[0, 0], fp[0, 1], marker='o', color='tab:green',
                        ms=4, ls='none', label='axis')
                if fp.shape[0] > 1:
                    ax.plot(fp[1, 0], fp[1, 1], marker='X', color='tab:red',
                            ms=3, ls='none', label='X-point')
                if fp.shape[0] > 2:
                    ax.plot(fp[2, 0], fp[2, 1], marker='X', color='tab:red',
                            ms=3, ls='none')

        if i == 0 and paths.legs().exists() and paths.fixed_points_at(0).exists():
            fp0 = np.atleast_2d(np.loadtxt(paths.fixed_points_at(0), delimiter=',', skiprows=1))
            L = np.atleast_2d(np.loadtxt(paths.legs(), delimiter=',', usecols=(2, 3)))

            def _draw_legs(R0, Z0, flipZ):
                for vR, vZ in L:
                    vZ = -vZ if flipZ else vZ
                    ax.axline((R0, Z0), (R0 + vR, Z0 + vZ),
                              color='k', lw=leg_lw, alpha=leg_alpha, zorder=leg_zorder)

            if fp0.shape[0] > 1:
                _draw_legs(fp0[1, 0], fp0[1, 1], flipZ=False)
            if fp0.shape[0] > 2:
                _draw_legs(fp0[2, 0], fp0[2, 1], flipZ=True)

            if cusp is not None:
                th, sig, D = cusp
                v = np.array([np.cos(th), np.sin(th)])
                u = np.array([-v[1], v[0]])
                g = np.linspace(-CUSP_HALF, CUSP_HALF, 401)

                def _draw_cusp(R0, Z0, flipZ):
                    dR, dZ = np.meshgrid(g, g, indexing='xy')
                    dZs = -dZ if flipZ else dZ
                    xi = dR * v[0] + dZs * v[1]
                    eta = dR * u[0] + dZs * u[1]
                    H = 0.5 * sig * eta**2 - (D / 3.0) * xi**3
                    Hs = float(np.abs(H).max())
                    if Hs == 0.0:
                        return
                    ax.contour(R0 + g, Z0 + g, H, levels=[0.0], colors='m',
                               linewidths=1.0, linestyles='--', zorder=leg_zorder + 2)
                    ax.contour(R0 + g, Z0 + g, H,
                               levels=Hs * np.array([-0.1, -0.03, -0.01, -1e-3, 1e-3, 0.01, 0.03, 0.1]),
                               colors='0.5', linewidths=0.4, alpha=0.7, zorder=leg_zorder)

                ax.plot([], [], 'm--', lw=1.0, label='parabolic separatrix (local model)')
                if fp0.shape[0] > 1:
                    _draw_cusp(fp0[1, 0], fp0[1, 1], flipZ=False)
                if fp0.shape[0] > 2:
                    _draw_cusp(fp0[2, 0], fp0[2, 1], flipZ=True)

    # ── figure ────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(3, 3, figsize=(8.25, 10), sharex=True, sharey=True,
                             gridspec_kw={"wspace": 0, "hspace": 0})
    for i, ax in enumerate(axes.flat):
        draw_panel(ax, i)
        ax.text(0.5, 0.98, rf"$\phi/2\pi = {phis[i]:.4f}$",
                transform=ax.transAxes, ha='center', va='top', fontsize=8)
        ax.set_aspect('equal')
    axes[0, 0].set_xlim([0, 1])
    axes[0, 0].set_ylim([-0.5, 0.5])
    for ax in axes[-1, :]:
        ax.set_xlabel('R')
    for ax in axes[:, 0]:
        ax.set_ylabel('Z')

    ZOOM_HALF = 0.025 if xpoint_type == 'hyperbolic' else 0.01
    print(f"X-point type: {xpoint_type or '(unknown: meta/xpoint_type.txt missing)'}"
          f"  ->  ZOOM_HALF = {ZOOM_HALF}")

    def _add_zoom(ax, i, center, rect):
        R0, Z0 = center
        axins = ax.inset_axes(rect)
        draw_panel(axins, i, leg_zorder=5, dot_alpha=0.5)
        axins.set_xlim(R0 - ZOOM_HALF, R0 + ZOOM_HALF)
        axins.set_ylim(Z0 - ZOOM_HALF, Z0 + ZOOM_HALF)
        axins.set_aspect('equal')
        axins.set_xticks([]); axins.set_yticks([])
        ind = ax.indicate_inset_zoom(axins, edgecolor='0.4', lw=0.8)
        conns = getattr(ind, 'connectors', None)
        if conns is None and isinstance(ind, tuple):
            conns = ind[1]
        for c in (conns or []):
            c.set_visible(False)

    for i, ax in enumerate(axes.flat):
        f_fp = paths.fixed_points_at(i)
        if not f_fp.exists():
            continue
        fp = np.atleast_2d(np.loadtxt(f_fp, delimiter=',', skiprows=1))
        if fp.shape[0] > 1:
            _add_zoom(ax, i, (fp[1, 0], fp[1, 1]), [0.66, 0.66, 0.32, 0.32])
        if fp.shape[0] > 2:
            _add_zoom(ax, i, (fp[2, 0], fp[2, 1]), [0.66, 0.02, 0.32, 0.32])

    h, l = [], []
    for a in axes.flat:
        hh, ll = a.get_legend_handles_labels()
        h += hh; l += ll
    uniq = dict(zip(l, h))
    fig.legend(uniq.values(), uniq.keys(), loc='lower center',
               bbox_to_anchor=(0.5, 0.875), ncol=min(len(uniq), 4),
               frameon=False, markerscale=2)

    out_path = Path(out_path) if out_path is not None else (root / 'manifolds_3x3.png')
    fig.savefig(out_path, dpi=600, bbox_inches='tight')
    print(f"  Saved: {out_path}")
    return fig
