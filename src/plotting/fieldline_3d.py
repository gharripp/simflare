"""3D visualisation of traced magnetic field lines."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_fieldlines_3d(
    traces,
    title: str = '',
    wall: dict[str, np.ndarray] | None = None,
    out_path: str | Path | None = None,
    elev: float = 25.0,
    azim: float = -60.0,
) -> plt.Figure:
    """Plot a list of `analysis.fieldline_3d.FieldlineTrace` in 3D.

    Parameters
    ----------
    traces:
        List of FieldlineTrace (Cartesian ``x`` of shape (3, N)).
    wall:
        Optional ``wall_surface_xyz`` dict; drawn as a translucent surface.
    """
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(projection='3d')

    if wall is not None:
        ax.plot_surface(wall['X'], wall['Y'], wall['Z'],
                        color='0.7', alpha=0.12, linewidth=0,
                        rstride=4, cstride=4, antialiased=False)

    cmap = plt.colormaps['turbo']
    for i, t in enumerate(traces):
        c = cmap(i / max(1, len(traces) - 1))
        ax.plot(t.x[0], t.x[1], t.x[2], color=c, lw=0.6, label=t.label)

    ax.set_xlabel('X [m]'); ax.set_ylabel('Y [m]'); ax.set_zlabel('Z [m]')
    ax.view_init(elev=elev, azim=azim)
    if len(traces) <= 8:
        ax.legend(fontsize=6, loc='upper left')
    if title:
        ax.set_title(title, fontsize=10)
    try:
        ax.set_box_aspect((1, 1, 1))
    except Exception:
        pass
    fig.tight_layout()

    if out_path is not None:
        fig.savefig(str(out_path), dpi=150, bbox_inches='tight')
        print(f'  Saved: {Path(out_path).name}')
    return fig


def plot_fieldline_poloidal(
    traces,
    title: str = '',
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Companion R-Z (puncture-like) view: project traced nodes into the R-Z plane."""
    fig, ax = plt.subplots(figsize=(5, 6))
    cmap = plt.colormaps['turbo']
    for i, t in enumerate(traces):
        R = np.hypot(t.x[0], t.x[1])
        ax.plot(R, t.x[2], '.', ms=0.4, color=cmap(i / max(1, len(traces) - 1)),
                label=t.label)
    ax.set_xlabel('R [m]'); ax.set_ylabel('Z [m]'); ax.set_aspect('equal')
    if len(traces) <= 8:
        ax.legend(fontsize=6, loc='upper left')
    if title:
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    if out_path is not None:
        fig.savefig(str(out_path), dpi=150, bbox_inches='tight')
        print(f'  Saved: {Path(out_path).name}')
    return fig
