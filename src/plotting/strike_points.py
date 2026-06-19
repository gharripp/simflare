"""Plot field-line strike points (2D) and strike-point density (2D + 3D)."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


def plot_strike_points_2d(
    strike: dict[str, np.ndarray],
    density_cells: np.ndarray,
    phi_edges: np.ndarray,
    theta_edges: np.ndarray,
    title: str = '',
    cmap: str = 'plasma',
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Two-panel 2D view in (toroidal, poloidal) angle.

    Left: forward (red) / backward (blue) strike-point scatter.
    Right: strike-point density heatmap (counts per (phi, theta) cell).
    """
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(12, 5))

    for direction, color in (('fwd', 'r'), ('bwd', 'b')):
        phi = strike.get(f'{direction}_phi', np.empty(0))
        v = strike.get(f'{direction}_v', np.empty(0))
        if phi.size:
            axL.scatter(phi % 360.0, v % 360.0, s=0.05, color=color,
                        alpha=0.25, label=direction, linewidths=0)
    axL.set_xlabel('Toroidal angle [deg]')
    axL.set_ylabel('Poloidal angle [deg]')
    axL.set_title('Strike points')
    axL.legend(fontsize=8, markerscale=20)

    pcm = axR.pcolormesh(phi_edges, theta_edges, density_cells,
                         cmap=cmap, shading='flat')
    axR.set_xlabel('Toroidal angle [deg]')
    axR.set_ylabel('Poloidal angle [deg]')
    axR.set_title('Strike-point density')
    fig.colorbar(pcm, ax=axR, label='strike points / cell')

    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    if out_path is not None:
        fig.savefig(str(out_path), dpi=150, bbox_inches='tight')
        print(f'  Saved: {Path(out_path).name}')
    return fig


def plot_strike_density_3d(
    wall: dict[str, np.ndarray],
    density_cells: np.ndarray,
    title: str = '',
    cmap: str = 'plasma',
    out_path: str | Path | None = None,
    elev: float = 25.0,
    azim: float = -60.0,
    views: list[tuple[float, float]] | None = None,
    alpha_min: float = 0.12,
    alpha_gamma: float = 0.6,
    lcfs_slices: list[tuple[float, np.ndarray, np.ndarray]] | None = None,
) -> plt.Figure:
    """Render the wall surface coloured by strike-point density.

    Parameters
    ----------
    wall:
        ``wall_surface_xyz`` dict (node arrays ``X, Y, Z`` of shape (nθ, nφ)).
    density_cells:
        Per-cell counts of shape ``(nθ-1, nφ-1)`` aligned with the wall grid
        (use `analysis.strike_points.density_on_grid` with the wall node axes).
    lcfs_slices:
        Optional list of ``(phi_deg, R, Z)`` closed LCFS contours [m] (e.g. from
        `preprocessing.flare_model.lcfs_rz_closed`); each drawn as a cyan
        reference ring at its toroidal angle.
    views:
        Optional list of ``(elev, azim)`` viewpoints.  When given and saving,
        one PNG is written per view (``<stem>_e<elev>_a<azim>.png``) in addition
        to the default ``out_path``.  Defaults to ``[(elev, azim)]``.
    alpha_min, alpha_gamma:
        Low-density cells are made semitransparent so the near wall doesn't
        occlude the far side.  Per-cell opacity is
        ``alpha_min + (1-alpha_min) * norm**alpha_gamma`` (γ<1 lifts mid values),
        so empty/cold wall is faint and hot strike zones are near-opaque.
    """
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(projection='3d')

    vmax = float(density_cells.max()) if density_cells.size and density_cells.max() > 0 else 1.0
    norm = mpl.colors.Normalize(vmin=0.0, vmax=vmax)
    colormap = plt.colormaps[cmap]
    facecolors = colormap(norm(density_cells))

    # Scale opacity with density so the pitch-black low-density wall turns
    # semitransparent (lets you see through to strike zones on the far side).
    nrm = np.clip(norm(density_cells), 0.0, 1.0)
    facecolors[..., 3] = alpha_min + (1.0 - alpha_min) * nrm ** alpha_gamma

    ax.plot_surface(wall['X'], wall['Y'], wall['Z'],
                    facecolors=facecolors, rstride=1, cstride=1,
                    linewidth=0, antialiased=False, shade=False)

    if lcfs_slices:
        for k, (phi_deg, R, Z) in enumerate(lcfs_slices):
            phi = np.deg2rad(phi_deg)
            ax.plot(R * np.cos(phi), R * np.sin(phi), Z,
                    color='cyan', lw=1.2, alpha=0.9,
                    label='LCFS' if k == 0 else None)
        ax.legend(fontsize=8, loc='upper left')

    sm = mpl.cm.ScalarMappable(norm=norm, cmap=colormap)
    sm.set_array([])
    fig.colorbar(sm, ax=ax, shrink=0.6, label='strike points / cell')

    ax.set_xlabel('X [m]'); ax.set_ylabel('Y [m]'); ax.set_zlabel('Z [m]')
    try:
        ax.set_box_aspect((1, 1, 1))
    except Exception:
        pass
    if title:
        ax.set_title(title, fontsize=10)
    fig.tight_layout()

    if out_path is not None:
        out_path = Path(out_path)
        view_list = views if views is not None else [(elev, azim)]
        for vi_elev, vi_azim in view_list:
            ax.view_init(elev=vi_elev, azim=vi_azim)
            # default out_path keeps the primary view; extra views get a suffix
            if views is None:
                path = out_path
            else:
                path = out_path.with_name(
                    f'{out_path.stem}_e{int(round(vi_elev))}_a{int(round(vi_azim))}'
                    f'{out_path.suffix}')
            fig.savefig(str(path), dpi=150, bbox_inches='tight')
            print(f'  Saved: {path.name}')
    else:
        ax.view_init(elev=elev, azim=azim)
    return fig
