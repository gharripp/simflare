"""Plot connection length Lc in an R-Z cross-section."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


def plot_connection_length(
    dat_file: str | Path,
    vessel_contour: np.ndarray,
    phi_rad: float,
    maxlen: float,
    vessel_label: str,
    lcfs_rz: tuple[np.ndarray, np.ndarray] | None = None,
    xpoint_markers: list[tuple[float, float]] | None = None,
    json_name: str = '',
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Plot Lc from a FLARE .dat file and return the Figure.

    Parameters
    ----------
    dat_file:
        Path to the .dat file written by FLARE's fieldline_connection.
    vessel_contour:
        (N, 2) R, Z [m] vessel boundary at the same phi.
    phi_rad:
        Toroidal angle of the slice [rad] (used for title).
    maxlen:
        Max field-line length used in tracing [m] (used for title).
    vessel_label:
        Short label for the vessel source (used in title and filename).
    lcfs_rz:
        Optional (R_array, Z_array) of the LCFS at this phi (closed contour).
    xpoint_markers:
        Optional list of (R, Z) [m] X-point positions to mark.
    json_name:
        Basename of the input JSON (shown as annotation in corner).
    out_path:
        If given, save the figure there.
    """
    from moose.data import Dataset

    d = Dataset.loadtxt(str(dat_file))

    viridis = mpl.colormaps['viridis'].copy()
    viridis.colors[0] = [1, 1, 1]   # Lc ≈ 0 (wall-adjacent) → white

    lc_vals = d['Lc'].values.flatten()
    lc_max  = float(lc_vals.max())
    lc_min  = float(lc_vals[lc_vals > 0].min()) if (lc_vals > 0).any() else 1.0

    fig, ax = plt.subplots(figsize=(5, 6))
    plt.sca(ax)
    d['Lc'].plot(vmin=lc_min, vmax=lc_max, cmap=viridis, vlabel=r'$L_c$ [m]')

    ax.plot(vessel_contour[:, 0], vessel_contour[:, 1], 'k-', lw=0.8, label='vessel')

    if lcfs_rz is not None:
        lcfs_r, lcfs_z = lcfs_rz
        ax.fill(lcfs_r, lcfs_z, color='white', zorder=2)
        ax.plot(lcfs_r, lcfs_z, 'k--', lw=0.8, label='LCFS', zorder=3)

    for i, (r_xp, z_xp) in enumerate(xpoint_markers or []):
        ax.plot(r_xp, z_xp, 'rx', ms=8, mew=1.5,
                label='X-point' if i == 0 else None, zorder=5)

    ax.collections[0].colorbar.remove()
    cbar = plt.colorbar(ax.collections[0], label=r'$L_c$ [m]',
                        ax=ax, pad=0.05, shrink=0.5)
    cbar.ax.tick_params(labelsize=12)

    phi_deg = np.degrees(phi_rad)
    ax.set_title(
        f'$L_c$   φ={phi_rad:.4f} rad ({phi_deg:.2f}°)'
        f'   ves: {vessel_label}   max {maxlen:.0f} m',
        fontsize=8)
    ax.set_xlabel('R [m]')
    ax.set_ylabel('Z [m]')
    ax.set_aspect('equal')
    ax.legend(fontsize=7, loc='upper left', framealpha=0.7)

    if json_name:
        ax.text(0.01, 0.01, json_name, transform=ax.transAxes,
                fontsize=6, va='bottom', ha='left',
                bbox=dict(facecolor='white', alpha=0.5, edgecolor='none', pad=1))

    plt.tight_layout()
    if out_path is not None:
        plt.savefig(str(out_path), dpi=150, bbox_inches='tight')
        print(f'  Saved: {Path(out_path).name}')

    return fig
