"""Plot heat flux output from Firefly."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_heat_flux_summary(
    out_dir: str | Path,
    json_name: str = '',
    out_path: str | Path | None = None,
) -> plt.Figure | None:
    """Plot heat flux summary from Firefly output directory.

    Looks for NetCDF files written by firefly.tasks.heat_load_proxy in out_dir.
    Returns None if no output files are found.
    """
    from moose.data import Dataset

    out_dir = Path(out_dir)
    nc_files = sorted(out_dir.glob('*.nc'))
    if not nc_files:
        print(f'  No NetCDF output found in {out_dir}')
        return None

    d = Dataset.loadtxt(str(nc_files[0]))

    fig, ax = plt.subplots(figsize=(8, 4))
    try:
        d['q'].plot(ax=ax, cmap='inferno')
    except Exception:
        print('  Warning: could not plot heat flux field from NetCDF')
        return None

    ax.set_title('Heat flux  q [W/m²]' + (f'  ({json_name})' if json_name else ''),
                 fontsize=9)
    ax.set_xlabel('Toroidal angle φ [deg]')
    ax.set_ylabel('Poloidal arc length [m]')
    plt.tight_layout()

    if out_path is not None:
        plt.savefig(str(out_path), dpi=150, bbox_inches='tight')
        print(f'  Saved: {Path(out_path).name}')

    return fig
