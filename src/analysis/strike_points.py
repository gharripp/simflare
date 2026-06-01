"""Field-line strike points and strike-point density (flare_analysis workflow).

Implements the FLARE tutorial recipe:

  1. ``fluxsurf3d_grid`` generates launch points on a flux surface,
  2. artificial cross-field diffusion is added (``control.fieldline.diffusion``)
     to mimic particle/heat exhaust, with a capped integration step,
  3. ``fieldline_connection(..., ufwd=True, ubwd=True)`` traces to the wall and
     records strike-point coordinates,
  4. ``strike_point_density`` post-processes the strike points into a density
     field on the boundary surface (NetCDF).

Also provides helpers to read strike points back as (toroidal, poloidal) angles
and to bin them into a density on a (phi, theta) grid for plotting.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class StrikePointResult:
    lc_file: Path
    grid_file: Path
    density_file: Path
    n_launch: int


def compute_strike_points(
    reference_point: tuple[float, float, float],
    nfp: int,
    nphi: int = 45,
    ntheta: int = 180,
    diffusion: float = 1.0e-5,
    hmax: float = 0.0175,
    dphi: float = 0.4,
    maxlen: float = 100.0,
    grid_file: str | Path = 'fluxsurf3d.grid',
    lc_file: str | Path = 'lc.dat',
    density_file: str | Path = 'strike_point_density.nc',
) -> StrikePointResult:
    """Generate launch grid, trace with diffusion, post-process density.

    Parameters
    ----------
    reference_point:
        A point ``(R [m], Z [m], phi [deg])`` on the flux surface to launch from
        (e.g. the outboard-midplane LCFS point, `LcfsGeometry.R_out`).
    nfp:
        Toroidal symmetry (``nsym``) for ``fluxsurf3d_grid``.
    nphi, ntheta:
        Toroidal / poloidal launch-grid resolution on the flux surface.
    diffusion:
        Artificial cross-field diffusion coefficient.
    hmax:
        Max integration step [rad] (~1° = 0.0175).
    dphi:
        Toroidal resolution [deg] for boundary refinement in the density task.
    maxlen:
        Max field-line length [m] (``lcmax``).  Caps confined/stochastic lines
        that never strike the wall, bounding runtime.
    """
    from flare import control, tasks

    grid_file = Path(grid_file)
    lc_file = Path(lc_file)
    density_file = Path(density_file)

    print(f'  fluxsurf3d_grid: ref={reference_point}, nsym={nfp}, '
          f'nphi={nphi}, ntheta={ntheta} ...')
    tasks.fluxsurf3d_grid(reference_point, nfp, nphi, ntheta,
                          endpoints=False, output=str(grid_file))

    control.fieldline.diffusion = diffusion
    control.fieldline.hmax = hmax
    n_launch = nphi * ntheta

    print(f'  fieldline_connection (diffusion={diffusion}, hmax={hmax}, '
          f'lcmax={maxlen} m) with strike-point output ...')
    # ierr=True records per-line error codes instead of a fatal ERROR STOP when
    # an individual field line fails to converge (cf. the connection_length
    # workflow); lcmax bounds confined/stochastic lines that never strike.
    tasks.fieldline_connection(str(grid_file), lcmax=maxlen,
                               ufwd=True, ubwd=True, ierr=True,
                               output=str(lc_file))

    print(f'  strike_point_density (dphi={dphi}) ...')
    tasks.strike_point_density(str(lc_file), dphi=dphi, output=str(density_file))
    print(f'  → {density_file}')

    return StrikePointResult(
        lc_file=lc_file, grid_file=grid_file, density_file=density_file,
        n_launch=n_launch)


def gather_strike_points(lc_file: str | Path, patch: int = 1
                         ) -> dict[str, np.ndarray]:
    """Return forward/backward strike points as (toroidal, poloidal) angles [deg].

    Reads the ``fieldline_connection`` dataset and converts strike points on the
    given boundary *patch* from mesh (u1, u2) to surface (phi, v) coordinates
    via ``flare.analysis.boundary.strike_points``.
    """
    from moose.data import Dataset
    from flare.analysis import boundary

    d = Dataset.loadtxt(str(lc_file))
    out: dict[str, np.ndarray] = {}
    for direction in ('fwd', 'bwd'):
        try:
            phi, v = boundary.strike_points(d, direction, patch)
            out[f'{direction}_phi'] = np.asarray(phi)
            out[f'{direction}_v'] = np.asarray(v)
        except Exception as e:           # patch absent / no strike points
            print(f'  ({direction}) no strike points on patch {patch}: {e}')
            out[f'{direction}_phi'] = np.empty(0)
            out[f'{direction}_v'] = np.empty(0)
    return out


def density_on_grid(
    strike_phi: np.ndarray,
    strike_v: np.ndarray,
    phi_edges: np.ndarray,
    theta_edges: np.ndarray,
) -> np.ndarray:
    """2-D histogram of strike points → counts per (phi, theta) cell.

    Returns an array of shape ``(len(theta_edges)-1, len(phi_edges)-1)`` aligned
    with `preprocessing.flare_model.wall_surface_xyz` (theta rows, phi cols).
    """
    if strike_phi.size == 0:
        return np.zeros((theta_edges.size - 1, phi_edges.size - 1))
    H, _, _ = np.histogram2d(strike_v % 360.0, strike_phi % 360.0,
                             bins=[theta_edges, phi_edges])
    return H
