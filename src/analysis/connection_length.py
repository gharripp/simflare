"""Wrap FLARE field-line connection-length tracing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class ConnectionLengthResult:
    dat_file: Path
    grid_file: Path
    phi_deg: float
    n_nodes: int
    n_failed: int


def trace_connection_length(
    mgrid_file: str | Path,
    vessel_file: str | Path,
    vessel_units: str,
    phi_deg: float,
    res: int,
    maxlen: float,
    rmin: float,
    rmax: float,
    zmin: float,
    zmax: float,
    out_dir: str | Path,
    tag: str,
    lcfs_polygon=None,
) -> ConnectionLengthResult:
    """Initialise a FLARE model and trace field-line connection lengths.

    Parameters
    ----------
    mgrid_file:
        Path to mgrid NetCDF.
    vessel_file:
        Path to Kisslinger vessel file.
    vessel_units:
        Units used in vessel_file — 'cm' for Kisslinger files.
    phi_deg:
        Toroidal angle of the R-Z slice [deg].
    res:
        R-Z grid resolution (res × res before masking).
    maxlen:
        Max field-line length [m].
    rmin, rmax, zmin, zmax:
        R-Z domain for the tracing grid [m].
    out_dir:
        Directory where .grid and .dat files are written (FLARE requires cwd).
    tag:
        Short string used in output filenames.
    lcfs_polygon:
        Optional moose.geometry.Polygon2d to mask LCFS interior from the grid.

    Returns
    -------
    ConnectionLengthResult with paths and basic statistics.
    """
    import os
    from flare import model, tasks
    from moose.data import Dataset
    from moose.grids import R3grid
    from moose.tools import remove_nodes2d
    from moose.geometry import Polygon2d
    from moose.geometry.surfaces.torosurf import Torosurf

    mgrid_file  = Path(mgrid_file)
    vessel_file = Path(vessel_file)
    out_dir     = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    grid_file = str(out_dir / f'rzslice_{tag}.grid')
    dat_file  = str(out_dir / f'rzslice_{tag}.dat')

    # initialise model (FLARE loads from cwd-relative paths)
    prev_cwd = os.getcwd()
    os.chdir(out_dir)
    try:
        boundary = {'wall': model.Torosurf(
            str(vessel_file), stellarator_symmetry=True, units=vessel_units)}
        equi3d   = model.Equi3d_Mgrid(str(mgrid_file), amplitudes=np.ones(1))
        model.init(boundary, equi3d)

        # vessel contour at phi for grid masking
        vessel_surf = Torosurf.loadtxt(str(vessel_file), units=vessel_units)
        vessel_contour = vessel_surf.rzslice(phi_deg, units='m')

        r_pts  = np.linspace(rmin, rmax, res)
        z_pts  = np.linspace(zmin, zmax, res)
        rzmesh = R3grid.rzmesh(r_pts, z_pts, phi_deg)
        rzmesh.domain = remove_nodes2d(
            rzmesh.domain,
            remove_inside=lcfs_polygon,
            remove_outside=vessel_contour,
        )
        n_nodes = rzmesh.domain.nodes.shape[0]

        if Path(dat_file).exists():
            print(f'  Loading cached: {Path(dat_file).name}')
        else:
            rzmesh.savetxt(Path(grid_file).name)
            print(f'  Tracing {n_nodes:,} nodes (max {maxlen} m) ...')
            tasks.fieldline_connection(
                Path(grid_file).name, maxlen,
                output=Path(dat_file).name, ierr=True)

        d = Dataset.loadtxt(Path(dat_file).name)
        SUCCESS_CODES = {0, -1001, -1002, -1003, -1004}
        ierr_b = d['ierr_bwd'].values.flatten().astype(int)
        ierr_f = d['ierr_fwd'].values.flatten().astype(int)
        n_fail = int((~np.isin(ierr_b, list(SUCCESS_CODES)) |
                      ~np.isin(ierr_f, list(SUCCESS_CODES))).sum())
    finally:
        os.chdir(prev_cwd)

    return ConnectionLengthResult(
        dat_file=Path(dat_file),
        grid_file=Path(grid_file),
        phi_deg=phi_deg,
        n_nodes=n_nodes,
        n_failed=n_fail,
    )
