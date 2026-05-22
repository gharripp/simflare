"""Wrap Firefly heat_load_proxy for heat flux calculations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class HeatFluxResult:
    out_dir: Path
    n0: float
    T0: float
    chi: float
    nparticles: int


def run_heat_flux(
    mgrid_file: str | Path,
    vessel_file: str | Path,
    vessel_units: str,
    lcfs_gamma: np.ndarray,
    n0: float = 1e19,
    T0: float = 10.0,
    chi: float = 1.0,
    nparticles: int = 50000,
    tau: float = 5e-7,
    nt: int = 36,
    np_mesh: int = 180,
    delta_r: float = 0.005,
    sol_inner: float = 0.002,
    sol_outer: float = 0.005,
    phi_ref: float = 0.0,
    dphi: float = 0.5,
    dl: float = 0.01,
    out_dir: str | Path = '.',
) -> HeatFluxResult:
    """Initialise FLARE + Firefly and compute heat flux on plasma-facing components.

    Parameters
    ----------
    mgrid_file, vessel_file, vessel_units:
        Equilibrium and boundary inputs (same as connection_length).
    lcfs_gamma:
        High-resolution LCFS surface (n_phi, n_theta, 3) XYZ [m] from
        preprocessing.simsopt_io.extract_lcfs_highres().
    n0, T0, chi, nparticles, tau:
        Firefly heat_load_proxy physical parameters.
    nt, np_mesh, delta_r, sol_inner, sol_outer, phi_ref:
        Firefly magnetic mesh parameters.
    dphi, dl:
        Output mesh resolution.
    out_dir:
        Directory for Firefly output files.
    """
    import os
    from flare import model, mmesh as flare_mmesh
    from moose.geometry import Hypersurf3d
    from moose.geometry.surfaces.torosurf import Torosurf
    from firefly import geometry as firefly_geometry
    from firefly import tasks as firefly_tasks

    mgrid_file  = Path(mgrid_file)
    vessel_file = Path(vessel_file)
    out_dir     = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prev_cwd = os.getcwd()
    os.chdir(out_dir)
    try:
        boundary = {'wall': model.Torosurf(
            str(vessel_file), stellarator_symmetry=True, units=vessel_units)}
        equi3d   = model.Equi3d_Mgrid(str(mgrid_file), amplitudes=np.ones(1))
        model.init(boundary, equi3d)

        # build LCFS Hypersurf3d from high-res gamma array
        lcfs_surf = Hypersurf3d(lcfs_gamma.reshape(-1, 3))

        mm = flare_mmesh.create_from_surface(
            lcfs_surf,
            nt=nt, np=np_mesh,
            delta_r=delta_r,
            sol_inner=sol_inner,
            sol_outer=sol_outer,
            phi_ref=phi_ref,
        )

        firefly_tasks.heat_load_proxy(
            mm,
            n0=n0, T0=T0, chi=chi,
            nparticles=nparticles, tau=tau,
            dphi=dphi, dl=dl,
        )
    finally:
        os.chdir(prev_cwd)

    return HeatFluxResult(
        out_dir=out_dir,
        n0=n0, T0=T0, chi=chi, nparticles=nparticles,
    )
