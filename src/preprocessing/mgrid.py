"""Generate MAKEGRID-compatible mgrid NetCDF files from simsopt BiotSavart fields."""

from __future__ import annotations

from enum import Enum
from pathlib import Path


class MgridMethod(str, Enum):
    """Backend used to generate the mgrid file."""
    BIOT_SAVART = "biot_savart"
    VMEC        = "vmec"    # future: VMEC equilibrium → MAKEGRID → mgrid
    DESC        = "desc"    # future: DESC equilibrium → mgrid


def generate_mgrid(
    bs,
    out_path: str | Path,
    rmin: float,
    rmax: float,
    zmin: float,
    zmax: float,
    nfp: int,
    nr: int = 128,
    nz: int = 128,
    nphi: int = 64,
    method: MgridMethod = MgridMethod.BIOT_SAVART,
    overwrite: bool = False,
) -> Path:
    """Generate a mgrid NetCDF file for use with FLARE.

    Parameters
    ----------
    bs:
        simsopt BiotSavart object.
    out_path:
        Destination .nc file path.
    rmin, rmax, zmin, zmax:
        Cylindrical domain bounds [m]. Use mgrid_domain_from_vessel() to derive.
    nfp:
        Number of field periods.
    nr, nz, nphi:
        Grid resolution (radial, axial, toroidal planes per field period).
    method:
        Generation backend. Only BIOT_SAVART is implemented; VMEC and DESC
        are reserved for future integration.
    overwrite:
        If False (default), skip generation when the file already exists.
        Set True to force regeneration (e.g. after changing resolution).
    """
    out_path = Path(out_path)

    if method == MgridMethod.VMEC:
        raise NotImplementedError(
            'MgridMethod.VMEC: VMEC→MAKEGRID integration is not yet implemented. '
            'Use MgridMethod.BIOT_SAVART or provide a pre-computed mgrid file.')
    if method == MgridMethod.DESC:
        raise NotImplementedError(
            'MgridMethod.DESC: DESC equilibrium integration is not yet implemented.')

    if out_path.exists() and not overwrite:
        print(f'  Using cached mgrid: {out_path.name}')
        return out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f'  Generating mgrid  (nr={nr}, nz={nz}, nphi={nphi})  [{method.value}] ...')
    bs.to_mgrid(
        str(out_path),
        nr=nr, nz=nz, nphi=nphi,
        rmin=rmin, rmax=rmax,
        zmin=zmin, zmax=zmax,
        nfp=nfp,
    )
    print(f'    Saved: {out_path.name}')
    return out_path
