"""Shared FLARE model setup for the flare_analysis workflow.

Every flare_analysis step (Poincaré maps, 3D field-line traces, field-line
diffusion, strike-point density) needs the same preamble:

  1. load a simsopt design JSON  → BiotSavart field + LCFS surface,
  2. resolve a Kisslinger vessel file (a named boundary file, or one extracted
     from the design's own vessel SDF),
  3. generate (or reuse a cached) mgrid NetCDF from the BiotSavart field,
  4. initialise a FLARE model from the mgrid + vessel,
  5. (optionally) locate the magnetic axis via ``equi3d_autoconf`` so that tasks
     which report ``psiN`` / poloidal angle (Poincaré, ``fluxsurf3d_grid``) work.

`setup_flare_model` performs all of this inside a working directory (FLARE reads
and writes cwd-relative files) and returns a `FlareModel` handle with geometry
helpers used by the individual steps.

Both vessel modes converge on a single representation — a Kisslinger file loaded
as a `moose` `Torosurf` (R/Z in cm) — so downstream code never branches on the
vessel source.  ``--vessel json`` raises if the design has no vessel SDF (via
`preprocessing.vessel.vessel_kisslinger_from_json`).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .simsopt_io import load_design, extract_lcfs_highres, DesignData
from .vessel import vessel_kisslinger_from_json
from .mgrid import generate_mgrid


# ──────────────────────────────────────────────────────────────────────────────
# vessel resolution
# ──────────────────────────────────────────────────────────────────────────────
def resolve_vessel_file(
    design: DesignData,
    vessel: str,
    data_dir: str | Path,
    out_dir: str | Path,
) -> tuple[Path, str, str]:
    """Return ``(kisslinger_path, units, label)`` for the requested vessel.

    ``vessel='json'`` extracts the design's vessel SDF to a Kisslinger file in
    *out_dir* (raises if the design has no SDF).  Any other value is treated as
    a boundary-file stem under ``data_dir/boundries/<vessel>_vessel.kisslinger``.
    """
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)

    if vessel == 'json':
        ks_path = out_dir / 'vessel_from_json.kisslinger'
        if not ks_path.is_file():
            ks_path.parent.mkdir(parents=True, exist_ok=True)
            # raises ValueError if the design archive contains no PillPipeSDF
            vessel_kisslinger_from_json(design.raw, str(ks_path))
        return ks_path, 'cm', 'json'

    ks_path = data_dir / 'boundries' / f'{vessel}_vessel.kisslinger'
    if not ks_path.is_file():
        raise FileNotFoundError(f'Vessel file not found: {ks_path}')
    return ks_path, 'cm', vessel


def mgrid_bounds_from_vessel(
    vessel_file: str | Path,
    units: str = 'cm',
    margin: float = 0.15,
) -> tuple[float, float, float, float]:
    """Return ``(rmin, rmax, zmin, zmax)`` [m] enclosing the wall at every phi.

    The box must contain the wall over the *whole* toroidal range, otherwise
    field lines headed for the wall can leave the mgrid field domain first —
    which aborts strike-point tracing (``out of bounds``).  We therefore scan
    every stored toroidal slice for the global R/Z extent (a stellarator-
    symmetric wall stored over a half-period already captures both Z signs) and
    add a fractional margin.
    """
    from moose.geometry.surfaces.torosurf import Torosurf

    vessel = Torosurf.loadtxt(str(vessel_file), units=units)
    Rlo = Zlo = float('inf')
    Rhi = Zhi = float('-inf')
    for phi in vessel.phi:
        vc = vessel.rzslice(float(phi), units='m').nodes
        Rlo = min(Rlo, float(vc[:, 0].min())); Rhi = max(Rhi, float(vc[:, 0].max()))
        Zlo = min(Zlo, float(vc[:, 1].min())); Zhi = max(Zhi, float(vc[:, 1].max()))
    dr = margin * (Rhi - Rlo)
    dz = margin * (Zhi - Zlo)
    return Rlo - dr, Rhi + dr, Zlo - dz, Zhi + dz


def rzslice_symmetric(vessel, phi_deg: float, units: str = 'm') -> np.ndarray:
    """Return an ``(N, 2)`` R-Z wall contour at *any* toroidal angle.

    `Torosurf.rzslice` only covers the stored slices (here a half field period,
    0–90°).  This folds an arbitrary cylindrical phi into that range using field
    periodicity (``period = 360/symmetry``) and stellarator symmetry (reflect
    Z → −Z in the upper half-period), so wall contours are defined over 0–360°.
    """
    p0, p1 = float(vessel.phi[0]), float(vessel.phi[-1])
    lo, hi = min(p0, p1), max(p0, p1)
    span = hi - lo
    nsym = int(getattr(vessel, 'symmetry', 0) or 0)
    period = 360.0 / nsym if nsym > 0 else 2.0 * span
    half = period / 2.0

    f = (phi_deg - lo) % period
    flip = f > half + 1e-9
    if flip:
        f = period - f
    f = min(f, span)                       # guard tiny overshoot past stored range
    nodes = vessel.rzslice(lo + f, units=units).nodes.copy()
    if flip:
        nodes[:, 1] = -nodes[:, 1]
    return nodes


# ──────────────────────────────────────────────────────────────────────────────
# LCFS / reference-point geometry (used by Poincaré and fluxsurf3d_grid)
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class LcfsGeometry:
    """LCFS-derived launch geometry at a fixed toroidal angle."""
    phi_deg: float
    R_axis: float       # approximate magnetic-axis major radius [m]
    R_min: float        # inboard LCFS major radius [m]
    R_max: float        # outboard LCFS major radius [m]
    Z_mid: float        # Z of the outboard midplane point [m]
    R_out: float        # outboard-midplane major radius (== R_max-ish at Z~0) [m]


def lcfs_geometry(surf, phi_deg: float = 0.0,
                  n_phi: int = 128, n_theta: int = 256) -> LcfsGeometry:
    """Derive launch geometry from the LCFS at *phi_deg*.

    Returns the inboard/outboard major radii, an approximate axis radius
    (midpoint), and the outboard-midplane point used as a flux-surface
    reference for ``fluxsurf3d_grid`` and the Poincaré R-range.
    """
    gamma = extract_lcfs_highres(surf, n_phi=n_phi, n_theta=n_theta)
    if gamma is None:
        raise RuntimeError('could not extract LCFS for launch geometry')

    phis_deg = np.linspace(0, 360, n_phi, endpoint=False)
    i = int(np.argmin(np.abs(phis_deg - (phi_deg % 360.0))))
    R = np.hypot(gamma[i, :, 0], gamma[i, :, 1])
    Z = gamma[i, :, 2]

    R_min, R_max = float(R.min()), float(R.max())
    R_axis = 0.5 * (R_min + R_max)

    # outboard midplane: point of (near-)max R closest to Z = 0
    near_out = R > R_min + 0.85 * (R_max - R_min)
    j = np.where(near_out)[0][np.argmin(np.abs(Z[near_out]))]
    R_out, Z_mid = float(R[j]), float(Z[j])

    return LcfsGeometry(phi_deg=phi_deg, R_axis=R_axis, R_min=R_min,
                        R_max=R_max, Z_mid=Z_mid, R_out=R_out)


def lcfs_rz_closed(surf, phi_deg: float,
                   n_phi: int = 128, n_theta: int = 256
                   ) -> tuple[np.ndarray, np.ndarray] | None:
    """Return a closed ``(R, Z)`` LCFS contour [m] at *phi_deg*, or ``None``."""
    gamma = extract_lcfs_highres(surf, n_phi=n_phi, n_theta=n_theta)
    if gamma is None:
        return None
    phis_deg = np.linspace(0, 360, n_phi, endpoint=False)
    i = int(np.argmin(np.abs(phis_deg - (phi_deg % 360.0))))
    R = np.hypot(gamma[i, :, 0], gamma[i, :, 1])
    Z = gamma[i, :, 2]
    return np.append(R, R[0]), np.append(Z, Z[0])


# ──────────────────────────────────────────────────────────────────────────────
# wall surface sampling (used by the 3D strike-point-density plot)
# ──────────────────────────────────────────────────────────────────────────────
def wall_surface_xyz(
    vessel_file: str | Path,
    units: str = 'cm',
    n_phi: int = 181,
    n_theta: int = 200,
    phi_end_deg: float = 360.0,
    phi_start_deg: float = 0.0,
) -> dict[str, np.ndarray]:
    """Sample the vessel wall as a structured Cartesian surface.

    Slices the `Torosurf` wall at *n_phi* toroidal angles spanning
    ``[phi_start_deg, phi_end_deg]`` and resamples each R-Z contour to *n_theta*
    poloidal points (parametrised by poloidal angle about the slice centroid).

    Returns a dict with 2-D arrays ``X, Y, Z`` of shape ``(n_theta, n_phi)`` and
    1-D ``phi_deg`` / ``theta_deg`` axes — suitable for ``plot_surface`` and for
    binning a strike-point density onto the same (phi, theta) grid.
    """
    from moose.geometry.surfaces.torosurf import Torosurf

    vessel = Torosurf.loadtxt(str(vessel_file), units=units)
    phi_deg = np.linspace(phi_start_deg, phi_end_deg, n_phi)
    theta_deg = np.linspace(0.0, 360.0, n_theta, endpoint=False)
    theta_rad = np.radians(theta_deg)

    X = np.empty((n_theta, n_phi))
    Y = np.empty((n_theta, n_phi))
    Z = np.empty((n_theta, n_phi))

    for k, phi in enumerate(phi_deg):
        rz = rzslice_symmetric(vessel, float(phi), units='m')  # (N, 2), any phi
        cR, cZ = rz[:, 0].mean(), rz[:, 1].mean()
        ang = np.arctan2(rz[:, 1] - cZ, rz[:, 0] - cR)
        order = np.argsort(ang)
        ang_s, rz_s = ang[order], rz[order]
        # close the contour for periodic interpolation
        ang_c = np.append(ang_s, ang_s[0] + 2 * np.pi)
        R_c = np.append(rz_s[:, 0], rz_s[0, 0])
        Z_c = np.append(rz_s[:, 1], rz_s[0, 1])
        # sample at uniform poloidal angle (wrapped to the contour's angle range)
        target = ang_s[0] + (theta_rad % (2 * np.pi))
        R_i = np.interp(target, ang_c, R_c, period=2 * np.pi)
        Z_i = np.interp(target, ang_c, Z_c, period=2 * np.pi)
        phi_rad = np.radians(phi)
        X[:, k] = R_i * np.cos(phi_rad)
        Y[:, k] = R_i * np.sin(phi_rad)
        Z[:, k] = Z_i

    return {'X': X, 'Y': Y, 'Z': Z, 'phi_deg': phi_deg, 'theta_deg': theta_deg}


# ──────────────────────────────────────────────────────────────────────────────
# top-level model setup
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class FlareModel:
    """Handle on an initialised FLARE model and its source geometry."""
    design: DesignData
    nfp: int
    mgrid_file: Path
    vessel_file: Path
    vessel_units: str
    vessel_label: str
    work_dir: Path
    has_axis: bool = False
    _initialised: bool = field(default=False, repr=False)

    @property
    def surf(self):
        return self.design.surf

    @property
    def bs(self):
        return self.design.bs


def generate_or_load_mgrid(
    design: DesignData,
    vessel_file: str | Path,
    vessel_units: str,
    out_path: str | Path,
    nr: int = 128,
    nz: int = 128,
    nphi: int = 64,
    margin: float = 0.10,
) -> Path:
    """Generate (or reuse a cached) mgrid NetCDF sized to the vessel bounds."""
    rmin, rmax, zmin, zmax = mgrid_bounds_from_vessel(
        vessel_file, units=vessel_units, margin=margin)
    return generate_mgrid(
        design.bs, out_path,
        rmin=rmin, rmax=rmax, zmin=zmin, zmax=zmax,
        nfp=design.nfp, nr=nr, nz=nz, nphi=nphi, overwrite=False)


def init_flare_model(
    mgrid_file: str | Path,
    vessel_file: str | Path,
    vessel_units: str,
) -> None:
    """Initialise the FLARE model (call from the intended working directory).

    FLARE keeps global Fortran state and reads/writes cwd-relative files, so the
    caller must ``chdir`` into the run directory first (see `setup_flare_model`).
    """
    from flare import model

    boundary = {'wall': model.Torosurf(
        str(vessel_file), stellarator_symmetry=True, units=vessel_units)}
    equi3d = model.Equi3d_Mgrid(str(mgrid_file), amplitudes=np.ones(1))
    model.init(boundary, equi3d)


def compute_magnetic_axis(nfp: int, R0: float, Z0: float = 0.0,
                          Phi0: float = 0.0, nphi: int = 0) -> None:
    """Locate the magnetic axis (writes ``.equi3d`` in cwd) via equi3d_autoconf.

    Required before tasks that report ``psiN`` / poloidal angle (Poincaré maps,
    ``fluxsurf3d_grid``).  ``R0`` is a starting guess near the axis — the LCFS
    midpoint (`LcfsGeometry.R_axis`) works well.
    """
    from flare import tasks

    print(f'  Locating magnetic axis (R0={R0:.4f} m, nsym={nfp}) ...')
    tasks.equi3d_autoconf(R0=R0, Z0=Z0, Phi0=Phi0, nsym=nfp, nphi=nphi)


def setup_flare_model(
    json_path: str | Path,
    vessel: str,
    work_dir: str | Path,
    data_dir: str | Path,
    mgrid_dir: str | Path | None = None,
    nr: int = 128,
    nz: int = 128,
    nphi: int = 64,
    with_axis: bool = False,
    axis_phi_deg: float = 0.0,
) -> FlareModel:
    """Full setup: load design, resolve vessel, build mgrid, init model, axis.

    Parameters
    ----------
    json_path:
        simsopt design archive (BiotSavart + LCFS).  Required — no default.
    vessel:
        ``'json'`` to extract the design SDF, else a boundary-file stem.
    work_dir:
        Directory FLARE runs in (``chdir`` happens here; ``.equi3d`` etc. land here).
    data_dir:
        Root holding ``boundries/`` (named vessel files).
    mgrid_dir:
        Where the mgrid NetCDF is cached (default: *work_dir*).  Share this
        across steps to avoid regenerating the BiotSavart mgrid five times.
    with_axis:
        Run ``equi3d_autoconf`` after init (needed for Poincaré / fluxsurf3d).

    Returns a `FlareModel` with the model initialised and cwd set to *work_dir*.
    """
    json_path = Path(json_path)
    if not json_path.is_file():
        raise FileNotFoundError(f'design JSON not found: {json_path}')

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    mgrid_dir = Path(mgrid_dir) if mgrid_dir else work_dir
    mgrid_dir.mkdir(parents=True, exist_ok=True)

    print(f'Loading design: {json_path}')
    design = load_design(json_path)
    print(f'  nfp={design.nfp}  mpol={design.surf.mpol}  ntor={design.surf.ntor}'
          f'  vessel_sdf={type(design.vessel_sdf).__name__ if design.vessel_sdf else None}')

    vessel_file, vessel_units, vessel_label = resolve_vessel_file(
        design, vessel, data_dir, work_dir)
    print(f'  vessel: {vessel_label}  ({vessel_file})')

    mgrid_tag = f'mgrid_{vessel_label}_nr{nr}_nz{nz}_nphi{nphi}.nc'
    mgrid_file = generate_or_load_mgrid(
        design, vessel_file, vessel_units, mgrid_dir / mgrid_tag,
        nr=nr, nz=nz, nphi=nphi)

    # FLARE works in cwd
    os.chdir(work_dir)
    init_flare_model(mgrid_file, vessel_file, vessel_units)

    has_axis = False
    if with_axis:
        geom = lcfs_geometry(design.surf, phi_deg=axis_phi_deg)
        compute_magnetic_axis(design.nfp, R0=geom.R_axis)
        has_axis = True

    return FlareModel(
        design=design, nfp=design.nfp, mgrid_file=Path(mgrid_file),
        vessel_file=Path(vessel_file), vessel_units=vessel_units,
        vessel_label=vessel_label, work_dir=work_dir, has_axis=has_axis,
        _initialised=True)
