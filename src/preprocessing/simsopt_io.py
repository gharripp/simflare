"""Load simsopt archive JSON files into structured objects."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class DesignData:
    """Structured container for a loaded simsopt design archive."""
    bs: Any           # BiotSavart
    surf: Any         # BoozerSurface.surface (SurfaceXYZTensorFourier)
    nfp: int
    vessel_sdf: Any   # PillPipeSDF / RennaissanceSDF / TorusSDF / VariableOrigamiTorusSDF, or None
    xpoints: list     # list of PeriodicFieldLine objects found in archive
    raw: list         # full loaded data list from simsopt_load


def load_design(path: str | Path) -> DesignData:
    """Load a simsopt archive JSON and return a DesignData.

    Handles both old flat format (data[0] is BoozerSurface) and new nested
    format (data[0][0] is BoozerSurface) transparently.
    """
    from simsopt._core import load as simsopt_load
    from .vessel import find_vessel_sdf

    path = Path(path)
    data = simsopt_load(str(path))

    bs_surf = data[0][0] if isinstance(data[0], (list, tuple)) else data[0]
    bs   = bs_surf.biotsavart
    surf = bs_surf.surface
    nfp  = surf.nfp

    xpoints = _find_xpoints(data)
    sdf     = find_vessel_sdf(data)

    return DesignData(bs=bs, surf=surf, nfp=nfp, vessel_sdf=sdf, xpoints=xpoints, raw=data)


def magnetic_axis_xyz(data: list) -> np.ndarray | None:
    """Return the magnetic-axis (N, 3) XYZ [m] points from loaded simsopt data.

    Handles both archive layouts:
      - nested (designA): axis curves are a list at ``data[2]`` (CurveRZFourier);
        the first one is used.
      - flat (star_flake): the axis is the first top-level Curve after the
        BoozerSurface (e.g. CurveXYZFourierSymmetries).
    A curve may expose its geometry directly (``.gamma()``) or via a wrapped
    ``.curve`` (e.g. PeriodicFieldLine). Returns None if no axis is found.
    """
    def _gamma(obj):
        if hasattr(obj, "gamma"):
            return obj.gamma()
        if hasattr(obj, "curve") and hasattr(obj.curve, "gamma"):
            return obj.curve.gamma()
        return None

    # Nested layout: dedicated axis list at index 2.
    if isinstance(data[0], (list, tuple)):
        if len(data) > 2 and isinstance(data[2], (list, tuple)) and data[2]:
            g = _gamma(data[2][0])
            if g is not None:
                return g
        return None

    # Flat layout: first curve-like object after the BoozerSurface at data[0].
    for obj in data[1:]:
        g = _gamma(obj)
        if g is not None:
            return g
    return None


def count_coils(bs) -> int:
    """Recursively count coils in a BiotSavart field."""
    if hasattr(bs, 'coils'):
        return len(bs.coils)
    return sum(count_coils(bf) for bf in getattr(bs, 'Bfields', []))


def extract_lcfs_highres(surf, n_phi: int = 128, n_theta: int = 256) -> np.ndarray | None:
    """Return (n_phi, n_theta, 3) XYZ [m] LCFS gamma array at high resolution.

    Returns None if extraction fails.
    """
    try:
        from simsopt.geo import SurfaceXYZTensorFourier
        surf_hi = SurfaceXYZTensorFourier(
            mpol=surf.mpol, ntor=surf.ntor, nfp=surf.nfp, stellsym=surf.stellsym,
            quadpoints_phi=np.linspace(0, 1, n_phi, endpoint=False),
            quadpoints_theta=np.linspace(0, 1, n_theta, endpoint=False),
        )
        surf_hi.x = surf.x.copy()
        return surf_hi.gamma()   # (n_phi, n_theta, 3)
    except Exception as e:
        print(f'  Warning: could not extract high-res LCFS ({e})')
        return None


def xpoint_rz_at_phi(curve, phi_rad: float) -> tuple[float, float]:
    """Return (R, Z) [m] of a PeriodicFieldLine curve at a given toroidal angle."""
    gamma = curve.gamma()
    phi_c = np.unwrap(np.arctan2(gamma[:, 1], gamma[:, 0]))
    R_c   = np.sqrt(gamma[:, 0]**2 + gamma[:, 1]**2)
    Z_c   = gamma[:, 2]
    phi_span   = phi_c[-1] - phi_c[0]
    phi_target = phi_c[0] + (phi_rad - phi_c[0]) % phi_span
    idx = int(np.argmin(np.abs(phi_c - phi_target)))
    return float(R_c[idx]), float(Z_c[idx])


def _find_xpoints(data: list) -> list:
    xpoints = []
    for item in data:
        if not isinstance(item, (list, tuple)):
            item = [item]
        for obj in item:
            if type(obj).__name__ == 'PeriodicFieldLine':
                xpoints.append(obj)
    return xpoints
