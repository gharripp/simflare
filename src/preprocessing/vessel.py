"""Shared vessel SDF helpers used by connection_length and heat_flux pipelines."""

from __future__ import annotations

import numpy as np
import matplotlib as mpl

# All vessel SDF class names that may appear in a simsopt archive.
# VariableOrigamiTorusSDF appears only in origami-optimised designs.
_SDF_CLASSES = frozenset({
    'PillPipeSDF',
    'RennaissanceSDF',
    'TorusSDF',
    'VariableOrigamiTorusSDF',
})


def find_vessel_sdf(data: list):
    """Return the first vessel SDF object in loaded simsopt data, or None."""
    for item in data:
        if not isinstance(item, (list, tuple)):
            item = [item]
        for obj in item:
            if type(obj).__name__ in _SDF_CLASSES:
                return obj
    return None


def sdf_bounds(sdf) -> tuple[float, float, float, int]:
    """Return (R_min, R_max, Z_max, nfp) for a vessel SDF object.

    nfp here is the toroidal symmetry of the vessel shape (not the plasma nfp):
      PillPipeSDF / RennaissanceSDF / VariableOrigamiTorusSDF: 2
      TorusSDF: 1
    """
    cls = type(sdf).__name__
    pad = 0.05
    if cls == 'PillPipeSDF':
        bx, by, r, rr = sdf.local_full_x
        R_max = np.sqrt((bx + rr + pad)**2 + (by + rr + pad)**2)
        return 0.001, R_max, rr + pad * 2, 2
    elif cls == 'RennaissanceSDF':
        d1, d2, rr = sdf.local_full_x
        d = max(d1, d2)
        R_max = np.sqrt(2) * (d + rr + pad)
        return 0.001, R_max, rr + pad * 2, 2
    elif cls == 'TorusSDF':
        r, R = sdf.local_full_x
        return max(0.001, R - r - pad), R + r + pad, r + pad * 2, 1
    elif cls == 'VariableOrigamiTorusSDF':
        # VariableOrigamiTorusSDF stores (major_radius, minor_radius, ...)
        # Use a conservative bounding box derived from the SDF's own to_vtk domain.
        R_vals = getattr(sdf, 'R', None) or getattr(sdf, 'major_radius', None)
        r_vals = getattr(sdf, 'r', None) or getattr(sdf, 'minor_radius', None)
        if R_vals is None or r_vals is None:
            x = sdf.local_full_x
            R_vals, r_vals = float(x[0]), float(x[1])
        R_max = float(R_vals) + float(r_vals) + pad
        return max(0.001, float(R_vals) - float(r_vals) - pad), R_max, float(r_vals) + pad * 2, 2
    raise RuntimeError(f'Unknown vessel SDF class: {cls}')


def sdf_rzcontour(sdf, phi_deg: float, grid_res: int = 512) -> np.ndarray:
    """Return (N, 2) R, Z [m] vessel contour at phi_deg from any vessel SDF.

    Uses a marching-squares contour on a R-Z grid at the specified toroidal angle.
    """
    R_min, R_max, Z_max, _ = sdf_bounds(sdf)
    phi_rad = np.radians(phi_deg)
    R_g = np.linspace(R_min, R_max, grid_res).astype(np.float32)
    Z_g = np.linspace(-Z_max, Z_max, grid_res).astype(np.float32)
    RR, ZZ = np.meshgrid(R_g, Z_g)
    XX = (RR * np.cos(phi_rad)).astype(np.float32)
    YY = (RR * np.sin(phi_rad)).astype(np.float32)
    sdf_vals = sdf.eval(XX, YY, ZZ)
    fig_c = mpl.figure.Figure()
    cs = fig_c.add_subplot(111).contour(R_g, Z_g, sdf_vals, levels=[0.0])
    segs = cs.allsegs[0]
    if not segs:
        raise RuntimeError(
            f'{type(sdf).__name__}: no vessel contour at phi={phi_deg:.2f}°')
    return max(segs, key=len)  # (N, 2) R, Z in metres


def mgrid_domain_from_vessel(contour: np.ndarray, margin: float = 0.10
                              ) -> tuple[float, float, float, float]:
    """Return (rmin, rmax, zmin, zmax) [m] for mgrid generation from a R-Z contour.

    The contour is typically the phi=0 slice, giving the tightest valid box
    across all toroidal angles.
    """
    Rlo, Rhi = contour[:, 0].min(), contour[:, 0].max()
    Zlo, Zhi = contour[:, 1].min(), contour[:, 1].max()
    dr = (Rhi - Rlo) * margin
    dz = (Zhi - Zlo) * margin
    return Rlo - dr, Rhi + dr, Zlo - dz, Zhi + dz
