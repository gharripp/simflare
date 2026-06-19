#!/usr/bin/env python
"""Produce a geometrically + magnetically scaled copy of a simsopt design archive.

The base QA design (``orginal_designA_scaled``) is small (R~0.5 m, B0~0.0875 T). For
the reactor scaling study we want copies at reactor-relevant size and field:

  * **Geometric scale L** -- multiply every length-like Fourier coefficient of the
    plasma surface, the magnetic axis, and the coil curves by L. This is a true
    uniform scale of the whole device about the machine axis, so the major radius R
    and minor radius a both scale by L (aspect ratio A = R/a is preserved) and the
    plasma shape / vacuum rotational transform are unchanged.

  * **Field via coil currents** -- a uniform geometric scale by L with fixed currents
    changes the on-axis field by 1/L (Biot-Savart). We then multiply every coil
    current by a single factor r so the on-axis B0 hits a requested target. This is
    the "scale up via the coil currents" knob.

Because the result is a fully consistent simsopt design (surface + axis + coils +
currents all scaled together), it can be dropped straight into the existing
``workflows/hint/run_vmec_from_json.py`` finite-beta VMEC path without changes: that
script derives B0 from Biot-Savart at the axis and phiedge from ToroidalFlux through
the (scaled) boundary, both of which are now self-consistent.

NOTE on aspect ratio: independent R/a variation is *not* a uniform scale and, for a
stellarator, generally requires re-optimising the coils (as Helios did with DESC).
This script deliberately only does uniform scaling + current scaling, which keeps the
coils physical. Aspect-ratio scans are handled at the VMEC-boundary level downstream.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from simsopt._core import load as simsopt_load
from simsopt._core import save as simsopt_save

# src/ is on sys.path via the env's simsopt_playground.pth.
from preprocessing.simsopt_io import load_design, magnetic_axis_xyz


def _root_curve(curve):
    """Unwrap RotatedCurve symmetry copies to the dof-owning base curve."""
    while hasattr(curve, "curve"):
        curve = curve.curve
    return curve


def _root_current(current):
    """Unwrap ScaledCurrent wrappers to the dof-owning base Current."""
    while hasattr(current, "current_to_scale"):
        current = current.current_to_scale
    return current


def _scale_geometry(data, L: float) -> None:
    """Scale plasma surface, magnetic axis, and coil base curves by L (in place)."""
    bs_surf = data[0][0] if isinstance(data[0], (list, tuple)) else data[0]
    surf = bs_surf.surface
    bs = bs_surf.biotsavart

    # Plasma boundary surface.
    surf.local_full_x = surf.local_full_x * L

    # Magnetic-axis curve(s): nested archives keep them as a list at data[2].
    if isinstance(data[0], (list, tuple)) and len(data) > 2 and isinstance(data[2], (list, tuple)):
        for axis_curve in data[2]:
            base = _root_curve(axis_curve)
            base.local_full_x = base.local_full_x * L

    # Coil curves: scale each unique base curve exactly once (symmetry copies share it).
    seen: set[int] = set()
    for coil in bs.coils:
        base = _root_curve(coil.curve)
        if id(base) not in seen:
            seen.add(id(base))
            base.local_full_x = base.local_full_x * L


def _scale_currents(data, factor: float) -> None:
    """Multiply every coil current by ``factor`` (in place)."""
    bs_surf = data[0][0] if isinstance(data[0], (list, tuple)) else data[0]
    bs = bs_surf.biotsavart
    seen: set[int] = set()
    for coil in bs.coils:
        base = _root_current(coil.current)
        if id(base) not in seen:
            seen.add(id(base))
            base.local_full_x = base.local_full_x * factor


def _b0_on_axis(data) -> float:
    """Mean |B| on the magnetic axis (falls back to surface centroid)."""
    bs_surf = data[0][0] if isinstance(data[0], (list, tuple)) else data[0]
    bs = bs_surf.biotsavart
    surf = bs_surf.surface
    axis_xyz = magnetic_axis_xyz(data)
    if axis_xyz is None:
        axis_xyz = surf.gamma().reshape(-1, 3).mean(axis=0, keepdims=True)
    bs.set_points(np.ascontiguousarray(axis_xyz))
    return float(np.mean(bs.AbsB()))


def scale_design(
    in_json: str | Path,
    out_json: str | Path,
    L: float = 1.0,
    B0_target: float | None = None,
    current_factor: float | None = None,
) -> dict:
    """Scale a design archive and save it.

    Provide exactly one of ``B0_target`` (solve for the current factor) or
    ``current_factor`` (apply directly). If neither is given, currents are left as-is
    after the geometric scale (so B0 changes by ~1/L).

    Returns a summary dict with B0 before/after and the applied current factor.
    """
    in_json = Path(in_json)
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    data = simsopt_load(str(in_json))
    b0_base = _b0_on_axis(data)

    _scale_geometry(data, L)
    b0_after_geom = _b0_on_axis(data)

    if B0_target is not None and current_factor is not None:
        raise ValueError("Pass only one of B0_target or current_factor")
    if B0_target is not None:
        current_factor = B0_target / b0_after_geom
    if current_factor is not None:
        _scale_currents(data, current_factor)
    else:
        current_factor = 1.0

    b0_final = _b0_on_axis(data)

    # Geometry summary from the scaled surface.
    surf = (data[0][0] if isinstance(data[0], (list, tuple)) else data[0]).surface
    minor_radius = float(surf.minor_radius())
    major_radius = float(surf.major_radius())

    simsopt_save(data, str(out_json))

    summary = {
        "in_json": str(in_json),
        "out_json": str(out_json),
        "L": L,
        "B0_base": b0_base,
        "B0_after_geom": b0_after_geom,
        "B0_final": b0_final,
        "B0_target": B0_target,
        "current_factor": current_factor,
        "major_radius": major_radius,
        "minor_radius": minor_radius,
        "aspect_ratio": major_radius / minor_radius if minor_radius else float("nan"),
    }
    return summary


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("json", help="Input simsopt design JSON")
    p.add_argument("out", help="Output (scaled) simsopt design JSON")
    p.add_argument("--scale", "-L", type=float, default=1.0, help="Geometric scale factor L")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--b0-target", type=float, default=None, help="Target on-axis |B| [T]")
    g.add_argument("--current-factor", type=float, default=None, help="Direct current multiplier")
    return p


def main() -> None:
    args = parser().parse_args()
    summary = scale_design(
        args.json, args.out, L=args.scale,
        B0_target=args.b0_target, current_factor=args.current_factor,
    )
    print(f"Input : {summary['in_json']}")
    print(f"Output: {summary['out_json']}")
    print(f"L = {summary['L']:g}")
    print(f"B0: base={summary['B0_base']:.6e} T  after-geom={summary['B0_after_geom']:.6e} T  "
          f"final={summary['B0_final']:.6e} T")
    print(f"current_factor = {summary['current_factor']:.6e}")
    print(f"R = {summary['major_radius']:.4f} m  a = {summary['minor_radius']:.4f} m  "
          f"A = {summary['aspect_ratio']:.3f}")


if __name__ == "__main__":
    main()
