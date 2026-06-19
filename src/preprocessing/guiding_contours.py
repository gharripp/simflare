"""
Guiding-contour utilities for the EMC3-EIRENE *structured* magnetic mesh.

FLARE's structured (generic-layout) base mesh is built by interpolating between an
inner simulation boundary and a stack of *guiding contours* going outward (see the
FLARE tutorial, "Step 2: 2D base mesh (stellarators)").  The inner boundary and the
guiding contours are plain closed R/Z curves read by FLARE's ``loadtxt_curve``:

  - ``load_inner_boundary`` (ext/flare/.../mmesh/inner_boundary.f90) simply *reads*
    ``1st_inner_boundary0.dat`` / ``2nd_inner_boundary0.dat`` — it does **not** run the
    Poincaré→B-spline fit itself (that is a separate task that merely *writes* those
    files, and is exactly the step that fails on chaotic configurations).
  - ``generate_generic_base_mesh`` (ext/flare/.../mmesh/base/generator.f90) reads the
    comma-separated ``guiding_contour`` list as additional closed curves.

So we can bypass the fragile Poincaré fit entirely: write the inner-boundary and
guiding-contour ``.dat`` files directly from robust flux-surface contours (HINT-derived
for chaotic configs; see :mod:`preprocessing.hint_flux`), then run only the
``base_mesh`` + ``flux_tubes`` mesh tasks.

File-format facts (verified against the moose source):
  * ``loadtxt_curve("file")`` / ``"file:units"`` — units default to **metres**.
  * With no ``TYPE=`` header the file is read as a plain 2-column ``R Z`` polygon and
    linearly interpolated into a curve.
  * A polygon ``is_closed`` iff the **first point equals the last** (``fsal``), so every
    contour we write repeats its first point at the end.

All R/Z arrays in this module are in **metres** unless stated otherwise.
"""

from __future__ import annotations

import os
from typing import Sequence

import numpy as np

__all__ = [
    "order_contour",
    "write_curve_dat",
    "write_inner_boundaries",
    "write_guiding_contours",
    "nested_lcfs_contours",
    "read_hmag_plot",
    "INNER1_NAME",
    "INNER2_NAME",
]

# FLARE's hard-coded inner-boundary filenames for block 0 (nr_perturbed = 2).
# See inner_boundary_filename(): "<ordinal(ir+1)>_inner_boundary<iblock>.dat".
INNER1_NAME = "1st_inner_boundary0.dat"
INNER2_NAME = "2nd_inner_boundary0.dat"

_ORDINALS = ["1st", "2nd", "3rd"] + [f"{i}th" for i in range(4, 130)]


def _inner_boundary_names(block_idx: int) -> tuple[str, str]:
    return (f"{_ORDINALS[0]}_inner_boundary{block_idx}.dat",
            f"{_ORDINALS[1]}_inner_boundary{block_idx}.dat")


# ──────────────────────────────────────────────────────────────────────────────
# contour conditioning
# ──────────────────────────────────────────────────────────────────────────────
def _resample_ordered(R: np.ndarray, Z: np.ndarray, n: int
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Resample an already-ordered open contour to *n* points evenly in arclength."""
    s = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(R), np.diff(Z)))))
    s_ext = np.concatenate((s, [s[-1] + np.hypot(R[0] - R[-1], Z[0] - Z[-1])]))
    R_ext = np.concatenate((R, [R[0]]))
    Z_ext = np.concatenate((Z, [Z[0]]))
    s_new = np.linspace(0.0, s_ext[-1], n, endpoint=False)
    return np.interp(s_new, s_ext, R_ext), np.interp(s_new, s_ext, Z_ext)


def order_contour(R: np.ndarray, Z: np.ndarray,
                  n_resample: int | None = None,
                  ordered: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Return a clean, **closed** contour.

    With ``ordered=False`` (default) the points are sorted by poloidal angle about the
    centroid — use this only for *unordered* point sets that are star-convex about
    their centroid (e.g. a single flux surface's Poincaré punctures).  **Warning:**
    centroid-angle sorting scrambles strongly non-convex (bean/triangular) stellarator
    cross-sections.

    With ``ordered=True`` the input is assumed to already trace the contour in poloidal
    order (e.g. an LCFS from ``lcfs_rz_closed`` or a scaled copy of it); only
    deduplication, optional arclength resampling, and closure are applied — the point
    order is preserved.  This is the correct mode for nested flux-surface contours.

    If *n_resample* is given the contour is resampled to that many points (evenly in
    arclength when ordered, else evenly in centroid angle), which keeps the inner
    boundary and guiding contours parametrisation-aligned for
    ``qmesh_generator = "INTERPOLATE"``.
    """
    R = np.asarray(R, dtype=float).ravel()
    Z = np.asarray(Z, dtype=float).ravel()
    if R.size != Z.size or R.size < 4:
        raise ValueError(f"contour needs >=4 (R,Z) points, got {R.size}")

    # drop an existing closing duplicate
    if np.hypot(R[0] - R[-1], Z[0] - Z[-1]) < 1e-12:
        R, Z = R[:-1], Z[:-1]

    if ordered:
        # remove consecutive duplicates, preserve traversal order
        keep = np.concatenate(([True], np.hypot(np.diff(R), np.diff(Z)) > 1e-9))
        R, Z = R[keep], Z[keep]
        if n_resample is not None and n_resample >= 4:
            R, Z = _resample_ordered(R, Z, n_resample)
        return np.append(R, R[0]), np.append(Z, Z[0])

    # unordered: sort by centroid poloidal angle (star-convex assumption)
    R0, Z0 = R.mean(), Z.mean()
    theta = np.arctan2(Z - Z0, R - R0)
    order = np.argsort(theta)
    R, Z, theta = R[order], Z[order], theta[order]
    keep = np.concatenate(([True], np.hypot(np.diff(R), np.diff(Z)) > 1e-9))
    R, Z, theta = R[keep], Z[keep], theta[keep]
    if n_resample is not None and n_resample >= 4:
        th_ext = np.concatenate((theta, [theta[0] + 2 * np.pi]))
        R_ext = np.concatenate((R, [R[0]]))
        Z_ext = np.concatenate((Z, [Z[0]]))
        th_new = theta[0] + np.linspace(0.0, 2 * np.pi, n_resample, endpoint=False)
        R = np.interp(th_new, th_ext, R_ext)
        Z = np.interp(th_new, th_ext, Z_ext)
    return np.append(R, R[0]), np.append(Z, Z[0])


# ──────────────────────────────────────────────────────────────────────────────
# writers
# ──────────────────────────────────────────────────────────────────────────────
def write_curve_dat(path: str, R: np.ndarray, Z: np.ndarray) -> str:
    """Write a closed 2-column ``R Z`` curve file (metres) for FLARE ``loadtxt_curve``."""
    R = np.asarray(R, dtype=float).ravel()
    Z = np.asarray(Z, dtype=float).ravel()
    if np.hypot(R[0] - R[-1], Z[0] - Z[-1]) > 1e-12:        # ensure closed
        R, Z = np.append(R, R[0]), np.append(Z, Z[0])
    with open(path, "w") as f:
        for r, z in zip(R, Z):
            f.write(f"{r:18.10e} {z:18.10e}\n")
    return path


def write_inner_boundaries(geo_dir: str,
                           inner1: tuple[np.ndarray, np.ndarray],
                           inner2: tuple[np.ndarray, np.ndarray],
                           block_idx: int = 0) -> tuple[str, str]:
    """Write the two inner-boundary curves FLARE's ``load_inner_boundary`` expects.

    *inner1* is the innermost (1st) boundary, *inner2* the next one out (2nd).
    *block_idx* selects the FLARE block (0-indexed); filenames follow FLARE's
    ``inner_boundary_filename()`` pattern: ``<ordinal>_inner_boundary<iblock>.dat``.
    """
    n1, n2 = _inner_boundary_names(block_idx)
    p1 = write_curve_dat(os.path.join(geo_dir, n1), *inner1)
    p2 = write_curve_dat(os.path.join(geo_dir, n2), *inner2)
    return p1, p2


def write_guiding_contours(geo_dir: str,
                           contours: Sequence[tuple[np.ndarray, np.ndarray]],
                           prefix: str = "gc") -> str:
    """Write ``{prefix}1.dat … {prefix}N.dat`` and return the namelist list string.

    The returned string is suitable for ``guiding_contour = "<...>"`` in
    ``&MmeshParameters`` (filenames relative to *geo_dir*, which FLARE runs in).
    The outermost contour is the outer simulation boundary.

    *prefix* defaults to ``"gc"`` (backward-compatible single-block filenames
    ``gc1.dat``, ``gc2.dat`` …).  For multi-block meshes, pass e.g.
    ``prefix="gc_blk3_"`` to write ``gc_blk3_1.dat``, ``gc_blk3_2.dat`` …
    """
    if len(contours) < 1:
        raise ValueError("need at least one guiding contour (the outer boundary)")
    names = []
    for i, (R, Z) in enumerate(contours, start=1):
        name = f"{prefix}{i}.dat"
        write_curve_dat(os.path.join(geo_dir, name), R, Z)
        names.append(name)
    return ", ".join(names)


# ──────────────────────────────────────────────────────────────────────────────
# contour SOURCES
# ──────────────────────────────────────────────────────────────────────────────
def polygon_centroid(R: np.ndarray, Z: np.ndarray) -> tuple[float, float]:
    """Area (geometric) centroid of a simple closed R/Z polygon.

    Robust for non-convex stellarator cross-sections (the arithmetic mean of the
    vertices can fall outside the shape, whereas the area centroid lies inside for the
    star-shaped LCFS cross-sections we deal with).
    """
    R = np.asarray(R, float).ravel()
    Z = np.asarray(Z, float).ravel()
    if np.hypot(R[0] - R[-1], Z[0] - Z[-1]) < 1e-12:        # drop closing dup
        R, Z = R[:-1], Z[:-1]
    cross = R * np.roll(Z, -1) - np.roll(R, -1) * Z
    A = 0.5 * cross.sum()
    cx = ((R + np.roll(R, -1)) * cross).sum() / (6.0 * A)
    cy = ((Z + np.roll(Z, -1)) * cross).sum() / (6.0 * A)
    return float(cx), float(cy)


def nested_lcfs_contours(R_lcfs: np.ndarray, Z_lcfs: np.ndarray,
                         fractions: Sequence[float],
                         center: tuple[float, float] | None = None,
                         n_resample: int = 256
                         ) -> list[tuple[np.ndarray, np.ndarray]]:
    """Nested closed contours by homothetic scaling of the LCFS about an interior point.

    ``fractions`` are radial scale factors in (0, 1] relative to the LCFS, ordered
    innermost→outermost (e.g. ``[0.55, 0.62, 0.75, 0.88, 1.0]``).  The homothety
    *center* must lie **inside** the cross-section, otherwise the scaled copies
    intersect; if not given it defaults to the LCFS polygon area centroid (the φ=0
    magnetic axis is *not* a safe center — at off-axis φ-planes a stellarator
    cross-section is shifted and the axis point can fall outside it).

    This is a robust, *vacuum-flux-free* contour source used to validate the
    structured-mesh + plotting chain independently of HINT, and as a fallback when
    HINT is unavailable.  For chaotic configurations prefer the HINT-derived contours
    (:mod:`preprocessing.hint_flux`).
    """
    R_lcfs = np.asarray(R_lcfs, float).ravel()
    Z_lcfs = np.asarray(Z_lcfs, float).ravel()
    cx, cy = center if center is not None else polygon_centroid(R_lcfs, Z_lcfs)
    out = []
    for fr in fractions:
        R = cx + fr * (R_lcfs - cx)
        Z = cy + fr * (Z_lcfs - cy)
        # LCFS is already poloidally ordered → preserve order (do NOT centroid-sort,
        # which would scramble a non-convex stellarator cross-section).
        out.append(order_contour(R, Z, n_resample=n_resample, ordered=True))
    return out


def read_hmag_plot(path: str) -> list[np.ndarray]:
    """Read an HMAG Poincaré ``.plot`` file → list of ``(N,2)`` R/Z point arrays.

    HMAG writes one block of ``R Z`` hit points per started field line, blocks
    separated by blank line(s); a leading ``#``/``!`` comment line is ignored.  Each
    returned array is the set of puncture points for one flux surface at this φ-plane
    (caller orders them into a closed contour via :func:`order_contour`).

    NOTE: the exact HMAG column layout is design/run dependent — this best-effort
    parser takes the first two numeric columns of each row.  Validate against a real
    HMAG ``.plot`` before relying on it (see plan: HINT smoke-test milestone).
    """
    surfaces: list[list[tuple[float, float]]] = []
    cur: list[tuple[float, float]] = []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s:
                if cur:
                    surfaces.append(cur)
                    cur = []
                continue
            if s[0] in "#!":
                continue
            toks = s.split()
            try:
                r, z = float(toks[0]), float(toks[1])
            except (ValueError, IndexError):
                continue
            cur.append((r, z))
    if cur:
        surfaces.append(cur)
    return [np.asarray(s, float) for s in surfaces if len(s) >= 4]
