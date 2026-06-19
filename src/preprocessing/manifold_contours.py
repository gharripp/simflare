"""
Manifold-derived guiding contours for the EMC3-EIRENE structured magnetic mesh.

Derives four guiding contours from Poincaré and manifold data produced by
manifolds_src.py:
  - gc1 … gc_{n_inner}: intermediate flux-surface contours (nested closed orbits
    between the inner simulation boundary and the last closed orbit)
  - gc_{n_inner+1}: manifold envelope (encloses all manifold-leg Poincaré
    punctures — analogous to the separatrix guiding contour in tokamak divertor meshes)
  - gc_{n_inner+2}: mid-SOL contour (equidistant between the envelope and vessel)

Handles both the old flat run-dir layout (jellyfish: all files in root) and the new
ManifoldPaths grouped layout (poincare/, cross_sections/, meta/ subdirs).
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import ConvexHull

from preprocessing.guiding_contours import (
    order_contour,
    polygon_centroid,
    nested_lcfs_contours,
)


# ──────────────────────────────────────────────────────────────────────────────
# Layout helpers
# ──────────────────────────────────────────────────────────────────────────────

def _is_new_layout(run_dir: Path) -> bool:
    """True if run_dir uses the ManifoldPaths grouped layout (poincare/ subdir)."""
    return (run_dir / 'poincare').is_dir()


def _interior_path(run_dir: Path, phi_idx: int, new: bool) -> Path:
    sub = run_dir / 'poincare' if new else run_dir
    return sub / f'poincare_interior_{phi_idx}.txt'


def _manifold_path(run_dir: Path, xp: str, phi_idx: int, k: int, new: bool) -> Path:
    sub = run_dir / 'poincare' if new else run_dir
    return sub / f'poincare_{xp}_{phi_idx}_{k}.txt'


def _surface_cross_path(run_dir: Path, phi_idx: int, new: bool) -> Path:
    sub = run_dir / 'cross_sections' if new else run_dir
    return sub / f'surface_cross_{phi_idx}.txt'


def _vessel_cross_path(run_dir: Path, phi_idx: int, new: bool) -> Path:
    sub = run_dir / 'cross_sections' if new else run_dir
    return sub / f'vessel_cross_{phi_idx}.txt'


def _n_legs(run_dir: Path, new: bool) -> int:
    """Number of manifold legs per X-point from legs.txt (default 2)."""
    p = (run_dir / 'meta' / 'legs.txt') if new else (run_dir / 'legs.txt')
    if not p.exists():
        return 2
    n = sum(1 for ln in open(p) if ln.strip() and not ln.startswith('#'))
    return max(n, 1)


def _fixed_points_path(run_dir: Path, phi_idx: int, new: bool) -> Path:
    sub = run_dir / 'fixed_points' if new else run_dir
    return sub / f'fixed_points_{phi_idx}.txt'


# ──────────────────────────────────────────────────────────────────────────────
# Data loaders
# ──────────────────────────────────────────────────────────────────────────────

def _load_interior(run_dir: Path, phi_idx: int, new: bool) -> np.ndarray:
    """Load interior Poincaré file → (N, 3) array [seed_id, R, Z].

    File format (4 columns, comma-separated, no header):
        seed_id,  x_cart,  y_cart,  z_cart   (metres)
    R = sqrt(x² + y²), Z = z.
    """
    p = _interior_path(run_dir, phi_idx, new)
    data = np.loadtxt(p, delimiter=',')
    if data.ndim == 1:
        data = data[None, :]
    R = np.sqrt(data[:, 1] ** 2 + data[:, 2] ** 2)
    Z = data[:, 3]
    return np.column_stack((data[:, 0], R, Z))


def _load_manifold_legs(run_dir: Path, phi_idx: int, new: bool, n_legs: int
                        ) -> np.ndarray:
    """Load all manifold-leg files at phi_idx → (M, 2) array [R, Z].

    File format (5 columns, comma-separated, no header):
        seed_id,  s,  x_cart,  y_cart,  z_cart   (metres)
    Combines top and bot X-point legs for all k.
    """
    blocks: list[np.ndarray] = []
    for xp in ('top', 'bot'):
        for k in range(n_legs):
            p = _manifold_path(run_dir, xp, phi_idx, k, new)
            if not p.exists():
                continue
            data = np.loadtxt(p, delimiter=',')
            if data.size == 0:
                continue
            if data.ndim == 1:
                data = data[None, :]
            R = np.sqrt(data[:, 2] ** 2 + data[:, 3] ** 2)
            Z = data[:, 4]
            blocks.append(np.column_stack((R, Z)))
    return np.vstack(blocks) if blocks else np.zeros((0, 2))


def _load_fixed_points(run_dir: Path, phi_idx: int, new: bool
                       ) -> list[tuple[float, float]]:
    """Load X-point locations from fixed_points_{phi_idx}.txt.

    File format: one header line, then row0=axis, row1=xpoint_top, row2=xpoint_bot
    (two comma-separated floats per row: R, Z).

    Returns list of (R, Z) X-point tuples, deduplicated (e.g. stellsym Z≈0 → one point).
    Returns [] if the file is not found.
    """
    p = _fixed_points_path(run_dir, phi_idx, new)
    if not p.exists():
        return []
    try:
        data = np.loadtxt(p, delimiter=',', comments='R')  # skip "R,Z ..." header
        if data.ndim == 1:
            data = data[None, :]
        xpts: list[tuple[float, float]] = []
        for row in data[1:]:   # row 0 = magnetic axis; rows 1,2 = X-points
            R, Z = float(row[0]), float(row[1])
            if not any(abs(R - Rx) < 1e-6 and abs(Z - Zx) < 1e-6 for Rx, Zx in xpts):
                xpts.append((R, Z))
        return xpts
    except Exception:
        return []


def _load_surface_cross(run_dir: Path, phi_idx: int, new: bool) -> np.ndarray:
    """Load optimization-surface cross-section → (K, 2) [R, Z], or empty array."""
    p = _surface_cross_path(run_dir, phi_idx, new)
    if not p.exists():
        return np.zeros((0, 2))
    data = np.loadtxt(p, delimiter=',')
    if data.ndim == 1:
        data = data[None, :]
    return data


def _load_vessel_cross(run_dir: Path, phi_idx: int, new: bool) -> np.ndarray:
    """Load vessel cross-section → (K, 2) [R, Z], NaN rows stripped."""
    p = _vessel_cross_path(run_dir, phi_idx, new)
    rows: list[tuple[float, float]] = []
    with open(p) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith('#') or s.lower().startswith('r'):
                continue
            try:
                parts = s.split(',')
                r, z = float(parts[0]), float(parts[1])
                if np.isfinite(r) and np.isfinite(z):
                    rows.append((r, z))
            except (ValueError, IndexError):
                continue
    return np.array(rows, dtype=float) if rows else np.zeros((0, 2))


# ──────────────────────────────────────────────────────────────────────────────
# Geometry helpers
# ──────────────────────────────────────────────────────────────────────────────

def zsym_contour(R: np.ndarray, Z: np.ndarray, n_points: int
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Force Z=0 up/down symmetry on a closed contour.

    Evaluates the contour in centroid-polar coords (centroid forced to Z=0),
    averages each angular sample with its Z-mirror, and returns a new closed
    contour of length n_points+1.

    For thetas = linspace(-pi, pi, n, endpoint=False), the Z-mirror of index i
    is index (n-i) % n, so r_mirror = np.roll(r[::-1], 1).
    """
    cR = float(np.mean(R))
    thetas = np.linspace(-np.pi, np.pi, n_points, endpoint=False)
    r_vals = _radii_at_angles(R, Z, cR, 0.0, thetas)
    r_sym = (r_vals + np.roll(r_vals[::-1], 1)) / 2.0
    R_out = np.append(cR + r_sym * np.cos(thetas), cR + r_sym[0] * np.cos(thetas[0]))
    Z_out = np.append(r_sym * np.sin(thetas), r_sym[0] * np.sin(thetas[0]))
    return R_out, Z_out


def _radii_at_angles(R: np.ndarray, Z: np.ndarray,
                     cR: float, cZ: float,
                     thetas: np.ndarray) -> np.ndarray:
    """Radial distance of a closed contour from centroid (cR, cZ) at each angle in *thetas*.

    Handles the periodic wrap-around by tiling over three periods.
    """
    # drop closing duplicate if present
    if R.size > 1 and np.hypot(R[0] - R[-1], Z[0] - Z[-1]) < 1e-12:
        R, Z = R[:-1], Z[:-1]
    r = np.sqrt((R - cR) ** 2 + (Z - cZ) ** 2)
    theta = np.arctan2(Z - cZ, R - cR)
    order = np.argsort(theta)
    r, theta = r[order], theta[order]
    # tile 3× for wrapping
    r_ext = np.tile(r, 3)
    theta_ext = np.concatenate([theta - 2 * np.pi, theta, theta + 2 * np.pi])
    return np.interp(thetas, theta_ext, r_ext)


# ──────────────────────────────────────────────────────────────────────────────
# Public functions
# ──────────────────────────────────────────────────────────────────────────────

def load_manifold_phis(run_dir: str | Path) -> np.ndarray:
    """Return phi-plane angles [degrees] from *run_dir*/meta/phis.txt.

    Values in phis.txt are stored as fractions of a full turn (0–1); this
    function converts them to degrees.  Returns an empty array if the file is
    not found (old flat layout or data not yet computed).
    """
    run_dir = Path(run_dir)
    new = _is_new_layout(run_dir)
    phis_file = (run_dir / 'meta' / 'phis.txt') if new else (run_dir / 'phis.txt')
    if not phis_file.exists():
        return np.array([])
    return np.loadtxt(phis_file) * 360.0


def load_manifold_poincare(run_dir: str | Path,
                            phi_idx: int = 0
                            ) -> tuple[np.ndarray, np.ndarray]:
    """Load interior and manifold-leg Poincaré data at *phi_idx*.

    Returns:
        interior_RZ : (N, 2) [R, Z] of all interior Poincaré punctures
        leg_RZ      : (M, 2) [R, Z] of all manifold-leg punctures (top+bot, all k)
    """
    run_dir = Path(run_dir)
    new = _is_new_layout(run_dir)
    interior = _load_interior(run_dir, phi_idx, new)
    leg_RZ = _load_manifold_legs(run_dir, phi_idx, new, _n_legs(run_dir, new))
    return interior[:, 1:], leg_RZ


def extract_flux_surface_contours(interior_with_ids: np.ndarray,
                                   n_surfaces: int = 2,
                                   n_points: int = 181,
                                   min_r_mean: float = 0.0,
                                   ) -> tuple[list[tuple[np.ndarray, np.ndarray]],
                                              tuple[np.ndarray, np.ndarray]]:
    """Extract *n_surfaces* nested closed-orbit contours from interior Poincaré hits.

    Groups punctures by seed_id; orders groups by mean radial distance from the
    point cloud centroid (innermost first); picks *n_surfaces* evenly-spaced groups
    and sorts each into a closed contour via centroid-angle ordering.

    Args:
        interior_with_ids: (N, 3) array [seed_id, R, Z]
        n_surfaces: number of contours to extract
        n_points: resampling resolution (must be ≥ 4)

    Returns:
        (contours, lcfs_RZ) where *contours* is a list of n_surfaces (R, Z) tuples
        ordered innermost→outermost, and *lcfs_RZ* is the outermost surface.
    """
    ids = interior_with_ids[:, 0]
    unique_ids = np.unique(ids)

    cR = interior_with_ids[:, 1].mean()
    cZ = interior_with_ids[:, 2].mean()

    groups: list[tuple[float, np.ndarray, np.ndarray]] = []
    for sid in unique_ids:
        mask = ids == sid
        R_g = interior_with_ids[mask, 1]
        Z_g = interior_with_ids[mask, 2]
        if R_g.size < 4:
            continue
        r_mean = np.sqrt((R_g - cR) ** 2 + (Z_g - cZ) ** 2).mean()
        groups.append((r_mean, R_g, Z_g))

    if not groups:
        raise ValueError(
            'Insufficient interior Poincaré data: need at least one seed with ≥4 hits')

    groups.sort(key=lambda x: x[0])  # innermost first
    n_grp = len(groups)

    # Filter out groups that are smaller than the optimization surface so that
    # gc1 is guaranteed to lie outside it.  Then pick n_surfaces evenly-spaced
    # from the eligible groups, stopping at 90% to avoid crowding gc_{n+1}.
    eligible = [g for g in groups if g[0] > min_r_mean]
    if len(eligible) < n_surfaces:
        eligible = groups  # fallback: use all groups if filter is too aggressive
    n_elig = len(eligible)
    if n_surfaces >= n_elig:
        selected = eligible
    else:
        end = max(n_surfaces - 1, int(0.90 * n_elig))
        indices = np.unique(
            np.round(np.linspace(0, end, n_surfaces)).astype(int))
        selected = [eligible[i] for i in indices]

    contours: list[tuple[np.ndarray, np.ndarray]] = []
    for _, R_g, Z_g in selected:
        R_c, Z_c = order_contour(R_g, Z_g, n_resample=n_points, ordered=False)
        contours.append((R_c, Z_c))

    return contours, contours[-1]


def build_manifold_envelope(interior_RZ: np.ndarray,
                             leg_RZ: np.ndarray,
                             lcfs_RZ: tuple[np.ndarray, np.ndarray],
                             n_points: int = 181,
                             smooth_sigma_deg: float = 2.0,
                             *,
                             xpoints_RZ: list[tuple[float, float]] | None = None,
                             xp_reach: float = 1.5,
                             ) -> tuple[np.ndarray, np.ndarray]:
    """Build a separatrix-like closed contour from the LCFS, X-points, and manifold legs.

    When *xpoints_RZ* is provided (a list of (R,Z) X-point locations), only the
    manifold-leg punctures within *xp_reach* × r_lcfs_mean of any X-point are used.
    This gives a contour that follows the LCFS on the "closed field line" side and
    extends toward the X-point(s) with the initial separatrix-arm structure — analogous
    to how a tokamak separatrix passes through the X-point and into the divertor legs.

    The X-point positions are included explicitly in the point cloud so the contour
    always extends at least to them.

    When *xpoints_RZ* is None or empty, all leg punctures are used (old behaviour —
    convex hull of LCFS + full leg cloud).

    If *leg_RZ* is empty the LCFS is returned unchanged.
    """
    cR, cZ = polygon_centroid(*lcfs_RZ)
    R_lc, Z_lc = lcfs_RZ
    thetas = np.linspace(-np.pi, np.pi, n_points, endpoint=False)
    r_fallback = _radii_at_angles(R_lc, Z_lc, cR, cZ, thetas)

    if leg_RZ.shape[0] == 0 and not xpoints_RZ:
        R_env = np.append(cR + r_fallback * np.cos(thetas),
                          cR + r_fallback[0] * np.cos(thetas[0]))
        Z_env = np.append(cZ + r_fallback * np.sin(thetas),
                          cZ + r_fallback[0] * np.sin(thetas[0]))
        return R_env, Z_env

    # Filter leg punctures to those near any X-point when X-point data is available.
    if xpoints_RZ:
        r_lcfs_mean = float(np.sqrt((R_lc - cR) ** 2 + (Z_lc - cZ) ** 2).mean())
        D_thresh = xp_reach * r_lcfs_mean
        if leg_RZ.shape[0] > 0:
            dist_to_xp = np.min(
                [np.sqrt((leg_RZ[:, 0] - Rx) ** 2 + (leg_RZ[:, 1] - Zx) ** 2)
                 for Rx, Zx in xpoints_RZ],
                axis=0,
            )
            inner_leg = leg_RZ[dist_to_xp <= D_thresh]
        else:
            inner_leg = leg_RZ
        # Always include the X-point positions themselves.
        xp_R = np.array([Rx for Rx, Zx in xpoints_RZ])
        xp_Z = np.array([Zx for Rx, Zx in xpoints_RZ])
    else:
        inner_leg = leg_RZ
        xp_R = np.empty(0)
        xp_Z = np.empty(0)

    # Convex hull of LCFS + X-points + (filtered) leg punctures.
    extra_R = xp_R if xp_R.size > 0 else np.empty(0)
    extra_Z = xp_Z if xp_Z.size > 0 else np.empty(0)
    leg_R_use = inner_leg[:, 0] if inner_leg.shape[0] > 0 else np.empty(0)
    leg_Z_use = inner_leg[:, 1] if inner_leg.shape[0] > 0 else np.empty(0)

    R_pts = np.concatenate([R_lc[:-1], extra_R, leg_R_use])
    Z_pts = np.concatenate([Z_lc[:-1], extra_Z, leg_Z_use])

    try:
        hull = ConvexHull(np.column_stack([R_pts, Z_pts]))
        v = hull.vertices
        R_h, Z_h = R_pts[v], Z_pts[v]
    except Exception:
        R_h, Z_h = R_lc, Z_lc   # degenerate fallback

    # Sort hull vertices by centroid angle, interpolate radially.
    # Take max with LCFS fallback so the envelope never dips below the LCFS.
    theta_h = np.arctan2(Z_h - cZ, R_h - cR)
    order = np.argsort(theta_h)
    R_h, Z_h = R_h[order], Z_h[order]

    r_hull = _radii_at_angles(R_h, Z_h, cR, cZ, thetas)
    r_envelope = np.maximum(r_hull, r_fallback)

    sigma_bins = max(1.0, smooth_sigma_deg / (360.0 / n_points))
    r_envelope = gaussian_filter1d(r_envelope, sigma=sigma_bins, mode='wrap')

    R_env = cR + r_envelope * np.cos(thetas)
    Z_env = cZ + r_envelope * np.sin(thetas)
    return np.append(R_env, R_env[0]), np.append(Z_env, Z_env[0])


def _shrink_if_outside(inner_RZ: tuple[np.ndarray, np.ndarray],
                        outer_RZ: tuple[np.ndarray, np.ndarray],
                        n_points: int,
                        margin: float = 0.95,
                        ) -> tuple[tuple[np.ndarray, np.ndarray], float]:
    """Uniformly scale *inner_RZ* toward its centroid until it fits inside *outer_RZ*.

    Comparison is done in centroid-polar coordinates of *outer_RZ*.  Returns
    *(new_inner_RZ, scale_factor)* — scale_factor=1.0 means no change was needed.
    """
    cR, cZ = polygon_centroid(*outer_RZ)
    thetas = np.linspace(-np.pi, np.pi, n_points, endpoint=False)
    r_inner = _radii_at_angles(inner_RZ[0], inner_RZ[1], cR, cZ, thetas)
    r_outer = _radii_at_angles(outer_RZ[0], outer_RZ[1], cR, cZ, thetas)

    max_ratio = float(np.max(r_inner / np.where(r_outer > 0, r_outer, 1e-9)))
    if max_ratio <= margin:
        return inner_RZ, 1.0

    scale = margin / max_ratio
    cR_i, cZ_i = polygon_centroid(*inner_RZ)
    R_new = cR_i + (inner_RZ[0] - cR_i) * scale
    Z_new = cZ_i + (inner_RZ[1] - cZ_i) * scale
    return (R_new, Z_new), scale


def build_equidistant_contour(inner_RZ: tuple[np.ndarray, np.ndarray],
                               outer_RZ: tuple[np.ndarray, np.ndarray],
                               frac: float = 0.5,
                               n_points: int = 181
                               ) -> tuple[np.ndarray, np.ndarray]:
    """Contour at fractional centroid-polar distance between *inner_RZ* and *outer_RZ*.

    At each of *n_points* angular bins:
        r_mid(θ) = r_inner(θ) + frac * (r_outer(θ) - r_inner(θ))

    The reference centroid is taken from *inner_RZ*.  At angles where the inner
    and outer surfaces nearly coincide (e.g. manifold strikes the vessel) the
    mid contour correctly tracks both.
    """
    cR, cZ = polygon_centroid(*inner_RZ)
    thetas = np.linspace(-np.pi, np.pi, n_points, endpoint=False)
    r_inner = _radii_at_angles(inner_RZ[0], inner_RZ[1], cR, cZ, thetas)
    r_outer = _radii_at_angles(outer_RZ[0], outer_RZ[1], cR, cZ, thetas)
    r_mid = r_inner + frac * (r_outer - r_inner)
    R_mid = cR + r_mid * np.cos(thetas)
    Z_mid = cZ + r_mid * np.sin(thetas)
    return np.append(R_mid, R_mid[0]), np.append(Z_mid, Z_mid[0])


def _resolve_phi_idx(run_dir: Path, phi_idx: int, base_phi_deg: float | None,
                     new: bool) -> int:
    """Return the phi index closest to *base_phi_deg* if phis.txt is available.

    For the new ManifoldPaths layout, phis.txt is in meta/ and stores values in
    turns (0–1).  Falls back to *phi_idx* if the file doesn't exist (old flat layout).
    """
    if base_phi_deg is None:
        return phi_idx
    phis_file = (run_dir / 'meta' / 'phis.txt') if new else (run_dir / 'phis.txt')
    if not phis_file.exists():
        return phi_idx
    phis_turns = np.loadtxt(phis_file)
    phis_deg = phis_turns * 360.0
    idx = int(np.argmin(np.abs(phis_deg - base_phi_deg)))
    if idx != phi_idx:
        print(f'  [manifold_contours] auto-selected phi_idx={idx} '
              f'(phi={phis_deg[idx]:.2f}°) for base_phi={base_phi_deg:.1f}°')
    return idx


def manifold_guiding_contours(run_dir: str | Path,
                               phi_idx: int = 0,
                               n_points: int = 181,
                               n_inner_surfaces: int = 2,
                               sol_mid_frac: float = 0.5,
                               stellsym: bool = True,
                               base_phi_deg: float | None = None,
                               envelope_scale: float = 1.0,
                               apply_zsym: bool | None = None,
                               ) -> dict:
    """Derive all guiding contours from Poincaré and manifold data.

    Returns a dict with:
      'lcfs_RZ'    : (R, Z) outermost closed interior orbit (proxy LCFS / last closed
                     orbit); useful for diagnostics and as the fallback reference inside
                     ``build_manifold_envelope``.
      'gc_contours': list of (R, Z) tuples:
                       [flux_surf_1, …, flux_surf_n, manifold_envelope, midsol]
                     ordered innermost→outermost, ready for ``write_guiding_contours``.
      'vessel_RZ'  : (R, Z) vessel cross-section at phi_idx (nan-rows stripped,
                     centroid-angle ordered).
    """
    run_dir = Path(run_dir)
    new = _is_new_layout(run_dir)
    n_legs = _n_legs(run_dir, new)

    phi_idx = _resolve_phi_idx(run_dir, phi_idx, base_phi_deg, new)
    interior_with_ids = _load_interior(run_dir, phi_idx, new)
    leg_RZ = _load_manifold_legs(run_dir, phi_idx, new, n_legs)
    vessel_pts = _load_vessel_cross(run_dir, phi_idx, new)
    xpoints = _load_fixed_points(run_dir, phi_idx, new)

    # Compute the mean centroid-radius of the optimization surface so that
    # gc1/gc2 are always selected from seed groups outside it.
    surface_pts = _load_surface_cross(run_dir, phi_idx, new)
    if surface_pts.shape[0] >= 4:
        cR_s = float(np.mean(surface_pts[:, 0]))
        cZ_s = float(np.mean(surface_pts[:, 1]))
        _r_surface = float(np.mean(
            np.sqrt((surface_pts[:, 0] - cR_s) ** 2 +
                    (surface_pts[:, 1] - cZ_s) ** 2)))
    else:
        _r_surface = 0.0
    if _r_surface > 0:
        print(f'  [manifold_contours] optimization surface r_mean={_r_surface:.4f} m '
              f'→ gc contours selected from seeds outside this radius')
    if xpoints:
        print(f'  [manifold_contours] {len(xpoints)} X-point(s): '
              + ', '.join(f'({R:.4f},{Z:+.4f})' for R, Z in xpoints))
    else:
        print(f'  [manifold_contours] no fixed_points file found — gc3 uses full leg cloud')

    print(f'  [manifold_contours] phi_idx={phi_idx}, layout={"new" if new else "flat"}, '
          f'legs={n_legs}, interior={interior_with_ids.shape[0]} pts, '
          f'manifold_legs={leg_RZ.shape[0]} pts')

    # --- manifold envelope (gc3) — built first so we can check flux surfaces against it ---
    _, lcfs_RZ_tmp = extract_flux_surface_contours(
        interior_with_ids, n_surfaces=1, n_points=n_points,
        min_r_mean=_r_surface)
    envelope_RZ = build_manifold_envelope(
        interior_with_ids[:, 1:], leg_RZ, lcfs_RZ_tmp, n_points=n_points,
        xpoints_RZ=xpoints if xpoints else None)

    # --- flux-surface contours, then shrink any that protrude outside the envelope ---
    fs_contours, lcfs_RZ = extract_flux_surface_contours(
        interior_with_ids, n_surfaces=n_inner_surfaces, n_points=n_points,
        min_r_mean=_r_surface)

    # Check outermost → innermost: each must stay inside the next outer boundary.
    outer_for_check = envelope_RZ
    for i in range(len(fs_contours) - 1, -1, -1):
        fs_contours[i], scale = _shrink_if_outside(
            fs_contours[i], outer_for_check, n_points)
        if scale < 1.0:
            print(f'  [manifold_contours] gc{i + 1} protruded outside '
                  f'{"envelope" if i == len(fs_contours)-1 else f"gc{i+2}"} '
                  f'→ scaled by {scale:.3f}')
        outer_for_check = fs_contours[i]

    # --- vessel cross-section ---
    if vessel_pts.shape[0] >= 4:
        R_v, Z_v = order_contour(vessel_pts[:, 0], vessel_pts[:, 1],
                                  n_resample=n_points, ordered=False)
        vessel_RZ: tuple[np.ndarray, np.ndarray] = (R_v, Z_v)
    else:
        vessel_RZ = envelope_RZ  # safety fallback

    # --- mid-SOL contour (gc_{n+2}) ---
    midsol_RZ = build_equidistant_contour(
        envelope_RZ, vessel_RZ, frac=sol_mid_frac, n_points=n_points)

    # Z-symmetry enforcement: valid only at phi-planes that are true up/down symmetry
    # planes (phi=0° and phi=half-period for stellsym designs).  Off-symmetry planes
    # are genuinely asymmetric — forcing zsym there corrupts the guiding contours.
    # apply_zsym=None (default) → same as stellsym (backward compat: block 0 case).
    # Pass apply_zsym=False explicitly for off-axis blocks (phi ≠ 0°, ≠ half-period).
    _do_zsym = stellsym if apply_zsym is None else apply_zsym
    if _do_zsym:
        fs_contours = [zsym_contour(R, Z, n_points) for R, Z in fs_contours]
        envelope_RZ = zsym_contour(*envelope_RZ, n_points)
        midsol_RZ   = zsym_contour(*midsol_RZ, n_points)
    lcfs_RZ = fs_contours[-1]

    gc_contours = fs_contours + [envelope_RZ, midsol_RZ]

    print(f'  [manifold_contours] {len(fs_contours)} flux surfaces + '
          f'manifold envelope + mid-SOL = {len(gc_contours)} guiding contours')

    return {
        'lcfs_RZ':     lcfs_RZ,
        'gc_contours': gc_contours,
        'vessel_RZ':   vessel_RZ,
    }


# ──────────────────────────────────────────────────────────────────────────────
# On-demand computation
# ──────────────────────────────────────────────────────────────────────────────

def compute_manifold_data(
    data: list,
    out_dir: str | Path,
    index: int = 0,
    vessel_file: str | None = None,
    vessel_units: str = 'cm',
    nseeds: int = 30,
    budget: int = 6,
    target_len: float = 0.5,
    max_generations: int = 100,
    tmax_fl: float = 2e5,
    parabolic_tol: float = 0.002,
) -> None:
    """Run the full X-point manifold computation and write output files to *out_dir*.

    This replicates the core logic of ``workflows/manifolds/manifolds_src.py`` so that
    the EMC3-EIRENE setup pipeline can generate manifold data on-the-fly without a
    separate job.  MPI-aware: ``trace_manifolds`` / ``trace_interior`` distribute seeds
    over all ranks; only rank-0 writes metadata.

    Args:
        data          : list returned by ``simsopt._core.load(json_path)``
        out_dir       : directory to write the ManifoldPaths grouped layout into
        index         : which config to use for multi-config archives (default 0)
        vessel_file   : path to a Kisslinger wall file; None → use JSON SDF if present
        vessel_units  : units of *vessel_file* (default 'cm')
        nseeds        : seeds per manifold leg generation (default 30)
        budget        : generations budget for the manifold growth (default 6)
        target_len    : target arclength per leg [turns] (default 0.5)
        max_generations: safety cap on leg growth iterations (default 100)
        tmax_fl       : max field-line length for interior tracing (default 2e5)
        parabolic_tol : classification tolerance (default 0.002 = 0.2%)
    """
    # Lazy imports so this function's heavy deps don't affect the module import.
    from analysis.manifold_io import ManifoldPaths
    from analysis.manifold_monodromy import (classify_xpoint, fit_xpoint_curve,
                                              print_fixed_point_info)
    from analysis.manifold_tracing import (build_surface_classifier, write_meta,
                                            surface_cross_sections,
                                            extract_vessel_cross_sections,
                                            write_vessel_cross_from_file,
                                            save_fixed_points,
                                            trace_manifolds, trace_interior)
    try:
        from simsopt.util import proc0_print, comm_world
    except ImportError:
        proc0_print = print
        comm_world = None

    out_dir = Path(out_dir)
    paths = ManifoldPaths(out_dir).ensure()

    # ── extract objects from the simsopt data list ────────────────────────────
    boozer_surfaces = data[0] if isinstance(data[0], (list, tuple)) else [data[0]]
    axes            = data[2] if isinstance(data[2], (list, tuple)) else [data[2]]
    xpoints         = data[3] if isinstance(data[3], (list, tuple)) else [data[3]]
    sdf             = data[4] if len(data) >= 5 else None

    boozer_surface = boozer_surfaces[index]
    axis_obj       = axes[index]
    xpoint_obj     = xpoints[index]

    axis_curve = axis_obj.curve  if hasattr(axis_obj,   'curve') else axis_obj
    xp_curve   = xpoint_obj.curve if hasattr(xpoint_obj, 'curve') else xpoint_obj
    nfp        = int(xp_curve.nfp)
    stellsym   = boozer_surface.surface.stellsym
    is_sn      = not stellsym

    # ── phi planes (same as manifolds_src.py) ────────────────────────────────
    PHI_MAX  = 0.25 if stellsym else 0.5
    NPHI     = 9
    PHIS     = np.linspace(0, PHI_MAX, NPHI)
    PHIS[0] += 1e-10   # nudge off the seed plane to avoid self-hit at phi=0
    PHIS_RAD = PHIS * 2 * np.pi

    # ── classify X-point ─────────────────────────────────────────────────────
    xpoint_RZ = fit_xpoint_curve(xp_curve, order=16, nfp=nfp, stellsym=False)
    res = classify_xpoint(xpoint_RZ, boozer_surface.biotsavart, tol=2.0 * parabolic_tol)
    g0  = xp_curve.gamma()[0]

    # ── rank-0: write metadata and cross-sections ────────────────────────────
    if comm_world is None or comm_world.rank == 0:
        print_fixed_point_info("X-point", res)
        write_meta(res, PHIS, g0, paths)
        surface_cross_sections(boozer_surface.surface, PHIS, paths)
        save_fixed_points(axis_curve, xp_curve, PHIS, is_sn, paths)

        # vessel cross-sections
        if vessel_file is not None and Path(vessel_file).exists():
            proc0_print(f'  [manifold] vessel from {vessel_file}')
            write_vessel_cross_from_file(vessel_file, vessel_units, PHIS, paths)
        elif sdf is not None:
            proc0_print('  [manifold] vessel from JSON SDF')
            extract_vessel_cross_sections(sdf, PHIS, paths)
        else:
            proc0_print('  [manifold] no vessel source; vessel_cross files skipped')

    # ── tracing (MPI-distributed) ─────────────────────────────────────────────
    proc0_print('  [manifold] tracing manifold legs ...')
    trace_manifolds(
        boozer_surface.biotsavart, g0, res,
        nfp=nfp, phis_rad=PHIS_RAD, nphi=NPHI,
        is_sn=is_sn, paths=paths,
        nseeds=nseeds, nseeds_hyper=nseeds,
        budget=budget, target_len=target_len,
        max_generations=max_generations, tmax_fl=tmax_fl,
    )
    surface_classifier = build_surface_classifier(boozer_surface, axis_curve)
    proc0_print('  [manifold] tracing interior Poincaré ...')
    trace_interior(
        boozer_surface.biotsavart, axis_curve.gamma()[0], g0,
        phis_rad=PHIS_RAD, nphi=NPHI,
        surface_classifier=surface_classifier,
        paths=paths, tmax_fl=tmax_fl,
    )
    proc0_print(f'  [manifold] done — outputs in {out_dir}')


def ensure_manifold_data(
    data: list,
    out_dir: str | Path,
    phi_idx: int = 0,
    index: int = 0,
    vessel_file: str | None = None,
    vessel_units: str = 'cm',
    **compute_kwargs,
) -> Path:
    """Compute manifold data in *out_dir* if not already present, then return *out_dir*.

    Checks for the interior Poincaré file at *phi_idx* in both the new grouped layout
    (poincare/ subdir) and the old flat layout (files in root).  If found, skips
    the computation.  Otherwise calls :func:`compute_manifold_data`.
    """
    out_dir = Path(out_dir).resolve()
    new_p  = out_dir / 'poincare' / f'poincare_interior_{phi_idx}.txt'
    flat_p = out_dir / f'poincare_interior_{phi_idx}.txt'

    if new_p.exists() or flat_p.exists():
        print(f'  [manifold] Cached data found: {out_dir}')
        return out_dir

    print(f'  [manifold] No cached data at {out_dir} — computing now ...')
    compute_manifold_data(
        data, out_dir,
        index=index,
        vessel_file=vessel_file,
        vessel_units=vessel_units,
        **compute_kwargs,
    )
    return out_dir
