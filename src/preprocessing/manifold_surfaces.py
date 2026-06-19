"""Build renderable 3D manifold surfaces from a manifold run directory.

Andrew's manifold tracer (``analysis.manifold_tracing``) writes, per toroidal
plane, the field-line punctures of each X-point manifold *leg* into a
``ManifoldPaths`` run directory.  At a single plane ``i`` the file
``poincare/poincare_{xp}_{i}_{k}.txt`` is the full ``s``-ordered trace of where
the 2-D manifold sheet pierces that plane (the homoclinic tangle), *not* a short
X-point→wall segment.  Stacking those per-plane curves over the toroidal angle
and lofting them gives the manifold *surface*.

This module turns that data into a structured XYZ point grid per leg — the same
geometric form ``Surface.gamma()`` produces for the optimization surface — so a
downstream renderer (e.g. a Blender app reading the simsopt JSON) can mesh it
the same way it meshes the LCFS grid, just leaving the poloidal (``u``) seam
open.  See ``workflows/various/manifold_surfaces_to_json.py`` for the driver that
embeds the result in a simsopt-archive JSON.

Full-torus reconstruction (stellarator symmetric, ``nfp`` periods):
  The tracer covers one half field period ``phi ∈ [0, 1/(2 nfp)]`` turns, with
  the ``top`` and ``bot`` X-points being stellsym partners.  A leg's continuous
  full-torus sheet is stitched as
    even domains  : ``top`` arm, rotated by p/nfp        (p = 0 … nfp-1)
    odd  domains  : Z-reflected ``bot`` arm (phi mirrored within the period)
  which joins seamlessly at the phi = k/(2 nfp) symmetry planes.  If only ``top``
  files exist (snowflake), the ``top`` arm is reflected onto the odd domains.

All R/Z/X/Y/Z values are in metres.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from analysis.manifold_io import ManifoldPaths


# ──────────────────────────────────────────────────────────────────────────────
# Metadata
# ──────────────────────────────────────────────────────────────────────────────

def leg_table(run_dir: str | Path) -> dict[int, dict]:
    """Parse ``meta/legs.txt`` → ``{k: {'kind', 'vR', 'vZ', 'sign'}}``.

    ``legs.txt`` columns: ``k, theta, vR, vZ, kind, speed`` (one header row).
    ``kind`` is ``'stable'`` / ``'unstable'``.  ``sign`` is a ``'+'`` / ``'-'``
    label assigned within each kind from the eigendirection so the two legs of a
    kind get distinct names (``+`` ≡ ``vR ≥ 0``).
    """
    paths = ManifoldPaths(run_dir)
    p = paths.legs()
    if not p.exists():
        # Fallback: assume the usual hyperbolic layout k=0,1 unstable / k=2,3 stable.
        return {0: {'kind': 'unstable', 'vR': 1.0, 'vZ': 0.0, 'sign': '+'},
                1: {'kind': 'unstable', 'vR': -1.0, 'vZ': 0.0, 'sign': '-'},
                2: {'kind': 'stable', 'vR': 1.0, 'vZ': 0.0, 'sign': '+'},
                3: {'kind': 'stable', 'vR': -1.0, 'vZ': 0.0, 'sign': '-'}}

    raw = np.atleast_2d(np.loadtxt(p, delimiter=',', usecols=(0, 2, 3, 4),
                                   dtype=str, skiprows=1))
    out: dict[int, dict] = {}
    for kk, vR, vZ, kind in raw:
        out[int(kk)] = {'kind': kind.strip(),
                        'vR': float(vR), 'vZ': float(vZ), 'sign': '+'}
    # assign +/- within each kind by sign of vR (ties broken by vZ)
    for kind in {d['kind'] for d in out.values()}:
        ks = [k for k, d in out.items() if d['kind'] == kind]
        ks.sort(key=lambda k: (out[k]['vR'], out[k]['vZ']))
        for k in ks:                       # smallest vR first → '-'
            out[k]['sign'] = '-'
        for k in ks[-1:] if len(ks) == 1 else ks[len(ks) // 2:]:
            out[k]['sign'] = '+'
    return out


def phis_turns(run_dir: str | Path) -> np.ndarray:
    """φ values (turns, i.e. φ/2π) of the traced half-period planes."""
    paths = ManifoldPaths(run_dir)
    return np.atleast_1d(np.loadtxt(paths.phis()))


def xpoint_type(run_dir: str | Path) -> str:
    paths = ManifoldPaths(run_dir)
    p = paths.xpoint_type()
    return p.read_text().strip() if p.exists() else ''


def infer_nfp(run_dir: str | Path) -> int:
    """Infer ``nfp`` from the traced half-period span (``= 1/(2 nfp)`` turns)."""
    phis = phis_turns(run_dir)
    span = float(phis[-1] - phis[0])
    if span <= 0:
        return 1
    return int(round(1.0 / (2.0 * span)))


# ──────────────────────────────────────────────────────────────────────────────
# Loaders
# ──────────────────────────────────────────────────────────────────────────────

def load_leg_curve(run_dir: str | Path, xp: str, i: int, k: int
                   ) -> np.ndarray | None:
    """One leg file → ``(M, 2)`` ``[R, Z]`` ordered by the manifold parameter ``s``.

    File columns (comma-separated, no header): ``seed_id, s, x, y, z`` (metres).
    Returns ``None`` if the file is missing or empty.
    """
    p = ManifoldPaths(run_dir).manifold(xp, i, k)
    if not p.exists():
        return None
    d = np.loadtxt(p, delimiter=',')
    if d.size == 0:
        return None
    if d.ndim == 1:
        d = d[None, :]
    order = np.argsort(d[:, 1], kind='stable')        # by s, outward from X-point
    R = np.hypot(d[order, 2], d[order, 3])
    Z = d[order, 4]
    return np.column_stack((R, Z))


def load_xpoint_rz(run_dir: str | Path, i: int, xp: str) -> np.ndarray | None:
    """X-point ``[R, Z]`` at plane ``i`` from ``fixed_points_{i}.txt``.

    Row 0 = axis, row 1 = X-point top, row 2 = X-point bottom (header skipped).
    """
    p = ManifoldPaths(run_dir).fixed_points_at(i)
    if not p.exists():
        return None
    fp = np.atleast_2d(np.loadtxt(p, delimiter=',', skiprows=1))
    row = 1 if xp == 'top' else 2
    if fp.shape[0] <= row:
        return None
    return fp[row].astype(float)


def load_vessel_polygon(run_dir: str | Path, i: int) -> list[np.ndarray]:
    """Vessel cross-section at plane ``i`` → list of ``(K, 2)`` components.

    ``vessel_cross_{i}.txt`` is ``R,Z`` (one header row); NaN rows separate
    disconnected components.
    """
    p = ManifoldPaths(run_dir).vessel_cross(i)
    if not p.exists():
        return []
    rows = np.atleast_2d(np.loadtxt(p, delimiter=',', skiprows=1))
    comps: list[np.ndarray] = []
    cur: list = []
    for r in rows:
        if not np.all(np.isfinite(r)):
            if len(cur) >= 3:
                comps.append(np.asarray(cur, float))
            cur = []
            continue
        cur.append(r[:2])
    if len(cur) >= 3:
        comps.append(np.asarray(cur, float))
    return comps


# ──────────────────────────────────────────────────────────────────────────────
# Per-plane curve conditioning
# ──────────────────────────────────────────────────────────────────────────────

def _point_in_polygon(pt: np.ndarray, poly: np.ndarray) -> bool:
    """Ray-cast point-in-polygon test (poly is ``(K, 2)``, not necessarily closed)."""
    x, y = pt
    n = len(poly)
    inside = False
    j = n - 1
    for ii in range(n):
        xi, yi = poly[ii]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and \
           (x < (xj - xi) * (y - yi) / (yj - yi + 1e-300) + xi):
            inside = not inside
        j = ii
    return inside


def clip_leg_at_vessel(curve_rz: np.ndarray,
                       vessel_components: list[np.ndarray],
                       enable: bool = True) -> np.ndarray:
    """Truncate ``curve_rz`` at its first exit through the vessel wall.

    The wall is the vessel component that contains the curve's first point
    (the X-point end).  Walks the curve outward and cuts at the first vertex
    that lies outside that component.  If clipping is disabled, no wall is
    found, or the curve never exits, the curve is returned unchanged.
    """
    if not enable or not vessel_components or len(curve_rz) < 2:
        return curve_rz
    wall = next((c for c in vessel_components
                 if _point_in_polygon(curve_rz[0], c)), None)
    if wall is None:
        return curve_rz
    for idx in range(1, len(curve_rz)):
        if not _point_in_polygon(curve_rz[idx], wall):
            return curve_rz[:idx]           # keep the last interior point
    return curve_rz


def resample_open_leg(curve_rz: np.ndarray, M: int,
                      max_arclen: float | None = None) -> np.ndarray:
    """Resample an open polyline to ``M`` points evenly in arclength.

    Consecutive duplicates are dropped first.  With ``max_arclen`` the curve is
    truncated to that cumulative arclength (used to equalise leg length across
    planes so the loft does not shear).  Returns ``(M, 2)``.
    """
    rz = np.asarray(curve_rz, float)
    keep = np.concatenate(([True], np.hypot(np.diff(rz[:, 0]),
                                            np.diff(rz[:, 1])) > 1e-12))
    rz = rz[keep]
    if len(rz) < 2:
        return np.repeat(rz[:1] if len(rz) else np.zeros((1, 2)), M, axis=0)
    s = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(rz[:, 0]),
                                                  np.diff(rz[:, 1])))))
    if max_arclen is not None and max_arclen < s[-1]:
        cut = int(np.searchsorted(s, max_arclen))
        rz, s = rz[:cut + 1], s[:cut + 1]
        rz[-1] = rz[-2] + (rz[-1] - rz[-2]) * \
            (max_arclen - s[-2]) / (s[-1] - s[-2] + 1e-300)
        s[-1] = max_arclen
    s_new = np.linspace(0.0, s[-1], M)
    return np.column_stack((np.interp(s_new, s, rz[:, 0]),
                            np.interp(s_new, s, rz[:, 1])))


def _arclength(curve_rz: np.ndarray) -> float:
    return float(np.hypot(np.diff(curve_rz[:, 0]),
                          np.diff(curve_rz[:, 1])).sum())


# ──────────────────────────────────────────────────────────────────────────────
# Half-period leg curves
# ──────────────────────────────────────────────────────────────────────────────

def _halfperiod_curves(run_dir, xp, k, nphi, *, clip_vessel, truncate_mode):
    """Conditioned per-plane ``(R, Z)`` curves for one ``(xp, k)`` arm.

    Returns ``None`` if no plane has a leg file, else ``list`` of length ``nphi``
    of raw (clipped, X-point-anchored) curves — *not yet* resampled, so the
    caller can apply a common truncation length across all planes/arms.
    """
    curves: list[np.ndarray | None] = []
    any_data = False
    for i in range(nphi):
        leg = load_leg_curve(run_dir, xp, i, k)
        if leg is None:
            curves.append(None)
            continue
        any_data = True
        xpt = load_xpoint_rz(run_dir, i, xp)
        if xpt is not None and np.hypot(*(leg[0] - xpt)) > 1e-9:
            leg = np.vstack((xpt, leg))     # anchor u=0 at the X-point
        leg = clip_leg_at_vessel(leg, load_vessel_polygon(run_dir, i),
                                 enable=clip_vessel)
        curves.append(leg)
    return curves if any_data else None


# ──────────────────────────────────────────────────────────────────────────────
# Full-torus assembly
# ──────────────────────────────────────────────────────────────────────────────

def _phi_upsample(phi_full: np.ndarray, rz_full: np.ndarray, factor: int
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Periodic **cubic** resample of ``(Nfull, M, 2)`` along phi to ``factor×`` planes.

    Cubic (not linear) so the extra toroidal planes actually smooth the surface
    between the few traced planes rather than just subdividing flat facets.
    """
    from scipy.interpolate import CubicSpline
    pe = np.concatenate([phi_full, [phi_full[0] + 1.0]])     # close the period
    ye = np.concatenate([rz_full, rz_full[:1]], axis=0)      # y[0] == y[-1]
    cs = CubicSpline(pe, ye, axis=0, bc_type='periodic')
    new_phi = np.linspace(phi_full[0], phi_full[0] + 1.0,
                          len(phi_full) * int(factor), endpoint=False) % 1.0
    return new_phi, cs(new_phi)


def assemble_leg_grid(run_dir: str | Path, k: int, *,
                      nfp: int | None = None, M: int = 200,
                      clip_vessel: bool = True,
                      truncate_mode: str = 'common',
                      smooth_sigma_phi: float = 1.0,
                      phi_upsample: int = 1) -> np.ndarray | None:
    """Full-torus XYZ point grid ``(Nphi_full, M, 3)`` for manifold leg ``k``.

    Stitches the ``top`` arm (even domains) with the Z-reflected ``bot`` arm
    (odd domains) across ``nfp`` field periods; see the module docstring.  The
    inner edge ``u=0`` is the X-point field line, the outer edge ``u=1`` the
    (optionally vessel-clipped) tangle tip.  Returns ``None`` if leg ``k`` has
    no traced data.
    """
    run_dir = Path(run_dir)
    if nfp is None:
        nfp = infer_nfp(run_dir)
    P = phis_turns(run_dir)
    nphi = len(P)
    half = 1.0 / (2.0 * nfp)

    top = _halfperiod_curves(run_dir, 'top', k, nphi,
                             clip_vessel=clip_vessel, truncate_mode=truncate_mode)
    bot = _halfperiod_curves(run_dir, 'bot', k, nphi,
                             clip_vessel=clip_vessel, truncate_mode=truncate_mode)
    if top is None and bot is None:
        return None
    if top is None:                          # only bot traced → use it as base
        top, bot = bot, None
    refl_src = bot if bot is not None else top   # snowflake: reflect top itself

    # common truncation length so normalized-arclength loft does not shear
    max_arclen = None
    if truncate_mode == 'common':
        lens = [_arclength(c) for c in (top + refl_src) if c is not None and len(c) >= 2]
        if lens:
            max_arclen = float(np.min(lens))

    top_rz = np.stack([resample_open_leg(c, M, max_arclen)
                       if c is not None else np.full((M, 2), np.nan)
                       for c in top])                       # (nphi, M, 2)
    refl_rz = np.stack([resample_open_leg(c, M, max_arclen)
                        if c is not None else np.full((M, 2), np.nan)
                        for c in refl_src])

    # ── stitch the full torus ────────────────────────────────────────────────
    planes: list[tuple[float, np.ndarray]] = []
    for p in range(nfp):
        base = p * (1.0 / nfp)
        for j in range(nphi):                               # forward (top) half
            planes.append((base + P[j], top_rz[j]))
        for j in range(nphi - 1, -1, -1):                   # reflected (bot) half
            rz = refl_rz[j].copy()
            rz[:, 1] = -rz[:, 1]
            planes.append((base + (1.0 / nfp) - P[j], rz))

    # only the coincident seam planes (phi equal to numerical precision) are dropped;
    # genuine neighbouring planes are spaced ~1/(2 nfp nphi) apart and must survive.
    phi_tol = 1e-6

    def _wrap(phi: float) -> float:                         # fold to [0, 1), snap wrap
        phi %= 1.0
        return phi - 1.0 if phi > 1.0 - phi_tol else phi

    planes = [(_wrap(phi), rz) for phi, rz in planes if not np.any(np.isnan(rz))]
    planes.sort(key=lambda t: t[0])
    kept: list[tuple[float, np.ndarray]] = []
    for phi, rz in planes:
        if kept and abs(phi - kept[-1][0]) < phi_tol:
            continue                                        # drop duplicate seam plane
        kept.append((phi, rz))
    if len(kept) < 3:
        return None

    phi_full = np.array([p for p, _ in kept])
    rz_full = np.stack([rz for _, rz in kept])              # (Nfull, M, 2)

    # ── smooth along phi (periodic), then convert to XYZ ─────────────────────
    if smooth_sigma_phi and smooth_sigma_phi > 0:
        from scipy.ndimage import gaussian_filter1d
        rz_full[:, :, 0] = gaussian_filter1d(rz_full[:, :, 0], smooth_sigma_phi,
                                             axis=0, mode='wrap')
        rz_full[:, :, 1] = gaussian_filter1d(rz_full[:, :, 1], smooth_sigma_phi,
                                             axis=0, mode='wrap')

    # toroidal cubic upsampling (cheap resolution bump — no re-tracing)
    if phi_upsample and phi_upsample > 1 and len(phi_full) >= 4:
        phi_full, rz_full = _phi_upsample(phi_full, rz_full, phi_upsample)

    ang = 2.0 * np.pi * phi_full[:, None]                   # (Nfull, 1)
    R = rz_full[:, :, 0]
    Z = rz_full[:, :, 1]
    X = R * np.cos(ang)
    Y = R * np.sin(ang)
    return np.stack((X, Y, Z), axis=-1)                     # (Nfull, M, 3)


# ──────────────────────────────────────────────────────────────────────────────
# Top-level
# ──────────────────────────────────────────────────────────────────────────────

_COLOR = {'stable': [1.0, 0.0, 0.0], 'unstable': [0.0, 0.0, 1.0]}


def build_manifold_surfaces(run_dir: str | Path, *,
                            nfp: int | None = None, M: int = 200,
                            clip_vessel: bool = True,
                            truncate_mode: str = 'common',
                            smooth_sigma_phi: float = 1.0,
                            phi_upsample: int = 1) -> dict:
    """Build full-torus manifold surfaces for every traced leg.

    Returns ``{'stable': {arm: grid}, 'unstable': {arm: grid}}`` where each
    ``grid`` is an ``(Nphi_full, M, 3)`` XYZ array (metres) and ``arm`` is a name
    like ``'+'`` / ``'-'`` (the two legs of a kind).  ``phi_upsample>1`` cubically
    refines the toroidal resolution (smoother render without re-tracing).
    """
    run_dir = Path(run_dir)
    if nfp is None:
        nfp = infer_nfp(run_dir)
    table = leg_table(run_dir)
    out: dict[str, dict[str, np.ndarray]] = {'stable': {}, 'unstable': {}}
    for k, info in sorted(table.items()):
        grid = assemble_leg_grid(run_dir, k, nfp=nfp, M=M,
                                 clip_vessel=clip_vessel,
                                 truncate_mode=truncate_mode,
                                 smooth_sigma_phi=smooth_sigma_phi,
                                 phi_upsample=phi_upsample)
        if grid is None:
            continue
        out.setdefault(info['kind'], {})[info['sign']] = grid
    return {kind: arms for kind, arms in out.items() if arms}


def surfaces_to_payload(surfaces: dict, *, nfp: int, stellsym: bool = True,
                        M: int | None = None) -> dict:
    """Serialise ``build_manifold_surfaces`` output to a plain-JSON payload.

    Grids become nested Python lists (no numpy ``@module`` wrappers) so a
    renderer needs no simsopt/numpy decoder.  This is the value stored under the
    sibling top-level ``"manifold_surfaces"`` key in the simsopt archive.
    """
    branches: dict[str, dict] = {}
    grid_shape = None
    for kind, arms in surfaces.items():
        branches[kind] = {}
        for arm, grid in arms.items():
            grid_shape = list(grid.shape)
            branches[kind][arm] = {
                'color_hint': _COLOR.get(kind, [0.5, 0.5, 0.5]),
                'grid': np.asarray(grid, float).tolist(),
            }
    return {
        'schema_version': 1,
        'units': 'm',
        'coordinate_system': 'cartesian_xyz',
        'grid_shape': '[Nphi, M, 3] (poloidal u-seam open, phi seam periodic)',
        'example_grid_shape': grid_shape,
        'nfp': int(nfp),
        'stellsym': bool(stellsym),
        'branches': branches,
    }
