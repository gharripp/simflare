"""Build renderable 3D flux surfaces from a high-resolution Poincaré run.

Companion to :mod:`preprocessing.manifold_surfaces`.  Where that module turns
X-point manifold legs into open ribbons, this one turns nested *closed* flux
surfaces — sampled by a dense vacuum Poincaré trace seeded across the minor
radius — into closed toroidal surfaces, so a Blender app can render the plasma
as an "onion" of shells around the optimization surface.

Input layout (written by ``workflows/blender/flux_surfaces_trace.py``), a
``flux/`` subfolder of the manifold run directory::

    flux/meta.txt             # 'nfp,<int>' and 'n_surf,<int>' lines
    flux/phis.txt             # phi planes (turns) over the half field period
    flux/flux_<s>_<i>.txt     # surface s, plane i: comma-separated R,Z punctures

The closed cross-section of surface ``s`` at plane ``i`` is the puncture cloud in
``flux_<s>_<i>.txt``.  Each is resampled onto a **global poloidal angle grid**
about its centroid (so poloidal index ↔ angle is consistent across all planes
and across the stellsym reflection — no loft twist), then stacked over the full
torus exactly like the manifold surfaces (forward ``top`` half + Z-reflected
half per field period; see :mod:`preprocessing.manifold_surfaces`).

The resulting grid is **closed in both directions** (poloidal loop + periodic
phi), unlike the manifold ribbons (poloidal seam open).  All values are metres.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


# ──────────────────────────────────────────────────────────────────────────────
# Layout / metadata
# ──────────────────────────────────────────────────────────────────────────────

def flux_dir(run_dir: str | Path) -> Path:
    return Path(run_dir) / 'flux'


def read_meta(run_dir: str | Path) -> dict:
    """Parse ``flux/meta.txt`` (``key,value`` lines) → dict with ints where possible."""
    p = flux_dir(run_dir) / 'meta.txt'
    out: dict[str, str] = {}
    if p.exists():
        for line in p.read_text().splitlines():
            if ',' in line:
                k, v = line.split(',', 1)
                out[k.strip()] = v.strip()
    meta: dict = {}
    for k, v in out.items():
        try:
            meta[k] = int(v)
        except ValueError:
            try:
                meta[k] = float(v)
            except ValueError:
                meta[k] = v
    return meta


def flux_phis_turns(run_dir: str | Path) -> np.ndarray:
    return np.atleast_1d(np.loadtxt(flux_dir(run_dir) / 'phis.txt'))


def list_surfaces(run_dir: str | Path) -> list[int]:
    """Surface indices ``s`` present in ``flux/`` (from ``flux_<s>_*.txt``)."""
    fd = flux_dir(run_dir)
    if not fd.is_dir():
        return []
    idx = set()
    for f in fd.glob('flux_*_*.txt'):
        try:
            idx.add(int(f.stem.split('_')[1]))
        except (IndexError, ValueError):
            continue
    return sorted(idx)


def load_flux_cloud(run_dir: str | Path, s: int, i: int) -> np.ndarray | None:
    """Puncture cloud ``(N, 2)`` ``[R, Z]`` for surface ``s`` at plane ``i``."""
    p = flux_dir(run_dir) / f'flux_{s}_{i}.txt'
    if not p.exists():
        return None
    d = np.loadtxt(p, delimiter=',')
    if d.size == 0:
        return None
    if d.ndim == 1:
        d = d[None, :]
    return d[:, :2]


# ──────────────────────────────────────────────────────────────────────────────
# Poloidal contour conditioning
# ──────────────────────────────────────────────────────────────────────────────

def _resample_at_global_angles(cloud_rz: np.ndarray, thetas: np.ndarray
                               ) -> np.ndarray | None:
    """Resample a closed puncture cloud onto the fixed poloidal angle grid *thetas*.

    Returns ``(M, 2)`` ``[R, Z]`` with point ``m`` lying at angle ``thetas[m]``
    about the cloud centroid (radius interpolated vs angle, periodic).  Using a
    *global* angle grid makes the poloidal index consistent across all planes and
    across the stellsym reflection, so the toroidal loft does not twist.  Returns
    ``None`` if the cloud has too few points.
    """
    if cloud_rz is None or len(cloud_rz) < 4:
        return None
    R, Z = cloud_rz[:, 0], cloud_rz[:, 1]
    cR, cZ = float(R.mean()), float(Z.mean())
    r = np.hypot(R - cR, Z - cZ)
    th = np.arctan2(Z - cZ, R - cR)
    order = np.argsort(th)
    r, th = r[order], th[order]
    # tile 3× for periodic wrap-around interpolation
    r_ext = np.tile(r, 3)
    th_ext = np.concatenate([th - 2 * np.pi, th, th + 2 * np.pi])
    r_s = np.interp(thetas, th_ext, r_ext)
    return np.column_stack((cR + r_s * np.cos(thetas), cZ + r_s * np.sin(thetas)))


# ──────────────────────────────────────────────────────────────────────────────
# Full-torus assembly
# ──────────────────────────────────────────────────────────────────────────────

def assemble_flux_grid(run_dir: str | Path, s: int, *,
                       nfp: int, M: int = 180,
                       smooth_sigma_phi: float = 1.0) -> np.ndarray | None:
    """Closed full-torus XYZ grid ``(Nphi_full, M, 3)`` for flux surface ``s``.

    Stacks the half-period contours and their Z-reflected stellsym partners
    across ``nfp`` field periods (same scheme as the manifold surfaces), with the
    poloidal direction **closed** (a loop).  Returns ``None`` if the surface has
    no usable cross-sections.
    """
    P = flux_phis_turns(run_dir)
    nphi = len(P)
    half = 1.0 / (2.0 * nfp)
    thetas = np.linspace(-np.pi, np.pi, M, endpoint=False)

    clouds = [load_flux_cloud(run_dir, s, i) for i in range(nphi)]
    if all(c is None for c in clouds):
        return None

    # place every (forward + reflected) plane, resampling onto the global angle grid
    planes: list[tuple[float, np.ndarray]] = []
    for p in range(nfp):
        base = p * (1.0 / nfp)
        for j in range(nphi):                               # forward half
            c = _resample_at_global_angles(clouds[j], thetas)
            if c is not None:
                planes.append((base + P[j], c))
        for j in range(nphi - 1, -1, -1):                   # Z-reflected half
            if clouds[j] is None:
                continue
            refl = clouds[j].copy()
            refl[:, 1] = -refl[:, 1]
            c = _resample_at_global_angles(refl, thetas)
            if c is not None:
                planes.append((base + (1.0 / nfp) - P[j], c))

    phi_tol = 1e-6

    def _wrap(phi: float) -> float:
        phi %= 1.0
        return phi - 1.0 if phi > 1.0 - phi_tol else phi

    planes = [(_wrap(phi), rz) for phi, rz in planes]
    planes.sort(key=lambda t: t[0])
    kept: list[tuple[float, np.ndarray]] = []
    for phi, rz in planes:
        if kept and abs(phi - kept[-1][0]) < phi_tol:
            continue
        kept.append((phi, rz))
    if len(kept) < 3:
        return None

    phi_full = np.array([p for p, _ in kept])
    rz_full = np.stack([rz for _, rz in kept])              # (Nfull, M, 2)

    if smooth_sigma_phi and smooth_sigma_phi > 0:
        from scipy.ndimage import gaussian_filter1d
        rz_full[:, :, 0] = gaussian_filter1d(rz_full[:, :, 0], smooth_sigma_phi,
                                             axis=0, mode='wrap')
        rz_full[:, :, 1] = gaussian_filter1d(rz_full[:, :, 1], smooth_sigma_phi,
                                             axis=0, mode='wrap')

    ang = 2.0 * np.pi * phi_full[:, None]
    R, Z = rz_full[:, :, 0], rz_full[:, :, 1]
    X = R * np.cos(ang)
    Y = R * np.sin(ang)
    return np.stack((X, Y, Z), axis=-1)                     # (Nfull, M, 3)


# ──────────────────────────────────────────────────────────────────────────────
# Top-level
# ──────────────────────────────────────────────────────────────────────────────

def build_flux_surfaces(run_dir: str | Path, *,
                        nfp: int | None = None, M: int = 180,
                        smooth_sigma_phi: float = 1.0) -> dict:
    """Build closed full-torus flux surfaces for every traced surface.

    Returns ``{surface_label: grid}`` with ``grid`` an ``(Nphi_full, M, 3)`` XYZ
    array.  Labels are ``'fs0' … 'fs{n-1}'`` ordered innermost→outermost
    (the trace seeds surfaces from mid-radius outward).
    """
    run_dir = Path(run_dir)
    meta = read_meta(run_dir)
    if nfp is None:
        nfp = int(meta.get('nfp', 1))
    out: dict[str, np.ndarray] = {}
    for s in list_surfaces(run_dir):
        grid = assemble_flux_grid(run_dir, s, nfp=nfp, M=M,
                                  smooth_sigma_phi=smooth_sigma_phi)
        if grid is not None:
            out[f'fs{s}'] = grid
    return out


def _viridis(t: float) -> list[float]:
    """Cheap 4-stop viridis-ish ramp in [0,1] → RGB, innermost→outermost."""
    stops = np.array([[0.27, 0.00, 0.33], [0.13, 0.57, 0.55],
                      [0.37, 0.79, 0.38], [0.99, 0.91, 0.14]])
    x = np.clip(t, 0.0, 1.0) * (len(stops) - 1)
    i = int(np.floor(x))
    if i >= len(stops) - 1:
        return stops[-1].tolist()
    f = x - i
    return ((1 - f) * stops[i] + f * stops[i + 1]).tolist()


def surfaces_to_payload(surfaces: dict, *, nfp: int, stellsym: bool = True) -> dict:
    """Serialise :func:`build_flux_surfaces` output to a plain-JSON payload.

    Stored under the sibling top-level ``"flux_surfaces"`` key.  Each surface is a
    structured XYZ grid (nested lists) that is **closed in both** the poloidal and
    toroidal directions — the renderer closes both seams (unlike the manifold
    ribbons, whose poloidal seam stays open).
    """
    n = len(surfaces)
    labels = list(surfaces)
    branches: dict[str, dict] = {}
    grid_shape = None
    for idx, label in enumerate(labels):
        grid = surfaces[label]
        grid_shape = list(grid.shape)
        t = idx / max(n - 1, 1)
        branches[label] = {
            'color_hint': _viridis(t),
            'radial_frac': float(t),
            'grid': np.asarray(grid, float).tolist(),
        }
    return {
        'schema_version': 1,
        'units': 'm',
        'coordinate_system': 'cartesian_xyz',
        'grid_shape': '[Nphi, M, 3] (poloidal seam closed, phi seam periodic)',
        'example_grid_shape': grid_shape,
        'closed_poloidal': True,
        'nfp': int(nfp),
        'stellsym': bool(stellsym),
        'surfaces': branches,
    }
