"""Field-line diffusion: spread of nearby field lines vs. toroidal distance.

Launch a tight bundle of field lines around a seed point and trace them in
parallel.  At each toroidal step measure the RMS spread of the bundle in the
R-Z plane relative to its centroid.  The growth of this spread with toroidal
distance (or arc length) characterises field-line diffusion / stochasticity:
flat in good flux-surface regions, exponential/linear growth in stochastic SOL.

We trace in Cartesian coordinates and convert to (R, Z, φ) ourselves so the
result does not depend on FLARE's cylindrical column ordering.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DiffusionResult:
    """RMS spread of a field-line bundle vs. toroidal distance / arc length."""
    label: str
    phi_deg: np.ndarray      # unwrapped toroidal angle of the reference line [deg]
    sigma: np.ndarray        # RMS spread in the R-Z plane [m]
    n_alive: np.ndarray      # bundle members still inside the domain at each step
    seed: tuple[float, float, float]
    eps: float               # initial bundle radius [m]
    D_eff: float             # effective diffusion coeff <Δr²>/(2·Δφ) [m²/rad], late-time fit


def _seed_bundle(R0: float, Z0: float, phi0_deg: float,
                 eps: float, n_ring: int) -> list[tuple[float, float, float]]:
    """Centre point plus a ring of *n_ring* points of radius *eps* in R-Z."""
    pts = [(R0, Z0, phi0_deg)]
    for a in np.linspace(0, 2 * np.pi, n_ring, endpoint=False):
        pts.append((R0 + eps * np.cos(a), Z0 + eps * np.sin(a), phi0_deg))
    return pts


def field_line_diffusion(
    seed: tuple[float, float, float],
    n_turns: float,
    eps: float = 1.0e-3,
    n_ring: int = 16,
    steps_per_deg: float = 1.0,
    label: str = '',
) -> DiffusionResult:
    """Trace a bundle around *seed* ``(R, Z, phi_deg)`` and measure its spread.

    Parameters
    ----------
    seed:
        Bundle centre ``(R [m], Z [m], phi [deg])``.
    n_turns:
        Toroidal turns (360°) to trace.
    eps:
        Initial bundle radius in the R-Z plane [m].
    n_ring:
        Number of ring members around the centre (bundle size = n_ring + 1).
    steps_per_deg:
        Integration steps per toroidal degree.

    Returns a `DiffusionResult`.  Field lines that leave the field domain are
    dropped from the spread at that step onward; the curve is truncated once
    fewer than three members survive.
    """
    from flare.analysis import Fieldline

    ds = np.radians(1.0 / steps_per_deg)
    nsteps = int(round(n_turns * 360.0 * steps_per_deg))
    pts = _seed_bundle(*seed, eps=eps, n_ring=n_ring)

    # trace every member; keep traces in (R, Z) aligned by node index
    R_all, Z_all, phi_ref = [], [], None
    for (R0, Z0, phi0) in pts:
        f = Fieldline.trace((R0, Z0, phi0), 1, ds, nsteps,
                            stop_at_boundary=False,
                            coordinates='cartesian', angular_units='deg')
        X, Y, Z = f.x[0], f.x[1], f.x[2]
        R = np.hypot(X, Y)
        # pad short/terminated traces with NaN so all share one length
        n = R.shape[0]
        Rp = np.full(nsteps + 1, np.nan); Rp[:n] = R
        Zp = np.full(nsteps + 1, np.nan); Zp[:n] = Z
        R_all.append(Rp); Z_all.append(Zp)
        if phi_ref is None:                      # reference = bundle centre
            phi = np.unwrap(np.arctan2(Y, X))
            phi_ref = np.full(nsteps + 1, np.nan)
            phi_ref[:n] = np.degrees(phi)

    R_all = np.vstack(R_all)                     # (M, nsteps+1)
    Z_all = np.vstack(Z_all)

    # RMS spread about the live centroid at each toroidal step
    alive = np.isfinite(R_all)
    n_alive = alive.sum(axis=0)
    Rc = np.nanmean(R_all, axis=0)
    Zc = np.nanmean(Z_all, axis=0)
    d2 = (R_all - Rc) ** 2 + (Z_all - Zc) ** 2
    sigma = np.sqrt(np.nanmean(d2, axis=0))

    # truncate where the bundle is no longer meaningful (<3 survivors)
    good = n_alive >= 3
    if good.any():
        last = int(np.where(good)[0][-1]) + 1
    else:
        last = 1
    phi_deg = phi_ref[:last]
    sigma = sigma[:last]
    n_alive = n_alive[:last]

    # effective diffusion coefficient from the late half of the trace
    D_eff = float('nan')
    if last > 4:
        h = last // 2
        dphi = np.radians(phi_deg[-1] - phi_deg[h])
        if dphi > 0:
            D_eff = float((sigma[-1] ** 2 - sigma[h] ** 2) / (2.0 * dphi))

    return DiffusionResult(
        label=label or f'R={seed[0]:.3f}',
        phi_deg=phi_deg, sigma=sigma, n_alive=n_alive,
        seed=seed, eps=eps, D_eff=D_eff)
