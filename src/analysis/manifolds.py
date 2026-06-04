"""Flux surfaces and X-point manifold legs from a simsopt design field.

Works directly on the ``BiotSavart`` field stored in a simsopt design JSON — no
HINT / VMEC step.  Two products, both recorded on a set of toroidal planes that
span the half field period (so they tile into a 3x3 grid like the
``flare_analysis`` Poincare / connection-length plots):

* **Flux surfaces** — vacuum field-line punctures traced with simsopt's
  ``compute_fieldlines`` (one trace records all planes), seeded along the
  axis -> X-point line and axis -> origin line.
* **Manifold legs** — pyoculus ``FixedPoint`` + ``Manifold`` on a
  ``CylindricalBfieldSection`` built at each plane, following Andrew's
  ``workflows/various/pyoculus_andrew.py`` recipe.

The toroidal-plane geometry of the X-points / axis is taken from the
``PeriodicFieldLine`` curves saved in the archive (``curve_rz_at_phi`` solves
for the curve parameter whose cylindrical angle matches the requested plane).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import root_scalar


# ──────────────────────────────────────────────────────────────────────────────
# archive geometry helpers
# ──────────────────────────────────────────────────────────────────────────────
def axis_and_xpoint_curves(raw: list):
    """Return ``(axis_curve, xpoint_curve)`` from a loaded design archive.

    Star_Lite archives serialise as ``[boozer_surfaces, iota_Gs, axes, xpoints,
    _]`` (see ``workflows/various/pyoculus_andrew.py``); both ``axes`` and
    ``xpoints`` are lists of ``PeriodicFieldLine``.  Falls back to scanning for
    ``PeriodicFieldLine`` objects if the positional layout differs.
    """
    try:
        axes, xpoints = raw[2], raw[3]
        return axes[0].curve, xpoints[0].curve
    except Exception:
        pfls = [o for item in raw for o in (item if isinstance(item, (list, tuple)) else [item])
                if type(o).__name__ == 'PeriodicFieldLine']
        if len(pfls) < 2:
            raise ValueError('could not locate axis + X-point PeriodicFieldLine curves in archive')
        return pfls[0].curve, pfls[1].curve


def curve_rz_at_phi(curve, phi_turns: float, tol: float = 1e-9) -> tuple[np.ndarray, bool]:
    """``((R, Z), success)`` [m] of a closed field-line curve at toroidal angle.

    *phi_turns* is the angle in turns (i.e. ``phi / 2pi``).  Solves for the curve
    parameter ``theta`` whose cylindrical angle equals ``2*pi*phi_turns`` (ported
    from Andrew's ``evaluate_at_phi``; more accurate than nearest-sample lookup).
    """
    phi = float(phi_turns)
    phi += np.ceil(-phi)

    def curve_val(theta):
        return curve.gamma_pure(curve.x, np.array([theta]))[0]

    xyz0 = curve_val(0.0)
    phi0 = np.arctan2(xyz0[1], xyz0[0]) / (2 * np.pi)
    phi_prime = phi - phi0
    phi_prime += np.ceil(-phi_prime)

    def fun(theta):
        if theta == 1.0:
            return 1.0 - phi_prime
        xyz = curve_val(theta)
        angle = np.arctan2(xyz[1], xyz[0]) / (2 * np.pi) - phi0
        angle += np.ceil(-angle)
        return angle - phi_prime

    result = root_scalar(fun, bracket=[0, 1.0])
    xyz = curve_val(result.root)
    R = np.hypot(xyz[0], xyz[1])
    c, s = np.cos(2 * np.pi * phi), np.sin(2 * np.pi * phi)
    accurate = abs(-s * xyz[0] + c * xyz[1]) / R < tol
    return np.array([R, xyz[2]]), bool(result.converged and accurate)


def half_period_planes(nfp: int, n_phi: int = 9) -> np.ndarray:
    """``n_phi`` toroidal angles (in turns) over the half field period [0, 1/(2*nfp))."""
    half = 0.5 / nfp
    return np.linspace(0.0, half * 0.999998, n_phi)


# ──────────────────────────────────────────────────────────────────────────────
# flux surfaces (vacuum field-line punctures)
# ──────────────────────────────────────────────────────────────────────────────
def trace_flux_surfaces(biotsavart, axis_curve, surf, phis_turns,
                        *, start_rz=None, target_rz=None, n_surf: int = 8,
                        tmax: float = 1e4, tol: float = 1e-9,
                        fit_frac: float = 0.45) -> list[np.ndarray]:
    """Trace ``n_surf`` field lines along a seed line, recording punctures.

    Seeds are linearly spaced from *start_rz* (the magnetic axis if not given) to
    *target_rz* (the X-point if given, else the origin).  Pass ``start_rz`` at the
    X-point and ``target_rz`` beyond it to sample the separatrix / SOL band.  A
    ``SurfaceClassifier`` fit around the axis (radius *fit_frac*) bounds the trace.
    Returns a list (one entry per plane in *phis_turns*) of ``(M, 2)`` arrays of
    ``(R, Z)`` punctures [m].
    """
    from simsopt.geo import SurfaceXYZTensorFourier, SurfaceClassifier
    from simsopt.field import compute_fieldlines, LevelsetStoppingCriterion
    from simsopt.util import comm_world

    nfp = surf.nfp
    sc_surf = SurfaceXYZTensorFourier(
        mpol=surf.mpol, ntor=surf.ntor,
        quadpoints_phi=np.linspace(0, 1, 32, endpoint=False),
        quadpoints_theta=np.linspace(0, 1, 32, endpoint=False),
        nfp=nfp, stellsym=surf.stellsym)
    sc_surf.fit_to_curve(axis_curve, fit_frac, flip_theta=False)
    sc = SurfaceClassifier(sc_surf, h=0.05, p=2)

    R_s, Z_s = (start_rz if start_rz is not None
                else (axis_curve.gamma()[0][0], axis_curve.gamma()[0][2]))
    R_t, Z_t = (target_rz if target_rz is not None else (1e-3, 0.0))
    R0 = np.linspace(R_s, R_t, n_surf)
    Z0 = np.linspace(Z_s, Z_t, n_surf)

    phis = list(np.asarray(phis_turns) * 2 * np.pi)
    _, hits = compute_fieldlines(
        biotsavart, R0, Z0, tmax=tmax, tol=tol, phis=phis,
        stopping_criteria=[LevelsetStoppingCriterion(sc.dist)], comm=comm_world)

    # res_phi_hits rows: [t, idx, x, y, z]; idx>=0 selects the plane index.
    per_phi: list[np.ndarray] = []
    for i in range(len(phis)):
        rows = []
        for h in hits:
            sel = h[np.where(h[:, 1] == i)[0], 2:5]   # (x, y, z)
            if sel.size:
                rows.append(np.column_stack([np.hypot(sel[:, 0], sel[:, 1]), sel[:, 2]]))
        per_phi.append(np.vstack(rows) if rows else np.empty((0, 2)))
    return per_phi


# ──────────────────────────────────────────────────────────────────────────────
# manifold legs (pyoculus)
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class PlaneManifolds:
    """Manifold legs at one toroidal plane.

    ``legs`` maps a label (``f'{xlabel}_{sign}_{stable|unstable}'``) to an
    ``(N, 2)`` array of ``(R, Z)`` points [m].  ``fixed_points`` maps each
    X-point label (``'top'`` / ``'bot'``) to its converged ``(R, Z)``.
    """
    phi_turns: float
    legs: dict = field(default_factory=dict)
    fixed_points: dict = field(default_factory=dict)


def compute_manifold_legs(mf, nfp: int, phi_turns: float,
                          axis_rz, xpoint_rzs: dict,
                          *, eps: float = 1e-3, nint: int = 7, neps: int = 30,
                          rtol: float = 1e-10) -> PlaneManifolds:
    """Stable/unstable manifold legs of each X-point at one toroidal plane.

    *mf* is any simsopt ``MagneticField`` (``BiotSavart`` or ``MagneticFieldSum``).
    *axis_rz* seeds the section's axis search; *xpoint_rzs* maps a label
    (e.g. ``'top'``, ``'bot'``) to an ``(R, Z)`` guess for that X-point.  Both
    ``+`` and ``-`` eigenvector directions are grown for each X-point.  Failures
    on individual legs are caught and skipped so one bad plane never aborts the run.
    """
    from pyoculus.fields import SimsoptBfield
    from pyoculus.maps import CylindricalBfieldSection
    from pyoculus.solvers import FixedPoint, Manifold

    field_ = SimsoptBfield(nfp, mf, interpolate=False)
    section = CylindricalBfieldSection.without_axis(
        field_, guess=list(axis_rz), rtol=rtol, phi0=phi_turns * 2 * np.pi)

    out = PlaneManifolds(phi_turns=phi_turns)
    for xlabel, xrz in xpoint_rzs.items():
        fp = FixedPoint(section)
        try:
            fp.find(1, guess=list(xrz))
        except Exception:
            continue
        if not fp.successful:
            continue
        out.fixed_points[xlabel] = np.asarray(fp.coords[0])
        for sign in ('+', '-'):
            try:
                manifold = Manifold(section, fp, None, sign, sign, True)
                manifold.compute(eps_s=eps, eps_u=eps,
                                 nint_s=nint, nint_u=nint, neps_s=neps, neps_u=neps)
                out.legs[f'{xlabel}_{sign}_stable'] = np.asarray(manifold.stable)
                out.legs[f'{xlabel}_{sign}_unstable'] = np.asarray(manifold.unstable)
            except Exception as e:  # noqa: BLE001 — one leg failing must not abort
                print(f'    manifold failed ({xlabel} {sign}): {type(e).__name__}: {e}')
    return out
