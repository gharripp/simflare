"""X-point classification from the on-axis tangent (monodromy) map.

Faithful extraction of the classification math from Andrew's vendored
`workflows/manifolds/mk_manifolds.py` — pure functions only (no IO). Classifies a
fixed-point curve (snowflake `M=I` / hyperbolic / parabolic / elliptic) from its
field-line return map linearised (and, where needed, expanded to second order) in
the meridional ``(R, Z)`` plane, and returns the invariant leg directions.

The numerics (`_on_axis_field_data`, `_integrate_monodromy`, `_integrate_T`,
`_snowflake_directions`, `classify_xpoint`) are byte-for-byte Andrew's; only the
top-level script `compute` was renamed `classify_xpoint` and the inline
`CurveRZFourier` fit lifted into `fit_xpoint_curve`.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import root_scalar
from scipy.integrate import solve_ivp
from simsopt.geo import CurveRZFourier


def _curve_xyz(curve, theta):
    """Cartesian point on a curve at parameter *theta*, curve-class agnostic.

    star_lite PeriodicFieldLine curves (CurveXYZFourierSymmetries) expose the jax
    ``gamma_pure``; bare simsopt ``CurveRZFourier`` (older archives like
    designA_after_scaled) do not, but every simsopt Curve has ``gamma_impl``.
    Using gamma_pure when present keeps the modern path byte-identical."""
    if hasattr(curve, 'gamma_pure'):
        return np.asarray(curve.gamma_pure(curve.x, np.array([theta]))[0])
    out = np.zeros((1, 3))
    curve.gamma_impl(out, np.array([float(theta)]))
    return out[0]


def evaluate_at_phi(curve, phi, tol=1e-10):
    # map phi to [0, 1)
    phi += np.ceil(-phi)

    def curve_val(theta):
        return _curve_xyz(curve, theta)

    def theta2phi(theta_in, phi0):
        xyz = curve_val(theta_in)
        angle = np.arctan2(xyz[1], xyz[0]) / (2 * np.pi) - phi0
        angle += np.ceil(-angle)
        return angle

    def fun(theta):
        # if theta is exactly 1, then override the rest. hacky.
        if theta == 1.:
            return 1. - phi_prime
        angle = theta2phi(theta, phi0)
        return angle - phi_prime

    xyz0 = curve_val(0.)
    phi0 = np.arctan2(xyz0[1], xyz0[0]) / (2 * np.pi)
    phi_prime = phi - phi0
    phi_prime += np.ceil(-phi_prime)

    result = root_scalar(fun, bracket=[0, 1.])
    conv = result.converged

    # check that the result is accurate by dotting with something orthogonal to the angle
    xyz = curve_val(result.root)
    R = np.sqrt(xyz[0]**2 + xyz[1]**2)
    c = np.cos(2 * np.pi * phi)
    s = np.sin(2 * np.pi * phi)
    accurate = np.abs(-s * xyz[0] + c * xyz[1]) / R < tol
    success = conv and accurate

    return xyz, success


def _on_axis_field_data(axis, magnetic_field, phi, need_hessian):
    """
    Evaluate, at the axis point with curve parameter ``phi``, the quantities needed
    to linearize (and, optionally, to expand to second order) the field-line return
    map in the meridional ``(R, Z)`` plane.
    """
    ind = np.array([phi])
    pt = np.zeros((1, 3))
    axis.gamma_impl(pt, ind)
    magnetic_field.set_points(pt)
    xyz = pt.flatten()

    c = np.cos(2 * np.pi * phi)
    s = np.sin(2 * np.pi * phi)
    R = np.sqrt(xyz[0]**2 + xyz[1]**2)

    B = magnetic_field.B().flatten()
    GradB = magnetic_field.dB_by_dX().reshape((3, 3))

    # First derivatives of each Cartesian component w.r.t. (R, Z)
    dBdR = c * GradB[0, :] + s * GradB[1, :]   # dB_q/dR for q in {x, y, z}
    dBdZ = GradB[2, :]                          # dB_q/dZ

    # Cylindrical components and their first (R, Z) derivatives
    BR = c * B[0] + s * B[1]
    Bp = -s * B[0] + c * B[1]
    BZ = B[2]
    BR_R = c * dBdR[0] + s * dBdR[1]; BR_Z = c * dBdZ[0] + s * dBdZ[1]
    Bp_R = -s * dBdR[0] + c * dBdR[1]; Bp_Z = -s * dBdZ[0] + c * dBdZ[1]
    BZ_R = dBdR[2];                    BZ_Z = dBdZ[2]

    # Quotient h = N/D and its (R, Z) derivatives, up to the order we need.
    def quot(N, N_R, N_Z, D, D_R, D_Z,
             N_RR=None, N_RZ=None, N_ZZ=None, D_RR=None, D_RZ=None, D_ZZ=None):
        h = N / D
        hR = (N_R * D - N * D_R) / D**2
        hZ = (N_Z * D - N * D_Z) / D**2
        if N_RR is None:
            return h, hR, hZ, None, None, None
        hRR = ((N_RR * D - N * D_RR) * D - 2 * (N_R * D - N * D_R) * D_R) / D**3
        hZZ = ((N_ZZ * D - N * D_ZZ) * D - 2 * (N_Z * D - N * D_Z) * D_Z) / D**3
        w = N_R * D - N * D_R
        w_Z = N_RZ * D + N_R * D_Z - N_Z * D_R - N * D_RZ
        hRZ = (w_Z * D - 2 * w * D_Z) / D**3
        return h, hR, hZ, hRR, hRZ, hZZ

    if not need_hessian:
        h, hR, hZ, _, _, _ = quot(BR, BR_R, BR_Z, Bp, Bp_R, Bp_Z)
        h2, h2R, h2Z, _, _, _ = quot(BZ, BZ_R, BZ_Z, Bp, Bp_R, Bp_Z)
        A = np.array([[h + R * hR, R * hZ],
                      [h2 + R * h2R, R * h2Z]])
        return R, A, None

    # Second derivatives of each Cartesian component w.r.t. (R, Z)
    d2B = magnetic_field.d2B_by_dXdX().reshape((3, 3, 3))
    d2RR = c * c * d2B[0, 0, :] + 2 * c * s * d2B[0, 1, :] + s * s * d2B[1, 1, :]
    d2RZ = c * d2B[0, 2, :] + s * d2B[1, 2, :]
    d2ZZ = d2B[2, 2, :]

    BR_RR = c * d2RR[0] + s * d2RR[1]; BR_RZ = c * d2RZ[0] + s * d2RZ[1]; BR_ZZ = c * d2ZZ[0] + s * d2ZZ[1]
    Bp_RR = -s * d2RR[0] + c * d2RR[1]; Bp_RZ = -s * d2RZ[0] + c * d2RZ[1]; Bp_ZZ = -s * d2ZZ[0] + c * d2ZZ[1]
    BZ_RR = d2RR[2];                    BZ_RZ = d2RZ[2];                    BZ_ZZ = d2ZZ[2]

    h, hR, hZ, hRR, hRZ, hZZ = quot(BR, BR_R, BR_Z, Bp, Bp_R, Bp_Z,
                                    BR_RR, BR_RZ, BR_ZZ, Bp_RR, Bp_RZ, Bp_ZZ)
    h2, h2R, h2Z, h2RR, h2RZ, h2ZZ = quot(BZ, BZ_R, BZ_Z, Bp, Bp_R, Bp_Z,
                                          BZ_RR, BZ_RZ, BZ_ZZ, Bp_RR, Bp_RZ, Bp_ZZ)

    A = np.array([[h + R * hR, R * hZ],
                  [h2 + R * h2R, R * h2Z]])
    Hg = np.zeros((2, 2, 2))
    # g_p = R * (B_p^cyl / B_phi), so the explicit factor R produces these terms.
    Hg[0, 0, 0] = 2 * hR + R * hRR
    Hg[0, 0, 1] = Hg[0, 1, 0] = hZ + R * hRZ
    Hg[0, 1, 1] = R * hZZ
    Hg[1, 0, 0] = 2 * h2R + R * h2RR
    Hg[1, 0, 1] = Hg[1, 1, 0] = h2Z + R * h2RZ
    Hg[1, 1, 1] = R * h2ZZ
    return R, A, Hg


def _snowflake_directions(T):
    """
    Given the symmetric vector-valued quadratic form ``Q_i(v) = sum_{j,k} T[i,j,k] v_j v_k``
    that is the leading (second order) part of the return map ``v -> v + Q(v)`` about a
    fixed point whose linearization is the identity, find the invariant ray directions.
    """
    a0 = T[0, 0, 0]; a1 = 2 * T[0, 0, 1]; a2 = T[0, 1, 1]
    b0 = T[1, 0, 0]; b1 = 2 * T[1, 0, 1]; b2 = T[1, 1, 1]

    def f(t):
        c = np.cos(t); s = np.sin(t)
        return -b0 * c**3 + (a0 - b1) * c**2 * s + (a1 - b2) * c * s**2 + a2 * s**3

    # Robustly bracket-and-bisect the cubic over [0, pi) (avoids the tan(t) singularity).
    N = 4000
    grid = np.linspace(0.0, np.pi, N, endpoint=False)
    step = np.pi / N
    roots = []
    for t0 in grid:
        t1 = t0 + step
        f0 = f(t0); f1 = f(t1)
        if f0 == 0.0:
            roots.append(t0)
        elif f0 * f1 < 0.0:
            lo, hi, flo = t0, t1, f0
            for _ in range(80):
                mid = 0.5 * (lo + hi); fm = f(mid)
                if flo * fm <= 0.0:
                    hi = mid
                else:
                    lo, flo = mid, fm
            roots.append(0.5 * (lo + hi))
    # Deduplicate (lines repeating mod pi or coincident near the boundary)
    roots = sorted(roots)
    uniq = []
    for r in roots:
        if not any(abs(r - q) < 1e-7 or abs(abs(r - q) - np.pi) < 1e-7 for q in uniq):
            uniq.append(r)
    line_angles = np.array(uniq)
    return line_angles, _rays_from_line_angles(np.array(uniq))


def _rays_from_line_angles(line_angles):
    """Two opposite unit (dR, dZ) rays per invariant-line angle."""
    directions = []
    for t in line_angles:
        directions.append([np.cos(t), np.sin(t)])
        directions.append([np.cos(t + np.pi), np.sin(t + np.pi)])
    return np.array(directions)


def _integrate_monodromy(curve, field, nfp):
    """Integrate the (2,2) tangent (monodromy) map over one field period."""
    def rhs(t, y):
        _, A, _ = _on_axis_field_data(curve, field, t, need_hessian=False)
        return (2 * np.pi * (A @ y.reshape((2, 2)))).flatten()
    sol = solve_ivp(rhs, [0.0, 1.0 / nfp], np.eye(2).flatten(),
                    rtol=1e-12, atol=1e-12, method='RK45')
    return sol.y[:, -1].reshape((2, 2))


def _integrate_T(curve, field, nfp):
    """Second-order return-map tensor T(2,2,2) over one field period."""
    def rhs_full(t, y):
        _, A, Hg = _on_axis_field_data(curve, field, t, need_hessian=True)
        Mt = y[:4].reshape((2, 2))
        dM = 2 * np.pi * (A @ Mt)
        Minv = np.linalg.inv(Mt)
        dT = np.zeros((2, 2, 2))
        for pp in range(2):
            inner = Mt.T @ Hg[pp] @ Mt
            for ii in range(2):
                dT[ii] += np.pi * Minv[ii, pp] * inner
        return np.concatenate([dM.flatten(), dT.flatten()])
    y0 = np.concatenate([np.eye(2).flatten(), np.zeros(8)])
    sol2 = solve_ivp(rhs_full, [0.0, 1.0 / nfp], y0, rtol=1e-12, atol=1e-12, method='RK45')
    return sol2.y[4:, -1].reshape((2, 2, 2))


def fit_xpoint_curve(xpoint_curve, order: int = 16, nfp: int = 2, stellsym: bool = False):
    """Least-squares fit a ``CurveRZFourier`` to a PeriodicFieldLine X-point curve.

    Mirrors the inline fit in the vendored mk_manifolds.py (order 16, nfp 2,
    non-stellsym, on a 2*order+1 quadpoint grid over [0, 0.5)).
    """
    quadpoints = np.linspace(0, 0.5, 2 * order + 1, endpoint=False)
    XYZ = []
    for phi in quadpoints:
        xyz, success = evaluate_at_phi(xpoint_curve, phi)
        assert success
        XYZ.append(xyz)
    xpoint_RZ = CurveRZFourier(quadpoints, order, nfp, stellsym)
    xpoint_RZ.least_squares_fit(XYZ)
    return xpoint_RZ


def classify_xpoint(axis, magnetic_field, tol=1e-5):
    """
    Classify the on-axis tangent (monodromy) map of a magnetic axis over one field period
    and return the corresponding invariant data. Copied from
    simsopt.field.magnetic_axis_helpers so this script has no external dependency on it.
    """
    assert type(axis) is CurveRZFourier
    nfp = axis.nfp

    M = _integrate_monodromy(axis, magnetic_field, nfp)
    tr = M[0, 0] + M[1, 1]

    # Standardized classification output; only 'type' and 'legs' are consumed
    # downstream — the rest aid reuse/inspection.
    res = {'type': None, 'M': M, 'eigenvalues': np.linalg.eig(M)[0],
           'iota': None, 'line_angles': None, 'directions': None, 'c': None, 'T': None,
           'sigma': None, 'D': None}

    # ---- Classify. ----
    if np.abs(M - np.eye(2)).max() < tol:
        case = 'snowflake'
    elif np.abs(M + np.eye(2)).max() < tol:
        raise ValueError(
            "On-axis tangent map is -Identity; this degenerate case is not supported "
            "(only the +Identity 'snowflake' case is handled).")
    elif np.abs(tr) < 2.0 - tol:
        case = 'elliptic'
    elif np.abs(tr) > 2.0 + tol:
        case = 'hyperbolic'
    else:
        case = 'parabolic'
    res['type'] = case

    if case == 'elliptic':
        evals = res['eigenvalues']
        res['iota'] = np.arctan2(np.imag(evals[0]), np.real(evals[0])) * nfp / (2 * np.pi)
    elif case == 'hyperbolic':
        evals, evecs = np.linalg.eig(M)
        evals = np.real(evals)
        evecs = np.real(evecs)
        iu = int(np.argmax(np.abs(evals)))   # |lambda| > 1 : unstable manifold
        is_ = 1 - iu                          # |lambda| < 1 : stable manifold
        vu = evecs[:, iu] / np.linalg.norm(evecs[:, iu])
        vs = evecs[:, is_] / np.linalg.norm(evecs[:, is_])
        # eigenvalues ordered [unstable, stable] to match the line ordering
        res['eigenvalues'] = np.array([evals[iu], evals[is_]])
        res['line_angles'] = np.array([np.arctan2(vu[1], vu[0]),
                                       np.arctan2(vs[1], vs[0])])
        res['directions'] = _rays_from_line_angles(res['line_angles'])

    elif case == 'parabolic':
        lam = float(np.sign(tr))            # repeated eigenvalue +-1
        res['eigenvalues'] = np.array([lam, lam])
        K = M - lam * np.eye(2)             # rank 1; its kernel is the invariant direction
        a, b = K[0, 0], K[0, 1]
        c, d = K[1, 0], K[1, 1]
        if abs(a) + abs(b) >= abs(c) + abs(d):
            v = np.array([b, -a])
        else:
            v = np.array([d, -c])
        n = np.linalg.norm(v)
        v = v / n if n > 0 else np.array([1.0, 0.0])
        res['line_angles'] = np.array([np.arctan2(v[1], v[0])])
        res['directions'] = _rays_from_line_angles(res['line_angles'])
        res['T'] = _integrate_T(axis, magnetic_field, nfp)
        # Jordan/cusp data. In the frame x = xi*v + eta*u (u = unit normal to v)
        # the jet reads xi' = xi + sigma*eta + ..., eta' = eta + D*xi^2 + ...
        # (det M = 1 => K^2 = 0, so Im K is along v and sigma = v.(K u) is the
        # Jordan shear). The leading local model is the interpolating Hamiltonian
        #   H(xi, eta) = (sigma/2) eta^2 - (D/3) xi^3,
        # whose zero level set is the separatrix: the semicubical (cusp) curve
        # eta = +-sqrt(2D/(3 sigma)) xi^(3/2) on the side sign(xi) = sign(sigma*D).
        u_n = np.array([-v[1], v[0]])
        res['sigma'] = float(v @ (K @ u_n))
        Qvv = np.array([sum(res['T'][i, j, k] * v[j] * v[k]
                            for j in range(2) for k in range(2)) for i in range(2)])
        res['D'] = float(u_n @ Qvv)

    else:  # snowflake (M = +I): integrate the second-order return map.
        T = _integrate_T(axis, magnetic_field, nfp)
        line_angles, directions = _snowflake_directions(T)
        res['line_angles'] = line_angles
        res['directions'] = directions
        res['T'] = T

    # Second-order radial coefficient c = Q(v).v per ray (snowflake & parabolic).
    if res['T'] is not None:
        cs = []
        for v in res['directions']:
            Qv = np.array([sum(res['T'][i, j, k] * v[j] * v[k]
                               for j in range(2) for k in range(2)) for i in range(2)])
            cs.append(float(np.dot(Qv, v)))
        res['c'] = np.array(cs)

    return res


def print_fixed_point_info(name, res):
    """Print the fixed-point classification to the console, using classify_xpoint()'s
    output (res) only."""
    M = res['M']
    tr = float(M[0, 0] + M[1, 1])
    det = float(np.linalg.det(M))
    print(f"==================== {name} ====================")
    print(f"  monodromy M = [[{M[0,0]:+.6f}, {M[0,1]:+.6f}], [{M[1,0]:+.6f}, {M[1,1]:+.6f}]]")
    print(f"  trace(M) = {tr:+.8f}    det(M) = {det:+.8f}")
    print(f"  eigenvalues = {np.array2string(np.asarray(res['eigenvalues']), precision=6)}")

    if res['type'] == 'snowflake':
        line_angles = res['line_angles']
        print(f"  type: SNOWFLAKE (M = I)")
        print(f"  invariant lines: {len(line_angles)}   rays (legs): {len(res['directions'])}")
        for li, t in enumerate(line_angles):
            c = res['c'][2 * li]          # c = Q(v).v for the +ray of this line
            print(f"    line {np.degrees(t):+7.2f} deg   c = {c:+.4e}   "
                  f"({'unstable' if c > 0 else 'stable'})")
    elif res['type'] == 'hyperbolic':
        lam_u, lam_s = res['eigenvalues']            # ordered [unstable, stable]
        au, as_ = np.degrees(res['line_angles'])     # ordered [unstable, stable]
        print(f"  type: HYPERBOLIC")
        print(f"  invariant lines: 2   rays (legs): 4")
        print(f"    unstable: eigenvalue {lam_u:+.6f}  angle {au:+.2f} deg")
        print(f"    stable:   eigenvalue {lam_s:+.6f}  angle {as_:+.2f} deg")
    elif res['type'] == 'parabolic':
        lam = res['eigenvalues'][0]
        ang = np.degrees(res['line_angles'][0])
        print(f"  type: PARABOLIC (repeated eigenvalue {lam:+.0f})")
        print(f"  invariant lines: 1   rays (legs): 2   angle {ang:+.2f} deg")
        sig, D = res['sigma'], res['D']
        print(f"  Jordan shear sigma = {sig:+.4e}   cusp coefficient D = {D:+.4e}")
        if sig != 0.0 and D / sig > 0:
            print(f"  separatrix eta = +-{np.sqrt(2 * D / (3 * sig)):.4e} * xi^(3/2)"
                  f"   (cusp on the xi > 0 side)")
        elif sig != 0.0:
            print(f"  separatrix eta = +-{np.sqrt(-2 * D / (3 * sig)):.4e} * (-xi)^(3/2)"
                  f"   (cusp on the xi < 0 side)")
    else:  # elliptic
        print(f"  type: ELLIPTIC")
        print(f"  rotational transform iota = {res['iota']:+.6f}")
