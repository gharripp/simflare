"""
VariableOrigamiTorusSDF
=======================
A non-axisymmetric torus whose poloidal cross-section is a regular N-gon.
Both the apothem (r) and the z-elongation (kappa) of the cross-section are
Fourier series in the toroidal angle phi, allowing the vessel to be larger /
smaller and taller / flatter at different toroidal positions.

DOF layout (n_modes Fourier modes each for r and kappa):
    params = [R_0, r_0, kappa_0, r_1, ..., r_{n_modes}, kappa_1, ..., kappa_{n_modes}]

  R_0       — mean major radius (torus centreline)
  r_0       — mean cross-section apothem (N-gon inscribed-circle radius)
  kappa_0   — mean z-elongation: z-half-width = r(phi) * kappa(phi), rho-half-width = r(phi)
  r_k       — cosine amplitudes for r(phi) = r_0 + sum_k r_k * cos(k*nfp*phi)
  kappa_k   — cosine amplitudes for kappa(phi) similarly

n_sides and nfp are fixed hyperparameters (not DOFs).

Standalone usage (run directly):
    python 02_origami_sdf.py
  Loads ./output_torus/design_opt_final.json, creates an OrigamiSDF matching
  the fitted torus, and exports VTK to ./output_origami/.
"""

import os
import sys
import numpy as np
import jax
import jax.numpy as jnp
from jax import jit, grad
from simsopt._core import Optimizable, load
from simsopt._core.derivative import Derivative, derivative_dec
from pyevtk.hl import gridToVTK

# Re-use the safe norm helper that already has a custom JVP registered
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from star_lite_design.utils.pillpipevessel import safe_norm2d


# ─────────────────────────────────────────────────────────────
# 2-D regular N-gon SDF  (Inigo Quilez, distfunctions)
# https://iquilezles.org/articles/distfunctions/
# ─────────────────────────────────────────────────────────────

def sdf_ngon2d_batched(qx, qy, apothem, n_sides_f):
    """Vectorized 2-D regular N-gon signed distance function.

    Parameters
    ----------
    qx, qy : (N,) arrays  — 2-D query coordinates
    apothem : scalar or (N,) array  — inscribed-circle radius of the polygon
    n_sides_f : float  — number of polygon sides (kept as float for JAX tracing)

    Returns
    -------
    (N,) array  — positive outside, negative inside, zero on boundary
    """
    an = 2.0 * jnp.pi / n_sides_f          # sector angle
    he = apothem * jnp.tan(jnp.pi / n_sides_f)   # half-edge length

    # ---- fold into first quadrant (use polygon's reflective symmetry) ----
    px_abs = jnp.abs(qx)
    py_abs = jnp.abs(qy)

    # Angle measured from y-axis (matches iquilezles atan(p.x, p.y))
    angle = jnp.arctan2(px_abs, py_abs)

    # Snap to nearest sector midpoint
    bn = (angle % an) - an * 0.5

    rho = safe_norm2d(px_abs, py_abs)
    px_rot = rho * jnp.cos(bn)
    py_rot = rho * jnp.abs(jnp.sin(bn))

    # Shift so the edge midpoint is at the origin; clamp to edge extent
    px_edge = px_rot - apothem
    py_clamped = jnp.clip(py_rot, 0.0, he)

    # Signed distance: positive outside (px_edge > 0), negative inside
    return safe_norm2d(px_edge, py_clamped) * jnp.sign(px_edge)


# ─────────────────────────────────────────────────────────────
# 3-D variable origami torus SDF
# ─────────────────────────────────────────────────────────────

def sdf_variable_origami(pts, params, sign, n_sides_f, nfp_f, n_modes):
    """3-D variable origami torus signed distance function.

    The torus centreline is a circle of radius R_0 in the xy-plane.
    The cross-section at toroidal angle phi is a regular N-gon with:
      apothem  r(phi)     = r_0     + sum_k r_k     * cos(k * nfp * phi)
      z-scale  kappa(phi) = kappa_0 + sum_k kappa_k * cos(k * nfp * phi)

    Elongation is applied by scaling z before applying the N-gon SDF:
      qz_scaled = z / kappa(phi)
    giving a cross-section that is taller than wide when kappa > 1.

    Parameters
    ----------
    pts : (N, 3) array
    params : 1-D array  — [R_0, r_0, kappa_0, r_1, ..., r_{n_modes},
                                                kappa_1, ..., kappa_{n_modes}]
    sign : float  — +1 outside-positive convention (standard usage)
    n_sides_f : float  — number of polygon sides
    nfp_f : float  — number of field periods
    n_modes : int  — number of Fourier harmonics for r and kappa
    """
    R_0    = params[0]
    r_0    = params[1]
    kappa_0 = params[2]
    r_fourier     = params[3          : 3 + n_modes]
    kappa_fourier = params[3 + n_modes: 3 + 2 * n_modes]

    phi = jnp.arctan2(pts[:, 1], pts[:, 0])   # toroidal angle in (-pi, pi]

    # Fourier series (cosines only → stellarator-symmetric)
    # cos(k * nfp * phi) is smooth across the arctan2 branch cut when k*nfp is integer
    r_phi = r_0
    kappa_phi = kappa_0
    for k in range(n_modes):
        harmonic = jnp.cos((k + 1) * nfp_f * phi)
        r_phi     = r_phi     + r_fourier[k]     * harmonic
        kappa_phi = kappa_phi + kappa_fourier[k] * harmonic

    # Poloidal coordinates
    qrho = jnp.sqrt(pts[:, 0] ** 2 + pts[:, 1] ** 2) - R_0
    qz   = pts[:, 2] / kappa_phi    # scale z by 1/kappa for elongation

    return sign * sdf_ngon2d_batched(qrho, qz, r_phi, n_sides_f)


def quadratic_threshold_variable_origami(pts, params, sign, threshold,
                                         n_sides_f, nfp_f, n_modes):
    sls = sdf_variable_origami(pts, params, sign, n_sides_f, nfp_f, n_modes)
    r_0 = params[1]
    kappa_0 = params[2]
    # Soft constraint: apothem must stay positive, kappa must stay positive
    cons_r    = jnp.maximum(-r_0, 0.0) ** 2
    cons_kap  = jnp.maximum(-kappa_0, 0.0) ** 2
    return jnp.mean(jnp.maximum(threshold - sls, 0.0) ** 2) + cons_r + cons_kap


def quadratic_distance_variable_origami(pts, params, sign, threshold,
                                        n_sides_f, nfp_f, n_modes):
    sls = sdf_variable_origami(pts, params, sign, n_sides_f, nfp_f, n_modes)
    mean_value = jnp.mean(sls)
    dvalue = jnp.abs(sls - mean_value)
    return jnp.mean(jnp.maximum(dvalue - threshold, 0.0) ** 2)


# ─────────────────────────────────────────────────────────────
# Optimizable wrapper — mirrors the style of TorusSDF
# ─────────────────────────────────────────────────────────────

class VariableOrigamiTorusSDF(Optimizable):
    """Variable-cross-section origami torus vessel SDF.

    Parameters
    ----------
    R_0 : float  — mean major radius
    r_0 : float  — mean cross-section apothem
    kappa_0 : float  — mean z-elongation (1.0 = circular cross-section)
    r_fourier : list of float  — Fourier cosine amplitudes for r(phi)
    kappa_fourier : list of float  — Fourier cosine amplitudes for kappa(phi)
    n_sides : int  — number of polygon sides (fixed hyperparameter)
    nfp : int  — number of field periods (fixed hyperparameter)
    """

    def __init__(self, R_0, r_0, kappa_0, r_fourier, kappa_fourier,
                 n_sides=6, nfp=2, **kwargs):
        self.n_sides = n_sides
        self.nfp = nfp
        self.n_modes = len(r_fourier)
        assert len(kappa_fourier) == self.n_modes, \
            "r_fourier and kappa_fourier must have the same length"

        x0 = np.array([R_0, r_0, kappa_0] + list(r_fourier) + list(kappa_fourier))
        names = (['R_0', 'r_0', 'kappa_0']
                 + [f'r_{k+1}' for k in range(self.n_modes)]
                 + [f'kappa_{k+1}' for k in range(self.n_modes)])

        super().__init__(depends_on=[], x0=x0, names=names, **kwargs)

        # Bake hyperparameters into closures so JAX can JIT-compile without retracing
        _ns  = float(n_sides)
        _nfp = float(nfp)
        _nm  = self.n_modes

        self.pure = lambda pts, params, sign: \
            sdf_variable_origami(pts, params, sign, _ns, _nfp, _nm)

        self.quadratic_threshold = lambda pts, params, sign, thr: \
            quadratic_threshold_variable_origami(pts, params, sign, thr, _ns, _nfp, _nm)

        self.quadratic_distance = lambda pts, params, sign, thr: \
            quadratic_distance_variable_origami(pts, params, sign, thr, _ns, _nfp, _nm)

    def num_dofs(self):
        return 3 + 2 * self.n_modes

    def eval(self, x, y, z):
        pts = np.stack([x.flatten(), y.flatten(), z.flatten()], axis=-1).astype(np.float32)
        vals = np.array(
            self.pure(pts, self.local_full_x, 1.0).astype(np.float32)
        )
        return vals.reshape(x.shape)

    def to_vtk(self, name, nx=30, ny=30, nz=30):
        R_0 = self.local_full_x[0]
        r_0 = self.local_full_x[1]
        pad = 0.15
        ext_xy = R_0 + r_0 * 1.5 + pad
        ext_z  = r_0 * 1.5 + pad

        xs = np.linspace(-ext_xy, ext_xy, nx).astype(np.float32)
        ys = np.linspace(-ext_xy, ext_xy, ny).astype(np.float32)
        zs = np.linspace(-ext_z,  ext_z,  nz).astype(np.float32)

        X, Y, Z = np.meshgrid(xs, ys, zs, indexing='ij')
        pts = np.stack([X.flatten(), Y.flatten(), Z.flatten()], axis=-1).astype(np.float32)
        D = np.array(
            self.pure(pts, self.local_full_x, 1.0).astype(np.float32).reshape(nx, ny, nz)
        )
        gridToVTK(name, x=xs, y=ys, z=zs, cellData=None, pointData={'sdf': D})


# ─────────────────────────────────────────────────────────────
# Standalone export — run after Stage 1 to visualise the vessel
# ─────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import json
    from simsopt._core import load

    CFG_PATH = os.path.join(os.path.dirname(__file__), 'config.json')
    with open(CFG_PATH) as _f:
        config = json.load(_f)

    STAGE1_OUT = os.path.join(os.path.dirname(__file__), 'output_torus', 'design_opt_final.json')
    if not os.path.exists(STAGE1_OUT):
        print(f"Stage 1 output not found at {STAGE1_OUT}. Using default parameters.")
        r_opt = config['TORUS_R_INIT']
        R_opt = config['TORUS_R0_INIT']
    else:
        data  = load(STAGE1_OUT)
        torus = data[4]
        r_opt, R_opt = float(torus.local_full_x[0]), float(torus.local_full_x[1])
        print(f"Loaded Stage 1 torus: r = {r_opt:.4f} m, R = {R_opt:.4f} m")

    n_modes = config['N_FOURIER_MODES']
    sdf = VariableOrigamiTorusSDF(
        R_0=R_opt,
        r_0=r_opt,
        kappa_0=config['ORIGAMI_KAPPA_INIT'],
        r_fourier=[0.0] * n_modes,
        kappa_fourier=[0.0] * n_modes,
        n_sides=config['N_SIDES'],
        nfp=config['NFP'],
    )

    OUT_DIR = os.path.join(os.path.dirname(__file__), 'output_origami')
    os.makedirs(OUT_DIR, exist_ok=True)
    vtk_path = os.path.join(OUT_DIR, 'origami_vessel_init')
    sdf.to_vtk(vtk_path, nx=40, ny=40, nz=40)
    print(f"Exported initial origami vessel SDF → {vtk_path}.vts")
    print(f"DOFs: {dict(zip(sdf.local_dof_names, sdf.local_full_x))}")
