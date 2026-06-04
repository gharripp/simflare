#!/usr/bin/env python3
# this script makes the data for the QS vs rotational transform plot
# for the perturbed stellarators

from scipy.optimize import fsolve, least_squares, root_scalar
import sys
import os
from pathlib import Path
import numpy as np
from numpy.random import Generator, PCG64DXSM, SeedSequence
from simsopt._core import load
from simsopt.geo import SurfaceXYZTensorFourier, BoozerSurface, CurveXYZFourierSymmetries, CurveLength, Volume, GaussianSampler, CurvePerturbed, PerturbationSample
from simsopt.field import BiotSavart, Coil
from simsopt._core import load, save
from simsopt.configs import get_ncsx_data
from simsopt.field import (BiotSavart, InterpolatedField, coils_via_symmetries, SurfaceClassifier,
                                   particles_to_vtk, compute_fieldlines, LevelsetStoppingCriterion, plot_poincare_data)
from simsopt.geo import SurfaceRZFourier, curves_to_vtk, SurfaceXYZTensorFourier
from simsopt.util import in_github_actions, proc0_print, comm_world
import time
from pathlib import Path
from star_lite_design.utils.periodicfieldline import PeriodicFieldLine

try:
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank = comm.rank
    size = comm.size

except ImportError:
    comm = None
    size = 1
    rank = 0

def evaluate_at_phi(curve, phi, tol=1e-10):
    # map phi to [0, 1)
    phi += np.ceil(-phi)

    def curve_val(theta):
        return curve.gamma_pure(curve.x, np.array([theta]))[0]

    def theta2phi(theta_in, phi0):
        xyz = curve_val(theta_in)
        angle = np.atan2(xyz[1], xyz[0]) / (2 * np.pi) - phi0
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




proc0_print("==========================================")

p = Path(sys.argv[1])
dat = load(p)
[boozer_surfaces, iota_Gs, axes, xpoints, _] = dat

# --- interior Poincare seeds: axis -> X-point ---
nfp = xpoints[0].curve.nfp
_surface = boozer_surfaces[0].surface
_surf = SurfaceXYZTensorFourier(
    mpol=_surface.mpol, ntor=_surface.ntor,
    quadpoints_phi=np.linspace(0, 1, 32, endpoint=False),
    quadpoints_theta=np.linspace(0, 1, 32, endpoint=False),
    nfp=nfp, stellsym=_surface.stellsym)
_surf.fit_to_curve(axes[0].curve, 0.45, flip_theta=False)
_sc = SurfaceClassifier(_surf, h=0.05, p=2)

_phis = np.linspace(0, 0.499999/2., 9) * 2 * np.pi
_Ra = axes[0].curve.gamma()[0][0]; _Za = axes[0].curve.gamma()[0][2]
_Rx = xpoints[0].curve.gamma()[0][0]; _Zx = xpoints[0].curve.gamma()[0][2]

# interior: axis -> X-point
_R0 = np.linspace(_Ra, _Rx, 8)
_Z0 = np.linspace(_Za, _Zx, 8)
try:
    t1 = time.time()
    _, _hits = compute_fieldlines(
        boozer_surfaces[0].biotsavart, _R0, _Z0, tmax=1e4, tol=1e-9,
        phis=_phis, stopping_criteria=[LevelsetStoppingCriterion(_sc.dist)], comm=comm_world)
    t2 = time.time()
    proc0_print(f"  axis->xp {t2-t1:.1f}s, hits/seed: " +' '.join(str(h.shape[0]) for h in _hits))

    for i in range(len(_phis)):
        rows = np.zeros((0, 4))
        for j in range(len(_hits)):
            toadd = _hits[j][np.where(_hits[j][:, 1] == i)[0], 2:]
            toadd = np.concatenate((j*np.ones((toadd.shape[0], 1)), toadd), axis=1)
            rows = np.concatenate((rows, toadd), axis=0)
        np.savetxt(p.parent / f'poincare_interior_{i}.txt', rows, comments='', delimiter=',')
except Exception as e:
    proc0_print(f"  skipped interior (axis->xp): {type(e).__name__}: {e}")

# interior: axis -> origin
_R0 = np.linspace(_Ra, 1e-3, 8)
_Z0 = np.linspace(_Za, 0.0, 8)
try:
    t1 = time.time()
    _, _hits = compute_fieldlines(
        boozer_surfaces[0].biotsavart, _R0, _Z0, tmax=1e4, tol=1e-9,
        phis=_phis, stopping_criteria=[LevelsetStoppingCriterion(_sc.dist)], comm=comm_world)
    t2 = time.time()
    proc0_print(f"  axis->origin {t2-t1:.1f}s, hits/seed: " +' '.join(str(h.shape[0]) for h in _hits))

    for i in range(len(_phis)):
        rows = np.zeros((0, 4))
        for j in range(len(_hits)):
            toadd = _hits[j][np.where(_hits[j][:, 1] == i)[0], 2:]
            toadd = np.concatenate((j*np.ones((toadd.shape[0], 1)), toadd), axis=1)
            rows = np.concatenate((rows, toadd), axis=0)
        np.savetxt(p.parent / f'poincare_inward_{i}.txt', rows, comments='', delimiter=',')
except Exception as e:
    proc0_print(f"  skipped interior (axis->origin): {type(e).__name__}: {e}")

for phi_idx, alpha in enumerate(np.linspace(0, 0.499999/2., 9)):
    axis = axes[0].curve
    surface = boozer_surfaces[0].surface
    coils = boozer_surfaces[0].biotsavart.coils
    xtop = xpoints[0].curve

    import logging
    from pyoculus.fields import SimsoptBfield
    from pyoculus.solvers import FixedPoint, Manifold
    from pyoculus.maps import CylindricalBfieldSection
    import matplotlib
    import matplotlib.pyplot as plt
    matplotlib.use("Agg")   # required on headless cluster
    
    
    logging.basicConfig(level=logging.INFO)
    simsoptfield = SimsoptBfield.from_coils(coils, Nfp=2, interpolate=False)
    
    axyz, success = evaluate_at_phi(axis, alpha)
    if not success:
        continue
    
    print(alpha, phi_idx)
    aRZ = [np.sqrt(axyz[0]**2+axyz[1]**2), axyz[2]]
    fieldmap = CylindricalBfieldSection.without_axis(simsoptfield, guess=aRZ, rtol=1e-10, phi0=alpha*2*np.pi)
    
    fp_x1 = FixedPoint(fieldmap)
    xxyz, success = evaluate_at_phi(xtop, alpha)
    if not success:
        continue

    xRZ = [np.sqrt(xxyz[0]**2 + xxyz[1]**2), xxyz[2]]
    fp_x1.find(1, guess=xRZ)
    
    fp_x2 = FixedPoint(fieldmap)
    xxyz, success = evaluate_at_phi(xtop, -alpha)
    if not success:
        continue


    xRZ = [np.sqrt(xxyz[0]**2 + xxyz[1]**2), -xxyz[2]]
    fp_x2.find(1, guess=xRZ)
    
    fp_o = FixedPoint(fieldmap)
    oxyz, success = evaluate_at_phi(axis, alpha)
    if not success:
        continue

    oRZ = [np.sqrt(oxyz[0]**2 + oxyz[1]**2), oxyz[2]]
    fp_o.find(1, guess=oRZ)
    
    for lab,fp in [('top',fp_x1), ('bot',fp_x2)]:
        for sign in ['+', '-']:
            try:
                manifold = Manifold(fieldmap, fp, None, sign, sign, True)
                manifold.compute(eps_s = 1e-3, eps_u = 1e-3, 
                        nint_s = 7, 
                        nint_u = 7, 
                        neps_s = 30, 
                        neps_u = 30)
                np.savetxt(p.parent / f'manifold1_{lab}_{sign}_{phi_idx}.txt',manifold.stable   )
                np.savetxt(p.parent / f'manifold2_{lab}_{sign}_{phi_idx}.txt',manifold.unstable )
            except Exception as e:
                print(f"manifold compute failed lab={lab} sign={sign}: {type(e).__name__}: {e}")
