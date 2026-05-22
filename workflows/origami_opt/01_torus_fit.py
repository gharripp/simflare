"""
Stage 1 — Torus fit optimisation
=================================
Co-optimise the Star_Lite coils together with a smooth torus vessel whose
minor radius (r) and major radius (R) are free degrees of freedom.

The optimizer simultaneously:
  - Maintains quasi-symmetry, target iota values, coil regularity
  - Keeps coils OUTSIDE the torus  (sign = +1)
  - Keeps plasma surfaces and field lines INSIDE the torus  (sign = −1)
  - Maximises the torus size via a soft reward term

Input:  ../convert/designA_after_scaled.json
Output: ./output_torus/design_opt_{j}.json  (j = 0 … 19)
        ./output_torus/design_opt_final.json
"""

import os
import sys
import numpy as np
from scipy.optimize import minimize

from simsopt._core import load, save, Optimizable
from simsopt._core.derivative import Derivative, derivative_dec
from simsopt.field import BiotSavart, Current, coils_via_symmetries
from simsopt.field.coil import ScaledCurrent
from simsopt.geo import (
    SurfaceXYZTensorFourier, BoozerSurface, curves_to_vtk,
    MajorRadius, CurveLength, NonQuasiSymmetricRatio, Iotas,
    CurveCurveDistance, MeanSquaredCurvature, LpCurveCurvature,
    ArclengthVariation, RotatedCurve,
)
from simsopt.objectives import QuadraticPenalty, Weight

import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from star_lite_design.utils.periodicfieldline import PeriodicFieldLine
from star_lite_design.utils.boozer_surface_utils import BoozerResidual
from star_lite_design.utils.modb_on_fieldline import ModBOnFieldLine
from star_lite_design.utils.current_bound import CurrentBound
from star_lite_design.utils.pillpipevessel import TorusSDF, VesselDistance


# ─────────────────────────────────────────────────────────────
# Tiny helper: reward larger torus (prevents degenerate r → 0)
# ─────────────────────────────────────────────────────────────

class TorusSizeObjective(Optimizable):
    """Objective J = -(r + R).  Minimising this maximises torus size."""

    def __init__(self, torus_sdf):
        super().__init__(depends_on=[torus_sdf])
        self.sdf = torus_sdf

    def J(self):
        r, R = self.sdf.local_full_x
        return -(float(r) + float(R))

    @derivative_dec
    def dJ(self):
        return Derivative({self.sdf: np.array([-1.0, -1.0])})

    return_fn_map = {'J': J, 'dJ': dJ}


# ─────────────────────────────────────────────────────────────
# Setup
# ─────────────────────────────────────────────────────────────

print("Stage 1 — Torus fit optimisation")
print("=" * 50)

_here = os.path.dirname(os.path.abspath(__file__))
CFG_PATH    = os.path.join(_here, 'config.json')
DESIGN_PATH = os.path.join(_here, '..', 'convert', 'designA_after_scaled.json')
OUT_DIR     = os.path.join(_here, 'output_torus')
os.makedirs(OUT_DIR, exist_ok=True)

with open(CFG_PATH) as _f:
    config = json.load(_f)

# Load starting design
data            = load(DESIGN_PATH)
boozer_surfaces = data[0]
iota_Gs         = data[1]
axes            = data[2]
xpoints         = data[3]

# Run field lines to populate .res dicts
for axis, bsurf in zip(axes, boozer_surfaces):
    axis.run_code(CurveLength(axis.curve).J())
for xpoint, bsurf in zip(xpoints, boozer_surfaces):
    xpoint.run_code(CurveLength(xpoint.curve).J())

# Rebuild Boozer surfaces with tight Newton tolerance
for ii, bsurf in enumerate(boozer_surfaces):
    bsurf = BoozerSurface(
        bsurf.biotsavart, bsurf.surface, bsurf.label, bsurf.targetlabel,
        options={'newton_tol': 1e-13, 'newton_maxiter': 20},
    )
    bsurf.run_code(iota_Gs[ii][0], iota_Gs[ii][1])
    boozer_surfaces[ii] = bsurf

biotsavart = boozer_surfaces[0].biotsavart
coils      = biotsavart.coils
curves     = [c.curve for c in coils]
base_curve_idx = [0, 4]
base_curves    = [curves[i] for i in base_curve_idx]

# Rebuild field lines using the new BiotSavart references
for ii, (bsurf, xp, axis) in enumerate(zip(boozer_surfaces, xpoints, axes)):
    bs_new = BiotSavart(bsurf.biotsavart.coils)

    xpoint_fl = PeriodicFieldLine(bs_new, xp.curve)
    xpoint_fl.run_code(CurveLength(xpoint_fl.curve).J())
    xpoints[ii] = xpoint_fl

    bs_new2 = BiotSavart(bsurf.biotsavart.coils)
    axis_fl = PeriodicFieldLine(bs_new2, axis.curve)
    axis_fl.run_code(CurveLength(axis_fl.curve).J())
    axes[ii] = axis_fl

# ─────────────────────────────────────────────────────────────
# Vessel SDF  — free r and R
# ─────────────────────────────────────────────────────────────

sdf = TorusSDF(r=config['TORUS_R_INIT'], R=config['TORUS_R0_INIT'])
sdf.unfix_all()
sdf.lower_bounds = [config['TORUS_R_MIN'],  config['TORUS_R0_MIN']]
sdf.upper_bounds = [config['TORUS_R_MAX'],  config['TORUS_R0_MAX']]

# ─────────────────────────────────────────────────────────────
# Objective terms
# ─────────────────────────────────────────────────────────────

CURRENT_THRESHOLD                = config['CURRENT_THRESHOLD']
MODB_TARGET                      = config['MODB_TARGET']
MR_TARGET                        = config['MAJOR_RADIUS_TARGET']
COIL_TO_COIL_THRESHOLD           = config['COIL_TO_COIL_THRESHOLD']
CV_THRESHOLD                     = config['COIL_TO_VESSEL_THRESHOLD']
CURVATURE_THRESHOLD              = config['CURVATURE_THRESHOLD']
MEAN_SQUARED_CURVATURE_THRESHOLD = config['MEAN_SQUARED_CURVATURE_THRESHOLD']
LENGTH_THRESHOLD                 = config['LENGTH_THRESHOLD']
IOTAS_TARGET                     = config['IOTAS_TARGET']

CURRENT_WEIGHT                   = Weight(config['CURRENT_WEIGHT'])
IOTAS_WEIGHT                     = Weight(config['IOTAS_WEIGHT'])
MAJOR_RADIUS_WEIGHT              = Weight(config['MAJOR_RADIUS_WEIGHT'])
COIL_TO_COIL_WEIGHT              = Weight(config['COIL_TO_COIL_WEIGHT'])
COIL_TO_VESSEL_WEIGHT            = Weight(config['COIL_TO_VESSEL_WEIGHT'])
CURVATURE_WEIGHT                 = Weight(config['CURVATURE_WEIGHT'])
MEAN_SQUARED_CURVATURE_WEIGHT    = Weight(config['MEAN_SQUARED_CURVATURE_WEIGHT'])
LENGTH_WEIGHT                    = Weight(config['LENGTH_WEIGHT'])
BOOZER_RESIDUAL_WEIGHT           = Weight(config['BOOZER_RESIDUAL_WEIGHT'])
MODB_WEIGHT                      = Weight(config['MODB_WEIGHT'])
ARCLENGTH_WEIGHT                 = Weight(config['ARCLENGTH_WEIGHT'])
VESSEL_SIZE_WEIGHT               = Weight(config['VESSEL_SIZE_WEIGHT'])

mr          = MajorRadius(boozer_surfaces[0])
J_major_radius = QuadraticPenalty(mr, MR_TARGET, 'identity')

IOTAS_LIST  = [Iotas(bs) for bs in boozer_surfaces]
J_iotas     = sum(QuadraticPenalty(iota, target, 'identity')
                  for iota, target in zip(IOTAS_LIST, IOTAS_TARGET))

nonQS_list  = [NonQuasiSymmetricRatio(bs, BiotSavart(bs.biotsavart.coils))
               for bs in boozer_surfaces]
J_nonQSRatio = (1.0 / len(boozer_surfaces)) * sum(nonQS_list)

Jls             = [CurveLength(c) for c in base_curves]
Jccdist         = CurveCurveDistance(curves, COIL_TO_COIL_THRESHOLD)
Jcs             = [LpCurveCurvature(c, 2, CURVATURE_THRESHOLD) for c in base_curves]
Jmscs           = [MeanSquaredCurvature(c) for c in base_curves]
Jal             = sum(ArclengthVariation(c) for c in base_curves)
length_penalty  = sum(QuadraticPenalty(Jl, LENGTH_THRESHOLD, 'max') for Jl in Jls)
curvature_penalty = sum(Jcs)
msc_penalty     = sum(QuadraticPenalty(J, MEAN_SQUARED_CURVATURE_THRESHOLD, 'max') for J in Jmscs)
brs             = [BoozerResidual(bs, BiotSavart(bs.biotsavart.coils)) for bs in boozer_surfaces]
Jbrs            = sum(brs)

modBs = [ModBOnFieldLine(axis, BiotSavart(bs.biotsavart.coils))
         for axis, bs in zip(axes, boozer_surfaces)]
JmodB = sum(QuadraticPenalty(modB, MODB_TARGET, 'identity') for modB in modBs)

J_curr = None
for bs in boozer_surfaces:
    for idx in base_curve_idx:
        curr = bs.biotsavart.coils[idx].current
        cb   = CurrentBound(curr.current_to_scale, CURRENT_THRESHOLD / curr.scale)
        J_curr = cb if J_curr is None else J_curr + cb

# Vessel-distance: coils outside (+1), plasma and X-points inside (−1)
entities = base_curves + xpoints + boozer_surfaces
sign     = np.array([1.0] * len(base_curves)
                    + [-1.0] * len(xpoints)
                    + [-1.0] * len(boozer_surfaces))
Jcvd = VesselDistance(sdf, entities, sign, CV_THRESHOLD)

# Torus size maximisation
J_vessel_size = TorusSizeObjective(sdf)

JF = (J_nonQSRatio
      + IOTAS_WEIGHT             * J_iotas
      + MAJOR_RADIUS_WEIGHT      * J_major_radius
      + LENGTH_WEIGHT            * length_penalty
      + COIL_TO_COIL_WEIGHT      * Jccdist
      + CURVATURE_WEIGHT         * curvature_penalty
      + MEAN_SQUARED_CURVATURE_WEIGHT * msc_penalty
      + ARCLENGTH_WEIGHT         * Jal
      + BOOZER_RESIDUAL_WEIGHT   * Jbrs
      + MODB_WEIGHT              * JmodB
      + COIL_TO_VESSEL_WEIGHT    * Jcvd
      + CURRENT_WEIGHT           * J_curr
      + VESSEL_SIZE_WEIGHT       * J_vessel_size
      )

penalties = {
    'nonQS':              J_nonQSRatio,
    'iotas':              IOTAS_WEIGHT * J_iotas,
    'major_radius':       MAJOR_RADIUS_WEIGHT * J_major_radius,
    'length':             LENGTH_WEIGHT * length_penalty,
    'coil-to-coil':       COIL_TO_COIL_WEIGHT * Jccdist,
    'curvature':          CURVATURE_WEIGHT * curvature_penalty,
    'msc':                MEAN_SQUARED_CURVATURE_WEIGHT * msc_penalty,
    'arclength':          ARCLENGTH_WEIGHT * Jal,
    'Boozer_residual':    BOOZER_RESIDUAL_WEIGHT * Jbrs,
    'modB':               MODB_WEIGHT * JmodB,
    'coil-to-vessel':     COIL_TO_VESSEL_WEIGHT * Jcvd,
    'current':            CURRENT_WEIGHT * J_curr,
    'vessel_size':        VESSEL_SIZE_WEIGHT * J_vessel_size,
}

states = {
    'iotas':           IOTAS_LIST,
    'modB':            modBs,
    'lengths':         Jls,
    'major_radius':    [MajorRadius(bs) for bs in boozer_surfaces],
    'Boozer_residuals': brs,
    'msc':             Jmscs,
}

# ─────────────────────────────────────────────────────────────
# Current bounds and symmetry fixes
# ─────────────────────────────────────────────────────────────

for bs in boozer_surfaces:
    for coil in bs.biotsavart.coils:
        coil.current.unfix_all()
    for jj in base_curve_idx:
        coil_jj = bs.biotsavart.coils[jj]
        coil_jj.current.upper_bounds = [CURRENT_THRESHOLD / coil_jj.current.scale]
        coil_jj.current.lower_bounds = [-CURRENT_THRESHOLD / coil_jj.current.scale]

# Fix non-stellarator-symmetric modes of the last base curve
for ii in [base_curve_idx[-1]]:
    c = boozer_surfaces[0].biotsavart.coils[ii].curve
    if isinstance(c, RotatedCurve):
        c = c.curve
    for df in c.local_dof_names:
        if ('xs' in df) or ('yc' in df) or ('zc' in df):
            c.fix(df)

print(f"Total DOFs: {JF.x.size}")

# ─────────────────────────────────────────────────────────────
# Initial output
# ─────────────────────────────────────────────────────────────

curves_to_vtk(curves, os.path.join(OUT_DIR, 'curves_init'))
for idx, bs in enumerate(boozer_surfaces):
    bs.surface.to_vtk(os.path.join(OUT_DIR, f'surf_init_{idx}'))

# Saved state for recovery after failed Newton solves
res_list        = [{'sdofs': bs.surface.x.copy(), 'iota': bs.res['iota'], 'G': bs.res['G']}
                   for bs in boozer_surfaces]
axes_res_list   = [{'adofs': ax.curve.x.copy(), 'length': ax.res['length']} for ax in axes]
xpoints_res_list = [{'xdofs': xp.curve.x.copy(), 'length': xp.res['length']} for xp in xpoints]
dat_dict = {'iter': 0, 'J': JF.J(), 'dJ': JF.dJ().copy()}

# ─────────────────────────────────────────────────────────────
# Callback
# ─────────────────────────────────────────────────────────────

def callback(dofs):
    for res, bs in zip(res_list, boozer_surfaces):
        res['sdofs'] = bs.surface.x.copy()
        res['iota']  = bs.res['iota']
        res['G']     = bs.res['G']
    for res, ax in zip(axes_res_list, axes):
        res['adofs']  = ax.curve.x.copy()
        res['length'] = ax.res['length']
    for res, xp in zip(xpoints_res_list, xpoints):
        res['xdofs']  = xp.curve.x.copy()
        res['length'] = xp.res['length']

    dat_dict['J']  = JF.J()
    dat_dict['dJ'] = JF.dJ().copy()

    currents_list = [abs(bs.biotsavart.coils[idx].current.get_value())
                     for bs in boozer_surfaces for idx in base_curve_idx]
    kappas = [np.max(c.kappa()) for c in base_curves]

    md_coil, md_fl, md_bs = Jcvd.shortest_distance()
    r_cur, R_cur = sdf.local_full_x
    print(f'  iter={dat_dict["iter"]}  J={dat_dict["J"]:.2e}  |dJ|={np.max(np.abs(dat_dict["dJ"])):.2e}')
    print('  penalties: ' + '  '.join(f'{k}={v.J():.4e}' for k, v in penalties.items()))
    for k in states:
        print(f'  {k}: ' + ' '.join(f'{J.J():.4e}' for J in states[k]))
    print('  currents:   ' + ' '.join(f'{c:.3e}' for c in currents_list))
    print('  curvatures: ' + ' '.join(f'{kv:.3e}' for kv in kappas))
    print(f'  min coil-to-vessel={md_coil:.3e}  xpoint={md_fl:.3e}  surf={md_bs:.3e}')
    print(f'  torus r={r_cur:.4f}  R={R_cur:.4f}')
    print(f'  min coil-to-coil={Jccdist.shortest_distance():.3e}')

    sdf.to_vtk(os.path.join(OUT_DIR, 'vessel_tmp'))
    curves_to_vtk(curves, os.path.join(OUT_DIR, 'curves_tmp'))
    curves_to_vtk([xp.curve for xp in xpoints], os.path.join(OUT_DIR, 'xpoint_curves_tmp'))
    curves_to_vtk([ax.curve for ax in axes],     os.path.join(OUT_DIR, 'ma_tmp'))
    for idx, bs in enumerate(boozer_surfaces):
        bs.surface.to_vtk(os.path.join(OUT_DIR, f'surf_tmp_{idx}'))
    save([boozer_surfaces, iota_Gs, axes, xpoints, sdf],
         os.path.join(OUT_DIR, 'design_tmp.json'))
    dat_dict['iter'] += 1


# ─────────────────────────────────────────────────────────────
# Objective function
# ─────────────────────────────────────────────────────────────

def fun(dofs):
    JF.x = dofs
    solver_fail = False
    try:
        J    = JF.J()
        grad = JF.dJ()
    except Exception:
        solver_fail = True

    fieldline_success = [fl.res['success'] for fl in axes + xpoints]
    if (not all(bs.res['success'] for bs in boozer_surfaces)
            or not all(fieldline_success)
            or solver_fail):
        J    = 1e3
        grad = -dat_dict['dJ']
        for res, bs in zip(res_list, boozer_surfaces):
            bs.surface.x        = res['sdofs']
            bs.res['iota']      = res['iota']
            bs.res['G']         = res['G']
        for res, ax in zip(axes_res_list, axes):
            ax.curve.x       = res['adofs']
            ax.res['length'] = res['length']
        for res, xp in zip(xpoints_res_list, xpoints):
            xp.curve.x       = res['xdofs']
            xp.res['length'] = res['length']

    return J, grad


# ─────────────────────────────────────────────────────────────
# Optimisation loop
# ─────────────────────────────────────────────────────────────

print("\nInitial evaluation")
J0, dJ0 = fun(JF.x.copy())
print(f"  J = {J0:.4e}   |dJ| = {np.linalg.norm(dJ0):.4e}")

MAXITER = 1000
lb = JF.lower_bounds
ub = JF.upper_bounds
bounds = np.vstack((lb, ub)).T

dofs = JF.x.copy()
callback(dofs)

for j in range(20):
    dat_dict['iter'] = 0
    res = minimize(fun, dofs, jac=True, method='L-BFGS-B', bounds=bounds,
                   options={'maxiter': MAXITER, 'maxcor': 300}, tol=1e-15,
                   callback=callback)
    dofs = res.x.copy()
    callback(dofs)
    print(res.message)

    # ── error metrics ───────────────────────────────────────
    currents_list = [abs(bs.biotsavart.coils[idx].current.get_value())
                     for bs in boozer_surfaces for idx in base_curve_idx]
    curr_err = max(max(c - CURRENT_THRESHOLD, 0.0) / CURRENT_THRESHOLD
                   for c in currents_list)
    iota_err = max(abs(iota.J() - tgt) / abs(tgt)
                   for iota, tgt in zip(IOTAS_LIST, IOTAS_TARGET))
    mr_err   = abs(mr.J() - MR_TARGET) / MR_TARGET
    clen_err = max(max(Jl.J() - LENGTH_THRESHOLD, 0) / abs(LENGTH_THRESHOLD)
                   for Jl in Jls)
    cc_err   = max(COIL_TO_COIL_THRESHOLD - Jccdist.shortest_distance(), 0) / abs(COIL_TO_COIL_THRESHOLD)
    md_coil, md_fl, md_bs = Jcvd.shortest_distance()
    cv_err   = max(CV_THRESHOLD - min(md_coil, md_fl, md_bs), 0) / abs(CV_THRESHOLD)
    msc_err  = max(max(J.J() for J in Jmscs) - MEAN_SQUARED_CURVATURE_THRESHOLD, 0) / abs(MEAN_SQUARED_CURVATURE_THRESHOLD)
    curv_err = max(max(np.max(c.kappa()) for c in base_curves) - CURVATURE_THRESHOLD, 0) / abs(CURVATURE_THRESHOLD)
    alen_err = max(ArclengthVariation(c).J() for c in base_curves)
    modB_err = max(abs(modB.J() - MODB_TARGET) / MODB_TARGET for modB in modBs)

    # Torus self-intersection constraint: r < R
    r_cur, R_cur = sdf.local_full_x
    torus_cons_err = max(r_cur - 0.9 * R_cur, 0)

    # ── adaptive weights ────────────────────────────────────
    if curr_err > 0.001:
        CURRENT_WEIGHT *= 10
    if cv_err > 0.001 or torus_cons_err > 0.001:
        COIL_TO_VESSEL_WEIGHT *= 10
        print(f"  CV error = {cv_err:.3e}")
    if iota_err > 0.001:
        IOTAS_WEIGHT *= 10
    if mr_err > 0.001:
        MAJOR_RADIUS_WEIGHT *= 10
    if clen_err > 0.001:
        LENGTH_WEIGHT *= 10
    if cc_err > 0.001:
        COIL_TO_COIL_WEIGHT *= 10
    if modB_err > 0.001:
        MODB_WEIGHT *= 10
    if msc_err > 0.001:
        MEAN_SQUARED_CURVATURE_WEIGHT *= 10
    if curv_err > 0.001:
        CURVATURE_WEIGHT *= 10
    if alen_err > 0.001:
        ARCLENGTH_WEIGHT *= 10

    # ── checkpoint ──────────────────────────────────────────
    curves_to_vtk(curves, os.path.join(OUT_DIR, f'curves_opt_{j}'))
    curves_to_vtk([xp.curve for xp in xpoints],
                  os.path.join(OUT_DIR, f'xpoint_curves_opt_{j}'))
    curves_to_vtk([ax.curve for ax in axes],
                  os.path.join(OUT_DIR, f'ma_opt_{j}'))
    for idx, bs in enumerate(boozer_surfaces):
        bs.surface.to_vtk(os.path.join(OUT_DIR, f'surf_opt_{idx}_{j}'))
    sdf.to_vtk(os.path.join(OUT_DIR, f'vessel_opt_{j}'))
    save([boozer_surfaces, iota_Gs, axes, xpoints, sdf],
         os.path.join(OUT_DIR, f'design_opt_{j}.json'))

    config['CURRENT_WEIGHT']                   = CURRENT_WEIGHT.value
    config['COIL_TO_COIL_WEIGHT']              = COIL_TO_COIL_WEIGHT.value
    config['CURVATURE_WEIGHT']                 = CURVATURE_WEIGHT.value
    config['MEAN_SQUARED_CURVATURE_WEIGHT']    = MEAN_SQUARED_CURVATURE_WEIGHT.value
    config['LENGTH_WEIGHT']                    = LENGTH_WEIGHT.value
    config['IOTAS_WEIGHT']                     = IOTAS_WEIGHT.value
    config['MAJOR_RADIUS_WEIGHT']              = MAJOR_RADIUS_WEIGHT.value
    config['BOOZER_RESIDUAL_WEIGHT']           = BOOZER_RESIDUAL_WEIGHT.value
    config['COIL_TO_VESSEL_WEIGHT']            = COIL_TO_VESSEL_WEIGHT.value
    config['MODB_WEIGHT']                      = MODB_WEIGHT.value
    config['ARCLENGTH_WEIGHT']                 = ARCLENGTH_WEIGHT.value
    with open(os.path.join(OUT_DIR, f'design_opt_{j}.json'), 'w') as f:
        json.dump(config, f, indent=2)

# Save a convenient "final" checkpoint
save([boozer_surfaces, iota_Gs, axes, xpoints, sdf],
     os.path.join(OUT_DIR, 'design_opt_final.json'))
with open(os.path.join(OUT_DIR, 'design_opt_final_config.json'), 'w') as f:
    json.dump(config, f, indent=2)

r_final, R_final = sdf.local_full_x
print(f"\nFinal torus: r = {r_final:.4f} m   R = {R_final:.4f} m")
print(f"Output written to {OUT_DIR}")
