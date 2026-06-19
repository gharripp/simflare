"""Field-line tracing + output writers for the X-point manifold workflow.

Faithful extraction of the tracing / IO half of Andrew's vendored
`workflows/manifolds/mk_manifolds.py`. The arclength-targeted re-seeding growth
(`grow_manifold`), the manifold leg tracer (`trace_manifolds`, == Andrew's
`trace_fieldlines`), the interior Poincaré seeding, and the cross-section / fixed
-point / metadata writers are unchanged in substance — they are lifted into
functions that take explicit parameters (instead of module globals) and a
``ManifoldPaths`` so every file lands in its grouped subfolder.

MPI: `compute_fieldlines` distributes seeds across `comm_world`; rank 0 writes.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from simsopt.geo import SurfaceXYZTensorFourier
from simsopt.field import (SurfaceClassifier, compute_fieldlines,
                           LevelsetStoppingCriterion, ToroidalTransitStoppingCriterion)
from simsopt.util import proc0_print, comm_world

from analysis.manifold_io import ManifoldPaths
from analysis.manifold_monodromy import evaluate_at_phi


# ──────────────────────────────────────────────────────────────────────────────
# field-line row helpers
# ──────────────────────────────────────────────────────────────────────────────
def _as_hits2d(h):
    """Normalize one seed's compute_fieldlines hits to a 2-D (n, 5) array, or None.

    A seed with a single phi-plane crossing comes back 1-D (shape (5,)) and one
    with no crossings can be empty; indexing ``h[:, 1]`` on those raises
    IndexError. (The phi=0 nudge changes which seeds end up with one crossing, so
    this must be robust.) Returns None when there are no usable rows."""
    h = np.asarray(h)
    if h.ndim == 1:
        if h.size < 5:
            return None
        h = h[None, :]
    if h.shape[1] < 5:
        return None
    return h


def _phi_plane_rows(hits, i, ids=None):
    """[seed_id, x, y, z] rows for every seed's hits in phi-plane i. ids maps
    seed index -> id label (default: the seed index itself)."""
    blocks = []
    for j, h in enumerate(hits):
        h = _as_hits2d(h)
        if h is None:
            continue
        sel = h[h[:, 1] == i]
        if sel.size:
            sid = j if ids is None else ids[j]
            blocks.append(np.column_stack((np.full(sel.shape[0], sid), sel[:, 2], sel[:, 3], sel[:, 4])))
    return np.vstack(blocks) if blocks else np.zeros((0, 4))


def _phi_plane_rows_s(hits, i, ids, base_s):
    """[seed_id, s, x, y, z] rows for every seed's hits in phi-plane i, tagged
    with the global manifold parameter s. base_s[j] is the s-value of seed j's
    first recorded crossing this generation; successive crossings advance s by
    one return each. Ordering the manifold polyline by s (instead of by raw
    return index) is what keeps the line walking strictly outward."""
    blocks = []
    for j, h in enumerate(hits):
        h = _as_hits2d(h)
        if h is None:
            continue
        sel = h[h[:, 1] == i]
        if sel.size:
            s = base_s[j] + np.arange(sel.shape[0])
            sid = np.full(sel.shape[0], ids[j])
            blocks.append(np.column_stack((sid, s, sel[:, 2], sel[:, 3], sel[:, 4])))
    return np.vstack(blocks) if blocks else np.zeros((0, 5))


def _manifold_arclength(phi0, max_arclen=None):
    """Arclength of the manifold polyline (rows [id, s, x, y, z]), reordered by
    the global manifold parameter s so it walks outward from the X-point. With
    max_arclen set, the walk is cut there and (capped_length, kept_rows) is
    returned."""
    if phi0.shape[0] < 2:
        return (0.0, phi0) if max_arclen is not None else 0.0
    order = np.argsort(phi0[:, 1], kind='stable')   # walk outward by global parameter s
    R = np.hypot(phi0[order, 2], phi0[order, 3])
    Z = phi0[order, 4]
    cum = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(R), np.diff(Z)))))
    if max_arclen is None:
        return float(cum[-1])
    keep = order[cum <= max_arclen]
    return float(min(cum[-1], max_arclen)), phi0[np.sort(keep)]


# ──────────────────────────────────────────────────────────────────────────────
# manifold growth
# ──────────────────────────────────────────────────────────────────────────────
def grow_manifold(signed_bfield, R0, Z0, t_seed, *, phis_rad, nphi,
                  budget=6, target_len=0.5, max_generations=100, tmax_fl=2e5):
    """Grow one manifold branch to *target_len* by repeated fixed-budget
    integration with re-seeding. Each generation traces the current seeds for
    *budget* transits; if the accumulated phi=0 arclength is still short, each
    surviving seed's last phi=0 crossing becomes the next generation's seed.
    Returns (list length nphi of (M,5) arrays [seed_id, s, x, y, z], arclength)."""
    combined = [np.zeros((0, 5)) for _ in range(nphi)]
    seeds_R = np.asarray(R0, float).copy()
    seeds_Z = np.asarray(Z0, float).copy()
    ids = np.arange(seeds_R.size)          # original-seed id, carried across generations
    base_s = np.asarray(t_seed, float).copy()   # global parameter of each seed's first crossing
    L = 0.0
    for gen in range(max_generations):
        _, hits = compute_fieldlines(
            signed_bfield, seeds_R, seeds_Z, tmax=tmax_fl, tol=1e-14, comm=comm_world,
            phis=phis_rad, stopping_criteria=[ToroidalTransitStoppingCriterion(budget, False)])
        for i in range(nphi):
            combined[i] = np.vstack((combined[i], _phi_plane_rows_s(hits, i, ids, base_s)))
        L = _manifold_arclength(combined[0])
        proc0_print(f"    gen {gen}: {seeds_R.size} seeds, arclength {L:.4f} m")
        if L >= target_len:
            break
        # Re-seed every surviving fieldline from its own last phi=0 crossing.
        nR, nZ, nid, nbase = [], [], [], []
        for j, h in enumerate(hits):
            h = _as_hits2d(h)
            if h is None:
                continue
            p0 = h[h[:, 1] == 0]
            if p0.shape[0] >= 2:
                nR.append(np.hypot(p0[-1, 2], p0[-1, 3])); nZ.append(p0[-1, 4])
                nid.append(ids[j]); nbase.append(base_s[j] + (p0.shape[0] - 1))
        if not nR:
            break
        seeds_R, seeds_Z = np.array(nR), np.array(nZ)
        ids, base_s = np.array(nid), np.array(nbase)
    # Trim every plane to the target arclength.
    trimmed = [_manifold_arclength(c, target_len) for c in combined]
    return [rows for (_, rows) in trimmed], trimmed[0][0]


def trace_manifolds(bfield, g0, res, *, nfp, phis_rad, nphi, is_sn, paths: ManifoldPaths,
                    nseeds=10, nseeds_hyper=None, budget=6, target_len=0.5,
                    max_generations=100, tmax_fl=2e5):
    """Trace + write every manifold leg (== Andrew's trace_fieldlines). Writes
    poincare_{top|bot}_<i>_<k>.txt into paths.poincare."""
    t1 = time.time()
    nmanif = nseeds
    nmanif_hyper = nseeds if nseeds_hyper is None else nseeds_hyper
    R_xp = np.sqrt(g0[0]**2 + g0[1]**2)
    dirs = [] if res['directions'] is None else res['directions']
    for k, v2 in enumerate(dirs):
        if res['type'] == 'hyperbolic':
            speed = res['eigenvalues'][0 if k < 2 else 1]   # rays [u+, u-, s+, s-]
            stable = k >= 2
        else:                                               # snowflake / parabolic
            speed = res['c'][k]
            stable = speed < 0
        kind = 'stable' if stable else 'unstable'
        ang = np.degrees(np.arctan2(v2[1], v2[0]))
        proc0_print(f"  tracing leg idx={k} ({kind}, angle {ang:+.2f} deg)")

        # Initial fundamental-interval seeds along the eigendirection.
        if res['type'] == 'hyperbolic':
            eps0 = 1e-3
            ratio = (abs(speed) if abs(speed) > 1.0 else 1.0 / abs(speed)) ** nfp
            r_vals = np.geomspace(eps0 / ratio, eps0, nmanif_hyper)
            t_seed = np.log(r_vals / r_vals.min()) / np.log(ratio)
        elif np.isfinite(speed) and abs(speed) > 1e-30:
            eps0 = 1e-3
            r_max = min(np.sqrt(2 * eps0 / abs(speed)), 0.05)
            r_vals = 1.0 / np.linspace(1.0 / r_max, 1.0 / max(r_max / 100, 1e-3), nmanif)
            t_seed = (1.0 / r_vals.min() - 1.0 / r_vals) / (nfp * abs(speed))
        else:
            r_vals = np.geomspace(1e-3, 0.05, nmanif)
            t_seed = np.linspace(0.0, 1.0, r_vals.size)   # no model: order seeds only

        # parabolic: trace each leg both forward AND backward (no stable/unstable
        # split); the backward trace is written under leg index k + len(dirs).
        if res['type'] == 'parabolic':
            sign_legs = [(+1.0, k), (-1.0, k + len(dirs))]
        else:
            sign_legs = [(+1.0 if kind == 'unstable' else -1.0, k)]
        R0 = R_xp + r_vals * v2[0]
        Z0 = g0[2] + r_vals * v2[1]

        for sign, k_out in sign_legs:
            for xp in (['top'] if is_sn else ['top', 'bot']):
                tt = sign * (1.0 if xp == 'top' else -1.0)
                Zseed = Z0 if xp == 'top' else -Z0
                combined, L = grow_manifold(
                    tt * bfield, R0, Zseed, t_seed, phis_rad=phis_rad, nphi=nphi,
                    budget=budget, target_len=target_len,
                    max_generations=max_generations, tmax_fl=tmax_fl)
                proc0_print(f"  {time.time()-t1:.1f}s, leg {k} "
                            f"{'fwd' if sign > 0 else 'bwd'} {xp}: arclength {L:.4f} m")
                if comm_world is None or comm_world.rank == 0:
                    for i in range(nphi):
                        np.savetxt(paths.manifold(xp, i, k_out), combined[i],
                                   comments='', delimiter=',')


def trace_interior(bfield, axis_pt, xp_pt, *, phis_rad, nphi, surface_classifier,
                   paths: ManifoldPaths, n_seeds=12, tmax_fl=2e5):
    """Seed field lines from the axis toward the X-point to fill the interior
    volume. Writes poincare_interior_<i>.txt into paths.poincare."""
    t1 = time.time()
    R_axis = np.sqrt(axis_pt[0]**2 + axis_pt[1]**2); Z_axis = axis_pt[2]
    R_xp = np.sqrt(xp_pt[0]**2 + xp_pt[1]**2);       Z_xp = xp_pt[2]
    s = np.linspace(0.0, 1.0, n_seeds + 2)[1:-1]   # skip the axis + X-point endpoints
    R0 = R_axis + s * (R_xp - R_axis)
    Z0 = Z_axis + s * (Z_xp - Z_axis)

    _, fieldlines_phi_hits = compute_fieldlines(
        bfield, R0, Z0, tmax=tmax_fl, tol=1e-13, comm=comm_world,
        phis=phis_rad, stopping_criteria=[ToroidalTransitStoppingCriterion(75, False),
                                          LevelsetStoppingCriterion(surface_classifier.dist)])
    proc0_print(f"  interior {time.time()-t1:.1f}s, hits/seed: " +
                ' '.join(str(h.shape[0]) for h in fieldlines_phi_hits))

    if comm_world is None or comm_world.rank == 0:
        for i in range(nphi):
            np.savetxt(paths.interior(i), _phi_plane_rows(fieldlines_phi_hits, i),
                       comments='', delimiter=',')


# ──────────────────────────────────────────────────────────────────────────────
# auxiliary geometry / IO (rank-0 writers)
# ──────────────────────────────────────────────────────────────────────────────
def build_surface_classifier(boozer_surface, axis_curve):
    """Torus fit around the magnetic axis, used as the interior field-line
    stopping criterion (matches the vendored mk_manifolds.py)."""
    s = boozer_surface.surface
    sc_surface = SurfaceXYZTensorFourier(
        mpol=s.mpol, ntor=s.ntor,
        quadpoints_phi=np.linspace(0, 1, 32, endpoint=False),
        quadpoints_theta=np.linspace(0, 1, 32, endpoint=False),
        nfp=s.nfp, stellsym=s.stellsym)
    sc_surface.fit_to_curve(axis_curve, 0.45, flip_theta=False)
    return SurfaceClassifier(sc_surface, h=0.05, p=2)


def surface_cross_sections(surface, phis_turns, paths: ManifoldPaths):
    """Optimization-surface (R, Z) cross sections at each manifold phi."""
    for ii, phi in enumerate(phis_turns):
        XYZ = surface.cross_section(phi, thetas=100)
        R, Z = np.hypot(XYZ[:, 0], XYZ[:, 1]), XYZ[:, 2]
        RZ = np.concatenate((R[:, None], Z[:, None]), axis=1)
        np.savetxt(paths.surface_cross(ii), RZ, delimiter=',')


def extract_vessel_cross_sections(sdf, phis_turns, paths: ManifoldPaths, nR=200, nZ=200):
    """Vessel SDF zero-level (R, Z) contours at each manifold phi."""
    import matplotlib.pyplot as plt
    phis = np.asarray(phis_turns) * 2 * np.pi
    Rg = np.linspace(0.0, 1.5, nR)
    Zg = np.linspace(-1.0, 1.0, nZ)
    Rm, Zm = np.meshgrid(Rg, Zg, indexing='xy')
    fig_tmp, ax_tmp = plt.subplots()   # only used to extract contour paths
    try:
        for i, phi in enumerate(phis):
            X = (Rm * np.cos(phi)).ravel()
            Y = (Rm * np.sin(phi)).ravel()
            Z = Zm.ravel()
            d = sdf.eval(X, Y, Z).reshape(Rm.shape)
            cs = ax_tmp.contour(Rg, Zg, d, levels=[0.0])
            pths = (cs.get_paths() if hasattr(cs, 'get_paths')
                    else [pp for c in cs.collections for pp in c.get_paths()])
            segs = []
            for path in pths:
                v = path.vertices
                if v.shape[0] < 2:
                    continue
                segs.append(v)
                segs.append(np.array([[np.nan, np.nan]]))
            data = np.vstack(segs) if segs else np.zeros((0, 2))
            np.savetxt(paths.vessel_cross(i), data, delimiter=',',
                       comments='', header='R,Z (NaN rows separate disconnected components)')
            ax_tmp.clear()
    finally:
        plt.close(fig_tmp)


def write_vessel_cross_from_file(vessel_file, units, phis_turns, paths: ManifoldPaths):
    """Vessel (R, Z) contours at each manifold phi, sliced from an external wall
    file (Kisslinger, R/Z in *units*) instead of a JSON SDF. Same output format
    as extract_vessel_cross_sections so the plotter reads it unchanged.

    Use this when the design archive carries no vessel SDF (e.g. the older
    4-element designA archives) — pass --vessel <path-or-stem> to the driver."""
    from moose.geometry.surfaces.torosurf import Torosurf
    from preprocessing.kisslinger import rzslice_symmetric
    wall = Torosurf.loadtxt(str(vessel_file), units=units)
    for i, phi in enumerate(phis_turns):
        rz = rzslice_symmetric(wall, float(phi) * 360.0, units='m')   # phi[turns] -> deg
        np.savetxt(paths.vessel_cross(i), np.asarray(rz), delimiter=',',
                   comments='', header='R,Z (NaN rows separate disconnected components)')


def save_fixed_points(axis_curve, xpoint_curve, phis_turns, is_sn, paths: ManifoldPaths):
    """Magnetic-axis + X-point (R, Z) at each manifold phi.
    row0=axis, row1=xpoint (top), row2=stellsym partner (bottom, DN only)."""
    for ii, phi in enumerate(phis_turns):
        a_xyz, a_ok = evaluate_at_phi(axis_curve, phi)
        x_xyz, x_ok = evaluate_at_phi(xpoint_curve, phi)
        if not (a_ok and x_ok):
            proc0_print(f"  fixed_points: evaluate_at_phi failed at phi/2pi={phi:.4f}; skipping")
            continue
        rows = [[np.hypot(a_xyz[0], a_xyz[1]), a_xyz[2]],
                [np.hypot(x_xyz[0], x_xyz[1]), x_xyz[2]]]
        if not is_sn:
            b_xyz, b_ok = evaluate_at_phi(xpoint_curve, -phi)
            if b_ok:
                rows.append([np.hypot(b_xyz[0], b_xyz[1]), -b_xyz[2]])
            else:
                proc0_print(f"  fixed_points: bottom evaluate_at_phi failed at phi/2pi={phi:.4f}")
        np.savetxt(paths.fixed_points_at(ii), np.array(rows), delimiter=',',
                   comments='', header='R,Z (row0=axis, row1=xpoint top, row2=xpoint bottom)')


def write_meta(res, phis_turns, g0, paths: ManifoldPaths):
    """Write the classification metadata files (xpoint, phis, xpoint_type, legs,
    parabolic_cusp) into paths.meta — same content/format as the vendored script."""
    np.savetxt(paths.xpoint(), np.asarray(g0)[None, :])
    np.savetxt(paths.phis(), np.asarray(phis_turns))
    with open(paths.xpoint_type(), 'w') as fh:
        fh.write(f"{res['type']}\n")
    with open(paths.legs(), 'w') as fh:
        fh.write('# k, theta, vR, vZ, kind, speed\n')
        for k, v2 in enumerate([] if res['directions'] is None else res['directions']):
            th = np.arctan2(v2[1], v2[0])
            if res['type'] == 'hyperbolic':
                speed = res['eigenvalues'][0 if k < 2 else 1]   # rays [u+, u-, s+, s-]
                stable = k >= 2
            else:                                               # snowflake / parabolic
                speed = res['c'][k]
                stable = speed < 0
            kind = 'stable' if stable else 'unstable'
            fh.write(f"{k}, {th:.6f}, {v2[0]:.6f}, {v2[1]:.6f}, {kind}, {speed:.6f}\n")
    if res['type'] == 'parabolic':
        with open(paths.parabolic_cusp(), 'w') as fh:
            fh.write('# lam, theta, sigma, D\n')
            fh.write(f"{res['eigenvalues'][0]:.1f}, {res['line_angles'][0]:.8f}, "
                     f"{res['sigma']:.8e}, {res['D']:.8e}\n")
