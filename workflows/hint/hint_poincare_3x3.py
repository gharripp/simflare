#!/usr/bin/env python3
"""
HINT Poincaré 3×3 — flux-surface cross-sections of a HINT equilibrium.

Traces field lines through the converged HINT magnetic field (``B_R/B_phi/B_Z``
in ``eq_<tag>.nc``) with an RK4 integrator + trilinear interpolation, and records
the punctures on N_PHI toroidal planes spanning **one half field period**
(0 → 180/mtor = 0 → 90° for nfp=2, the unique range under stellarator symmetry).

The puncture plot reveals the *actual* equilibrium flux surfaces, magnetic
islands and any stochastic edge — unlike pressure contours (core only) or the
VMEC-seed ``norm_s`` in ``flx_*.nc`` (the seed, not the relaxed equilibrium).

Output: ``<run-dir>/hint_poincare_3x3.png``  (tight, gapless grid; vessel overlay)

Adapted from G. Harrer's ``multiphi_trace.py`` (RK4 + trilinear interp), with
plane-crossing recording so any N_PHI works.

Usage
-----
    python workflows/hint/hint_poincare_3x3.py --run-dir runs/hint/<config>
    python workflows/hint/hint_poincare_3x3.py --eq path/to/eq_case.nc --n-seeds-r 60
"""
from __future__ import annotations

import argparse
import glob
import os
from multiprocessing import Pool

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from netCDF4 import Dataset

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.insert(0, SCRIPT_DIR)
from hint_3x3 import read_hint_vessel_dat   # shared vessel .dat reader

# Categorical colouring of field lines (one colour per seed), matching the
# pyoculus manifold plots (workflows/manifolds/plot_manifolds.py).
_CAT_CMAP = plt.get_cmap("tab20")
def _cat_color(i):
    return _CAT_CMAP(int(i) % _CAT_CMAP.N)


# ── field-line integration (module globals set per worker for cheap fork sharing) ─
_F = {}   # holds BR, Bp, BZ, box, steps


def _interp3(M, R, Z, phi):
    """Trilinear interpolation of M[phi, Z, R] at (R, Z, phi); None if out of box."""
    rminb, rmaxb, zminb, zmaxb = _F["box"]
    nphi, nz, nr = M.shape
    phimax = _F["phimax"]
    dR, dZ, dP = _F["dR"], _F["dZ"], _F["dP"]
    phi = phi % phimax
    fi = phi / dP; i0 = int(fi) % nphi; i1 = (i0 + 1) % nphi; tf = fi - np.floor(fi)
    ri = (R - rminb) / dR; zi = (Z - zminb) / dZ
    if ri < 0 or ri > nr - 1 or zi < 0 or zi > nz - 1:
        return None
    j0 = int(ri); j1 = min(j0 + 1, nr - 1); tr = ri - j0
    k0 = int(zi); k1 = min(k0 + 1, nz - 1); tz = zi - k0
    def bil(P):
        return ((1 - tr) * (1 - tz) * P[k0, j0] + tr * (1 - tz) * P[k0, j1]
                + (1 - tr) * tz * P[k1, j0] + tr * tz * P[k1, j1])
    return (1 - tf) * bil(M[i0]) + tf * bil(M[i1])


def _deriv(R, Z, phi):
    """dR/dphi, dZ/dphi for a field line (toroidal angle as independent var)."""
    br = _interp3(_F["BR"], R, Z, phi)
    bp = _interp3(_F["Bp"], R, Z, phi)
    bz = _interp3(_F["BZ"], R, Z, phi)
    if br is None or bp is None or bz is None or abs(bp) < 1e-30:
        return None
    return R * br / bp, R * bz / bp


def _trace(seed):
    """Trace one field line; return list of N_PHI (R,Z) puncture arrays."""
    rminb, rmaxb, zminb, zmaxb = _F["box"]
    h = _F["h"]; nturns = _F["nturns"]; nspt = _F["nspt"]
    phimax = _F["phimax"]; planes = _F["planes"]   # plane angles in [0, phimax)
    R, Z, phi = seed[0], seed[1], 0.0
    hits = [[] for _ in planes]
    nsteps = nturns * nspt
    for _ in range(nsteps):
        d1 = _deriv(R, Z, phi)
        if d1 is None:
            break
        k1r, k1z = d1
        d2 = _deriv(R + 0.5 * h * k1r, Z + 0.5 * h * k1z, phi + 0.5 * h)
        if d2 is None:
            break
        k2r, k2z = d2
        d3 = _deriv(R + 0.5 * h * k2r, Z + 0.5 * h * k2z, phi + 0.5 * h)
        if d3 is None:
            break
        k3r, k3z = d3
        d4 = _deriv(R + h * k3r, Z + h * k3z, phi + h)
        if d4 is None:
            break
        k4r, k4z = d4
        Rn = R + h / 6 * (k1r + 2 * k2r + 2 * k3r + k4r)
        Zn = Z + h / 6 * (k1z + 2 * k2z + 2 * k3z + k4z)
        phin = phi + h
        if not (rminb < Rn < rmaxb and zminb < Zn < zmaxb):
            break
        # record plane crossings within (phi, phin]
        for pi, a in enumerate(planes):
            n0 = np.floor((phi - a) / phimax)
            n1 = np.floor((phin - a) / phimax)
            if n1 > n0:
                phi_c = a + n1 * phimax
                frac = (phi_c - phi) / h
                hits[pi].append((R + frac * (Rn - R), Z + frac * (Zn - Z)))
        R, Z, phi = Rn, Zn, phin
    return [np.array(h_) if h_ else np.zeros((0, 2)) for h_ in hits]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", default=None, help="hint run dir (eq_*.nc + vessel_*.dat)")
    p.add_argument("--eq", default=None, help="explicit eq_<tag>.nc (default: newest in --run-dir)")
    p.add_argument("--vessel-dat", default=None, help="HINT vessel .dat overlay (default: auto)")
    p.add_argument("--n-phi", type=int, default=9, help="toroidal planes 0→phi_max (default 9 → 3×3)")
    p.add_argument("--phi-max-deg", type=float, default=None,
                   help="max toroidal angle [deg] (default 180/mtor = 90° for nfp=2)")
    p.add_argument("--time-index", type=int, default=-1, help="time snapshot (default -1)")
    p.add_argument("--json", default=None,
                   help="design JSON for the optimization-surface overlay "
                        "(default: the *.json copied into the run dir)")
    p.add_argument("--n-seeds-r", type=int, default=60, help="radial seed fan size")
    p.add_argument("--n-seeds-outer", type=int, default=40,
                   help="extra seeds concentrated in the outboard region (better edge "
                        "flux-surface resolution); 0 to disable")
    p.add_argument("--outer-frac", type=float, default=0.5,
                   help="outboard region start as a fraction of the radial span (default 0.5)")
    p.add_argument("--n-seeds-z", type=int, default=1, help="vertical seeds (>1 → 2D seed grid)")
    p.add_argument("--z-seed", type=float, default=None, help="seed Z [m] (default: box centre)")
    p.add_argument("--n-turns", type=int, default=400, help="toroidal transits per field line")
    p.add_argument("--n-substep", type=int, default=200, help="integration substeps per period")
    p.add_argument("--nproc", type=int, default=0, help="worker processes (0 = all cores)")
    p.add_argument("--dot-size", type=float, default=0.4, help="Poincaré marker size")
    p.add_argument("--outdir", default=None, help="output dir (default: --run-dir)")
    args = p.parse_args()

    # ── locate eq ────────────────────────────────────────────────────────────────
    eq_path = args.eq
    if eq_path is None:
        if not args.run_dir:
            raise SystemExit("pass --eq or --run-dir")
        cands = sorted(glob.glob(os.path.join(args.run_dir, "eq_*.nc")), key=os.path.getmtime)
        if not cands:
            raise SystemExit(f"no eq_*.nc in {args.run_dir}")
        eq_path = cands[-1]
    eq_path = os.path.abspath(eq_path)
    run_dir = args.run_dir or os.path.dirname(eq_path)
    outdir = args.outdir or run_dir
    os.makedirs(outdir, exist_ok=True)
    print(f"eq      : {eq_path}")

    with Dataset(eq_path) as nc:
        rminb = float(nc.variables["rminb"][...]); rmaxb = float(nc.variables["rmaxb"][...])
        zminb = float(nc.variables["zminb"][...]); zmaxb = float(nc.variables["zmaxb"][...])
        mtor = int(nc.variables["mtor"][...]) if "mtor" in nc.variables else 1
        t = args.time_index
        BR = np.ascontiguousarray(nc.variables["B_R"][t], dtype=float)
        Bp = np.ascontiguousarray(nc.variables["B_phi"][t], dtype=float)
        BZ = np.ascontiguousarray(nc.variables["B_Z"][t], dtype=float)

    nphi, nz, nr = BR.shape
    phimax = 2 * np.pi / mtor
    phi_max = args.phi_max_deg if args.phi_max_deg is not None else 180.0 / mtor
    planes = np.radians(np.linspace(0.0, phi_max, args.n_phi))

    _F.update(dict(
        BR=BR, Bp=Bp, BZ=BZ, box=(rminb, rmaxb, zminb, zmaxb), phimax=phimax,
        dR=(rmaxb - rminb) / (nr - 1), dZ=(zmaxb - zminb) / (nz - 1), dP=phimax / nphi,
        h=phimax / args.n_substep, nturns=args.n_turns, nspt=args.n_substep,
        planes=planes,
    ))

    # ── seeds: radial fan at box mid-Z + extra density outboard (edge surfaces) ──
    z_seed = args.z_seed if args.z_seed is not None else 0.5 * (zminb + zmaxb)
    r0 = rminb + 0.02 * (rmaxb - rminb)
    r1 = rmaxb - 0.02 * (rmaxb - rminb)
    Rmain = np.linspace(r0, r1, args.n_seeds_r)
    if args.n_seeds_outer > 0:
        r_out0 = r0 + args.outer_frac * (r1 - r0)
        Router = np.linspace(r_out0, r1, args.n_seeds_outer)
        Rseeds = np.unique(np.concatenate([Rmain, Router]))
    else:
        Rseeds = Rmain
    if args.n_seeds_z > 1:
        Zseeds = np.linspace(zminb + 0.05 * (zmaxb - zminb), zmaxb - 0.05 * (zmaxb - zminb),
                             args.n_seeds_z)
    else:
        Zseeds = [z_seed]
    seeds = [(float(r), float(z)) for z in Zseeds for r in Rseeds]
    print(f"mtor={mtor}  box R[{rminb:.3f},{rmaxb:.3f}] Z[{zminb:.3f},{zmaxb:.3f}]  "
          f"phi 0→{phi_max:.1f}° ({args.n_phi} planes)  {len(seeds)} seeds  "
          f"{args.n_turns} turns")

    nproc = args.nproc or os.cpu_count() or 1
    if nproc > 1:
        with Pool(nproc) as pool:
            results = pool.map(_trace, seeds)
    else:
        results = [_trace(s) for s in seeds]

    # results[seed][plane] = (M, 2) punctures — kept per seed so each field line
    # (≈ flux surface) gets its own colour.

    # ── overlays: vessel (black) + optimization surface (red dashed) ─────────────
    vessel_dat = args.vessel_dat
    if vessel_dat is None and run_dir:
        vc = sorted(glob.glob(os.path.join(run_dir, "vessel_*.dat")))
        vessel_dat = vc[0] if vc else None
    vessel = read_hint_vessel_dat(vessel_dat)
    if vessel:
        print(f"vessel  : {vessel_dat}")

    # optimization surface = the design's plasma boundary, sliced at each plane's
    # true cylindrical phi (reuses the vessel-module slicer).
    opt_rings = None
    json_path = args.json
    if json_path is None and run_dir:
        jj = sorted(glob.glob(os.path.join(run_dir, "*.json")))
        json_path = jj[0] if jj else None
    if json_path and os.path.exists(json_path):
        try:
            from preprocessing.simsopt_io import load_design, extract_lcfs_highres
            from preprocessing.vessel import (_slice_surface_at_cylindrical_phi,
                                              _resample_closed_rz)
            surf = load_design(json_path).surf
            g = extract_lcfs_highres(surf, n_phi=360, n_theta=256)   # (nphi, ntheta, 3)
            if g is None:
                raise RuntimeError("could not sample boundary")
            g = np.concatenate([g, g[:, :1, :]], axis=1)             # close poloidally
            opt_rings = [_resample_closed_rz(_slice_surface_at_cylindrical_phi(g, float(a)), 220)
                         for a in planes]
            print(f"opt surf: {json_path}")
        except Exception as e:
            print(f"opt surf: skipped ({e})")

    # ── figure: gapless grid (same idiom as hint_3x3) ────────────────────────────
    n = len(planes)
    ncols = int(np.ceil(np.sqrt(n)))
    nrows = int(np.ceil(n / ncols))
    R_span, Z_span = rmaxb - rminb, zmaxb - zminb
    cell_w = 2.6
    cell_h = cell_w * Z_span / R_span
    lm, rm, tm, bm = 0.55, 0.35, 0.55, 0.45
    figw = ncols * cell_w + lm + rm
    figh = nrows * cell_h + tm + bm
    fig, axes = plt.subplots(nrows, ncols, figsize=(figw, figh),
                             sharex=True, sharey=True,
                             gridspec_kw={"hspace": 0, "wspace": 0}, squeeze=False)

    planes_deg = np.degrees(planes)
    for k in range(n):
        ax = axes[k // ncols][k % ncols]
        # punctures — one colour per field line / seed (tab20, like the manifold plots)
        for si, seed_res in enumerate(results):
            pts = seed_res[k]
            if pts.size:
                ax.scatter(pts[:, 0], pts[:, 1], s=args.dot_size, color=_cat_color(si),
                           edgecolors="none", linewidths=0, rasterized=True)
        if opt_rings is not None:
            rz = opt_rings[k]
            ax.plot(rz[:, 0], rz[:, 1], "r--", lw=1.0, zorder=5)
        if vessel:
            _, vphis, RZ = vessel
            j = int(np.argmin(np.abs(vphis - (planes_deg[k] % (360.0 / vessel[0])))))
            vr, vz = RZ[j, :, 0], RZ[j, :, 1]
            ax.plot(np.append(vr, vr[0]), np.append(vz, vz[0]), "k-", lw=1.0, zorder=6)
        ax.text(0.03, 0.97, f"φ={planes_deg[k]:.1f}°", transform=ax.transAxes,
                fontsize=8, va="top", ha="left",
                bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=2))
        ax.set_xlabel("R [m]", fontsize=8)
        ax.set_ylabel("Z [m]", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.label_outer()

    for k in range(n, nrows * ncols):
        axes[k // ncols][k % ncols].set_visible(False)

    axes[0, 0].set_xlim(rminb, rmaxb)
    axes[0, 0].set_ylim(zminb, zmaxb)
    l, r = lm / figw, 1.0 - rm / figw
    b, t_ = bm / figh, 1.0 - tm / figh
    fig.subplots_adjust(left=l, right=r, top=t_, bottom=b, hspace=0, wspace=0)

    # legend (vessel / optimization surface)
    from matplotlib.lines import Line2D
    leg = [Line2D([0], [0], color="k", lw=1.0, label="vessel")]
    if opt_rings is not None:
        leg.append(Line2D([0], [0], color="r", lw=1.0, ls="--", label="optimization surface"))
    fig.legend(handles=leg, fontsize=8, loc="upper right",
               bbox_to_anchor=(r, t_ + tm / figh * 0.9))

    run_name = os.path.basename(os.path.normpath(run_dir))
    fig.suptitle(f"HINT Poincaré (flux surfaces)  —  {run_name}  (t-index {t})",
                 fontsize=11, x=(l + r) / 2)

    out_png = os.path.join(outdir, "hint_poincare_3x3.png")
    plt.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"saved   : {out_png}")


if __name__ == "__main__":
    main()
