"""High-resolution Poincaré trace of nested flux surfaces (for Blender rendering).

Seeds ``n_surf`` field lines along the axis→LCFS line over a radial band
(default ~0.5a … 0.95a) and traces them with simsopt ``compute_fieldlines``,
recording the puncture cloud of each surface at every toroidal plane of the half
field period.  One trace per seed records all planes at once, so the toroidal
resolution (``--n-phi``) can be far higher than the manifold tracer's fixed 9.

Writes a ``flux/`` subfolder of the run dir for
``preprocessing.flux_surfaces`` → ``workflows/blender/flux_surfaces_to_json.py``::

    flux/meta.txt            nfp,<int> / n_surf,<int> / frac_lo,.. / frac_hi,..
    flux/phis.txt            phi planes (turns) over the half period
    flux/flux_<s>_<i>.txt    surface s, plane i: comma-separated R,Z punctures

Run under MPI (rank 0 writes), from the repo root:

    mpirun -n 16 python workflows/blender/flux_surfaces_trace.py \
        runs/manifolds/<config>/<config>.json --out runs/manifolds/<config> \
        --n-surf 6 --n-phi 17 --frac-lo 0.5 --frac-hi 0.95
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from preprocessing.simsopt_io import load_design          # noqa: E402
from analysis.manifolds import (                          # noqa: E402
    axis_and_xpoint_curves, curve_rz_at_phi, half_period_planes)


def _outboard_lcfs_rz(surf, phi_turns: float = 0.0) -> np.ndarray:
    """Outboard (max-R) point ``[R, Z]`` of the optimization surface at *phi_turns*."""
    xyz = np.asarray(surf.cross_section(phi_turns, thetas=200))
    R = np.hypot(xyz[:, 0], xyz[:, 1])
    k = int(np.argmax(R))
    return np.array([R[k], xyz[k, 2]])


def _lcfs_classifier(surf):
    """A `SurfaceClassifier` on the optimization surface — the field-line stop boundary."""
    from simsopt.geo import SurfaceXYZTensorFourier, SurfaceClassifier
    hi = SurfaceXYZTensorFourier(
        mpol=surf.mpol, ntor=surf.ntor, nfp=surf.nfp, stellsym=surf.stellsym,
        quadpoints_phi=np.linspace(0, 1, 64, endpoint=False),
        quadpoints_theta=np.linspace(0, 1, 64, endpoint=False))
    hi.x = surf.x.copy()
    return SurfaceClassifier(hi, h=0.03, p=2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_file", help="design archive JSON")
    ap.add_argument("--out", required=True, help="run dir (flux/ is written under it)")
    ap.add_argument("--index", type=int, default=0,
                    help="bundled-config index for multi-config archives")
    ap.add_argument("--n-surf", type=int, default=6, help="number of nested surfaces")
    ap.add_argument("--n-phi", type=int, default=17,
                    help="toroidal planes over the half period (toroidal resolution)")
    ap.add_argument("--frac-lo", type=float, default=0.5,
                    help="innermost seed as a fraction of axis→LCFS")
    ap.add_argument("--frac-hi", type=float, default=0.95,
                    help="outermost seed as a fraction of axis→LCFS")
    ap.add_argument("--tmax", type=float, default=2e4, help="field-line length budget")
    ap.add_argument("--tol", type=float, default=1e-9, help="integrator tolerance")
    args = ap.parse_args()

    from simsopt.field import compute_fieldlines, LevelsetStoppingCriterion
    from simsopt.util import comm_world
    rank = 0 if comm_world is None else comm_world.rank

    dd = load_design(args.data_file)
    bs_surf = dd.raw[0][args.index] if isinstance(dd.raw[0], (list, tuple)) else dd.raw[0]
    bs, surf, nfp = bs_surf.biotsavart, bs_surf.surface, dd.nfp
    axis_curve, _ = axis_and_xpoint_curves(dd.raw)

    axis_rz, _ = curve_rz_at_phi(axis_curve, 0.0)
    edge_rz = _outboard_lcfs_rz(surf, 0.0)
    lo = axis_rz + args.frac_lo * (edge_rz - axis_rz)
    hi = axis_rz + args.frac_hi * (edge_rz - axis_rz)
    R0 = np.linspace(lo[0], hi[0], args.n_surf)
    Z0 = np.linspace(lo[1], hi[1], args.n_surf)

    phis_turns = half_period_planes(nfp, args.n_phi)
    phis = list(phis_turns * 2 * np.pi)

    if rank == 0:
        print(f"flux trace: nfp={nfp} n_surf={args.n_surf} n_phi={args.n_phi} "
              f"band={args.frac_lo}-{args.frac_hi}a  axis={axis_rz} edge={edge_rz}")

    sc = _lcfs_classifier(surf)
    _, res_phi_hits = compute_fieldlines(
        bs, R0, Z0, tmax=args.tmax, tol=args.tol, phis=phis,
        stopping_criteria=[LevelsetStoppingCriterion(sc.dist)], comm=comm_world)

    if rank != 0:
        return 0

    flux = os.path.join(args.out, "flux")
    os.makedirs(flux, exist_ok=True)
    np.savetxt(os.path.join(flux, "phis.txt"), phis_turns)
    with open(os.path.join(flux, "meta.txt"), "w") as f:
        f.write(f"nfp,{nfp}\nn_surf,{args.n_surf}\n"
                f"frac_lo,{args.frac_lo}\nfrac_hi,{args.frac_hi}\nn_phi,{args.n_phi}\n")

    total = 0
    for s, h in enumerate(res_phi_hits):
        h = np.atleast_2d(np.asarray(h))
        for i in range(len(phis)):
            if h.size:
                sel = h[h[:, 1] == i, 2:5]
            else:
                sel = np.empty((0, 3))
            if sel.size:
                RZ = np.column_stack((np.hypot(sel[:, 0], sel[:, 1]), sel[:, 2]))
            else:
                RZ = np.empty((0, 2))
            np.savetxt(os.path.join(flux, f"flux_{s}_{i}.txt"), RZ, delimiter=",")
            total += len(RZ)
    print(f"flux trace: wrote {args.n_surf}×{len(phis)} cross-sections "
          f"({total} punctures) -> {flux}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
