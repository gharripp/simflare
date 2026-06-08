#!/usr/bin/env python
"""Create STAR_Lite VMEC inputs from a SIMSOPT JSON file.

This script intentionally defaults to writing inputs only. Use --run-fixed or
--run-free-boundary after checking the generated input and mgrid resolution.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
from simsopt.geo import ToroidalFlux
from simsopt.mhd import Vmec
from simsopt.util import MpiPartition, proc0_print

# src/ is on sys.path via the env's simsopt_playground.pth.
from preprocessing.simsopt_io import load_design, magnetic_axis_xyz


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("json", help="SIMSOPT design JSON")
    p.add_argument("--outdir", default="./vmec_star_lite_output")
    p.add_argument("--tag", default=None)
    p.add_argument("--beta-percent", type=float, default=0.0)
    p.add_argument("--imin", type=float, default=0.0, help="Minimum toroidal current profile value in A")
    p.add_argument("--debug-grid", action="store_true", help="Use low VMEC/mgrid resolution for smoke tests")
    p.add_argument("--write-mgrid", action="store_true", help="Also write an mgrid file and free-boundary input")
    p.add_argument("--run-fixed", action="store_true", help="Run fixed-boundary VMEC before free-boundary setup")
    p.add_argument("--run-free-boundary", action="store_true", help="Run free-boundary VMEC after writing mgrid")
    p.add_argument("--nphi", type=int, default=None, help="mgrid phi points per field period")
    p.add_argument("--nr", type=int, default=None)
    p.add_argument("--nz", type=int, default=None)
    # Explicit mgrid box [m]; if all four are set they override the LCFS±expansion
    # default (used by the workflow to make the mgrid cover the whole vessel).
    p.add_argument("--rmin", type=float, default=None)
    p.add_argument("--rmax", type=float, default=None)
    p.add_argument("--zmin", type=float, default=None)
    p.add_argument("--zmax", type=float, default=None)
    return p


def main() -> None:
    args = parser().parse_args()
    json_path = Path(args.json).resolve()
    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    mpi = MpiPartition(ngroups=1)

    # load_design handles both archive layouts transparently:
    #   nested (designA): BoozerSurface at data[0][0], axis curves at data[2]
    #   flat   (star_flake): BoozerSurface at data[0], axis curve at data[1]
    design = load_design(json_path)
    surf = design.surf
    biotsavart = design.bs

    tag = args.tag
    if tag is None:
        tag = f"{json_path.stem}_beta_{args.beta_percent:g}_Imin_{args.imin:g}"

    # On-axis B0 (for the pressure scale at finite beta). Fall back to the
    # surface centroid if the archive has no magnetic-axis curve.
    axis_xyz = magnetic_axis_xyz(design.raw)
    if axis_xyz is None:
        proc0_print("WARNING: no magnetic-axis curve in archive; "
                    "using surface-centroid B for B0 estimate")
        axis_xyz = surf.gamma().reshape(-1, 3).mean(axis=0, keepdims=True)
    biotsavart.set_points(np.ascontiguousarray(axis_xyz))
    b_axis = biotsavart.AbsB()
    b0 = float(np.mean(b_axis))
    mu0 = 4.0e-7 * np.pi
    beta = args.beta_percent / 100.0
    p0 = beta * b0**2 / mu0
    p1 = -p0
    i1 = 4.0 * args.imin
    i2 = -i1

    proc0_print(f"JSON: {json_path}")
    proc0_print(f"surface: nfp={surf.nfp} mpol={surf.mpol} ntor={surf.ntor} stellsym={surf.stellsym}")
    proc0_print(f"B0(axis mean)={b0:.8e} T, Bmin={np.min(b_axis):.8e}, Bmax={np.max(b_axis):.8e}")
    proc0_print(f"minor_radius={surf.minor_radius():.8e}")
    proc0_print(f"phiedge={ToroidalFlux(surf, biotsavart).J():.8e}")
    proc0_print(f"pressure p(s) = {p0:.8e} + ({p1:.8e}) s")
    proc0_print(f"current profile coeffs ac = [0, {i1:.8e}, {i2:.8e}], curtor={i1/6.0:.8e}")

    vmec = Vmec(mpi=mpi, verbose=True)
    vmec.boundary = surf
    vmec.indata.delt = 0.7
    vmec.indata.nstep = 200
    vmec.indata.mpol = surf.mpol
    vmec.indata.ntor = surf.ntor
    vmec.indata.nfp = surf.nfp
    vmec.indata.lasym = not surf.stellsym
    vmec.indata.phiedge = ToroidalFlux(surf, biotsavart).J()
    vmec.indata.ntheta = 0
    vmec.indata.nzeta = 0

    if args.debug_grid:
        vmec.indata.ns_array[:2] = [16, 0]
        vmec.indata.niter_array[:2] = [1000, 0]
        vmec.indata.ftol_array[:2] = [1e-9, 0]
    else:
        vmec.indata.ns_array[:3] = [16, 51, 101]
        vmec.indata.niter_array[:3] = [2000, 3000, 15000]
        vmec.indata.ftol_array[:3] = [1e-15, 1e-15, 1e-13]

    vmec.indata.pmass_type = "power_series"
    vmec.indata.am[:2] = [p0, p1]
    vmec.indata.pres_scale = 1.0
    vmec.indata.curtor = i1 / 6.0
    vmec.indata.ac[:3] = [0.0, i1, i2]
    vmec.indata.pcurr_type = "power_series"
    vmec.indata.ncurr = 1

    fixed_input = outdir / f"input.{tag}.fixed"
    if mpi.proc0_world:
        vmec.write_input(str(fixed_input))
    proc0_print(f"Wrote fixed-boundary input: {fixed_input}")

    if args.run_fixed:
        proc0_print("Running fixed-boundary VMEC")
        vmec_fixed = Vmec(str(fixed_input), mpi=mpi, verbose=True)
        vmec_fixed.run()

    if not args.write_mgrid and not args.run_free_boundary:
        return

    # mgrid box: explicit bounds (e.g. derived from the vessel by the workflow) win;
    # otherwise the LCFS bounding box expanded by `expansion` on each side.
    if None not in (args.rmin, args.rmax, args.zmin, args.zmax):
        rmin, rmax, zmin, zmax = args.rmin, args.rmax, args.zmin, args.zmax
        proc0_print("mgrid bounds: using explicit --rmin/--rmax/--zmin/--zmax")
    else:
        gamma = surf.gamma()
        r = np.sqrt(gamma[:, :, 0] ** 2 + gamma[:, :, 1] ** 2)
        expansion = 0.4
        rmin = (1.0 - expansion) * float(np.min(r))
        rmax = (1.0 + expansion) * float(np.max(r))
        zmin = (1.0 + expansion) * float(np.min(gamma[:, :, 2]))
        zmax = (1.0 + expansion) * float(np.max(gamma[:, :, 2]))

    if args.debug_grid:
        nphi = args.nphi or 64
        nr = args.nr or 64
        nz = args.nz or 64
    else:
        nphi = args.nphi or 512
        nr = args.nr or 512
        nz = args.nz or 512

    mgrid = outdir / f"mgrid.{tag}.nc"
    proc0_print(f"Writing mgrid: {mgrid}")
    proc0_print(f"mgrid bounds: r=[{rmin:.8e}, {rmax:.8e}], z=[{zmin:.8e}, {zmax:.8e}], nphi={nphi}, nr={nr}, nz={nz}")
    if mpi.proc0_world:
        biotsavart.to_mgrid(str(mgrid), nr=nr, nz=nz, nphi=nphi, rmin=rmin, rmax=rmax, zmin=zmin, zmax=zmax, nfp=surf.nfp)
    mpi.comm_world.Barrier()

    vmec.indata.lfreeb = True
    vmec.indata.mgrid_file = str(mgrid)
    vmec.indata.nzeta = nphi
    vmec.indata.extcur[0] = 1.0
    vmec.indata.lforbal = True
    if args.debug_grid:
        vmec.indata.mpol = min(6, surf.mpol)
        vmec.indata.ntor = min(6, surf.ntor)
        vmec.indata.ns_array[:2] = [16, 0]
        vmec.indata.niter_array[:2] = [1000, 0]
        vmec.indata.ftol_array[:2] = [1e-9, 0]
    else:
        vmec.indata.ns_array[:3] = [32, 84, 201]
        vmec.indata.niter_array[:3] = [2000, 5000, 30000]
        vmec.indata.ftol_array[:3] = [1e-14, 1e-13, 5e-14]

    free_input = outdir / f"input.{tag}.free"
    if mpi.proc0_world:
        vmec.write_input(str(free_input))
    proc0_print(f"Wrote free-boundary input: {free_input}")

    if args.run_free_boundary:
        proc0_print("Running free-boundary VMEC")
        vmec_free = Vmec(str(free_input), mpi=mpi, verbose=True)
        vmec_free.need_to_run_code = True
        vmec_free.run()


if __name__ == "__main__":
    main()
