#!/usr/bin/env python3
"""Write a HINT 3D vessel .dat for MKLIM, from either a simsopt JSON's embedded
vessel SDF (default) or a Kisslinger boundary file (--kisslinger).

Thin CLI around ``preprocessing.hint_flux.hint_vessel_dat``; all the geometry —
true cylindrical-phi slicing, arclength resampling, Kisslinger reading — lives in
``src/preprocessing`` (vessel.py, kisslinger.py) and is shared with the other
workflows. This script only wires the CLI to those utils.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("json", type=Path, help="simsopt design JSON (vessel SDF source)")
    p.add_argument("output", type=Path, help="HINT 3D vessel .dat path")
    p.add_argument("--nfp", type=int, default=None,
                   help="field periods (default: from the design surface / vessel)")
    p.add_argument("--nu", type=int, default=500, help="poloidal points per slice")
    p.add_argument("--nv", type=int, default=91, help="toroidal slices over one field period")
    p.add_argument("--nphi-sample", type=int, default=3600,
                   help="dense phi sampling for SDF slicing")
    p.add_argument("--kisslinger", type=Path, default=None,
                   help="build the vessel from this Kisslinger boundary file (R/Z in cm) "
                        "instead of the JSON's embedded SDF")
    p.add_argument("--desc-path", default="/data/common/raffael.wendlinger/simflare/ext",
                   help="path containing the star_lite_design package")
    p.add_argument("--bounds-out", default=None, metavar="FILE",
                   help="also write the vessel bbox 'rmin rmax zmin zmax' [m] to this file")
    args = p.parse_args()

    if args.desc_path:
        sys.path.insert(0, args.desc_path)
    # src/ is on sys.path via the env's simsopt_playground.pth.
    from preprocessing.hint_flux import hint_vessel_dat

    if args.kisslinger is not None:
        from preprocessing.kisslinger import load_kisslinger
        nfp = args.nfp
        if nfp is None:
            vessel = load_kisslinger(str(args.kisslinger), units="cm")
            nfp = int(getattr(vessel, "symmetry", 2) or 2)
        print(f"vessel: kisslinger {args.kisslinger}  nfp={nfp}  nu={args.nu}  nv={args.nv}",
              flush=True)
        out, (rmin, rmax, zmin, zmax) = hint_vessel_dat(
            args.output, kisslinger=args.kisslinger, nfp=nfp, nu=args.nu, nv=args.nv)
    else:
        from preprocessing.simsopt_io import load_design
        design = load_design(args.json)
        if design.vessel_sdf is None:
            raise SystemExit(
                "No vessel SDF found in JSON. Pass --kisslinger <boundary.kisslinger> "
                "to build the vessel from a boundary file instead.")
        nfp = args.nfp if args.nfp is not None else int(design.nfp)
        print(f"vessel: {type(design.vessel_sdf).__name__}  nfp={nfp}  "
              f"nu={args.nu}  nv={args.nv}", flush=True)
        out, (rmin, rmax, zmin, zmax) = hint_vessel_dat(
            args.output, sdf=design.vessel_sdf, nfp=nfp, nu=args.nu, nv=args.nv,
            n_phi_sample=args.nphi_sample)

    print(f"wrote {out}: R={rmin:.4f}..{rmax:.4f} Z={zmin:.4f}..{zmax:.4f} (m)", flush=True)

    if args.bounds_out:
        with open(args.bounds_out, "w") as fh:
            fh.write(f"{rmin:.8e} {rmax:.8e} {zmin:.8e} {zmax:.8e}\n")
        print(f"wrote bounds: {args.bounds_out}", flush=True)


if __name__ == "__main__":
    main()
