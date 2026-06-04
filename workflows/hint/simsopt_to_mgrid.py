#!/usr/bin/env python3
"""Write a MAKEGRID-format mgrid NetCDF from a simsopt design JSON.

Loads the coils from a simsopt JSON (BoozerSurface-based star_lite designs),
evaluates the Biot-Savart vacuum field on a cylindrical (R, phi, Z) grid over
one field period, and writes a single-coil-group NetCDF mgrid with the coil
currents baked into br_001/bp_001/bz_001. Load it in MKVAC with extcur=1.0.

Adapted from flare/export_simsopt_design_to_mgrid.py, but fed directly from the
simsopt coils (curve.gamma() filaments + current.get_value()) instead of an
intermediate FLARE coilset .dat.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

# src/ is on sys.path via the env's simsopt_playground.pth.
from preprocessing.simsopt_io import load_design

MU0_OVER_4PI = 1.0e-7


def load_coils(json_path: str):
    """Return (coils, nfp) from a simsopt design JSON.

    Uses load_design, which handles both the nested (designA, BoozerSurface at
    data[0][0]) and flat (star_flake, BoozerSurface at data[0]) layouts.
    """
    design = load_design(json_path)
    return design.bs.coils, int(design.nfp)


def coil_filaments(coils):
    """Return (midpoints, current_dl) arrays summed over all coil segments."""
    midpoints = []
    current_dl = []
    for coil in coils:
        xyz = np.asarray(coil.curve.gamma(), dtype=float)
        if np.linalg.norm(xyz[0] - xyz[-1]) > 1.0e-10:
            xyz = np.vstack([xyz, xyz[0]])  # close the loop
        current = float(coil.current.get_value())
        dl = np.diff(xyz, axis=0)
        midpoints.append(0.5 * (xyz[:-1] + xyz[1:]))
        current_dl.append(current * dl)
    return np.vstack(midpoints), np.vstack(current_dl)


def biot_savart(points, midpoints, current_dl):
    out = np.zeros((len(points), 3), dtype=float)
    for midpoint, idl in zip(midpoints, current_dl):
        r = points - midpoint[None, :]
        rnorm2 = np.einsum("ij,ij->i", r, r)
        mask = rnorm2 > 1.0e-20
        rnorm3 = rnorm2[mask] * np.sqrt(rnorm2[mask])
        out[mask] += MU0_OVER_4PI * np.cross(idl, r[mask]) / rnorm3[:, None]
    return out


def evaluate_on_grid(midpoints, current_dl, *, nfp, nr, nz, nphi,
                     rmin, rmax, zmin, zmax, chunk_size=8192):
    r = np.linspace(rmin, rmax, nr)
    z = np.linspace(zmin, zmax, nz)
    phi = np.linspace(0.0, 2.0 * np.pi / nfp, nphi, endpoint=False)
    rr, zz = np.meshgrid(r, z, indexing="xy")

    br = np.empty((nphi, nz, nr))
    bp = np.empty_like(br)
    bz = np.empty_like(br)

    for ip, ph in enumerate(phi):
        c, s = np.cos(ph), np.sin(ph)
        pts = np.column_stack([rr.ravel() * c, rr.ravel() * s, zz.ravel()])
        parts = [biot_savart(pts[i:i + chunk_size], midpoints, current_dl)
                 for i in range(0, len(pts), chunk_size)]
        bxyz = np.vstack(parts)
        bx = bxyz[:, 0].reshape(nz, nr)
        by = bxyz[:, 1].reshape(nz, nr)
        br[ip] = bx * c + by * s
        bp[ip] = -bx * s + by * c
        bz[ip] = bxyz[:, 2].reshape(nz, nr)
        print(f"phi slice {ip + 1:03d}/{nphi:03d}", flush=True)
    return br, bp, bz


def _s30(text):
    return np.array(list(text[:30].ljust(30, "_")), dtype="S1")


def write_mgrid(path, *, nfp, rmin, rmax, zmin, zmax, br, bp, bz,
                coil_group="simsopt"):
    nphi, nz, nr = br.shape
    with Dataset(path, "w", format="NETCDF3_64BIT_OFFSET") as nc:
        nc.createDimension("stringsize", 30)
        nc.createDimension("external_coil_groups", 1)
        nc.createDimension("external_coils", 1)
        nc.createDimension("dim_00001", 1)
        nc.createDimension("rad", nr)
        nc.createDimension("zee", nz)
        nc.createDimension("phi", nphi)

        nc.createVariable("coil_group", "S1",
                          ("external_coil_groups", "stringsize"))[0, :] = _s30(coil_group)
        nc.createVariable("mgrid_mode", "S1", ("dim_00001",))[0] = b"S"
        nc.createVariable("raw_coil_cur", "f8", ("external_coils",))[:] = [1.0]

        for name, value in {"ir": nr, "jz": nz, "kp": nphi,
                            "nfp": nfp, "nextcur": 1}.items():
            nc.createVariable(name, "i4", ())[...] = np.int32(value)
        for name, value in {"rmin": rmin, "rmax": rmax,
                            "zmin": zmin, "zmax": zmax}.items():
            nc.createVariable(name, "f8", ())[...] = float(value)
        for name, values in {"br_001": br, "bp_001": bp, "bz_001": bz}.items():
            nc.createVariable(name, "f8", ("phi", "zee", "rad"))[:] = values


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("json", type=Path, help="simsopt design JSON")
    p.add_argument("output", type=Path, help="output mgrid NetCDF path")
    p.add_argument("--nfp", type=int, default=None,
                   help="field periods (default: from surface.nfp)")
    p.add_argument("--nr", type=int, default=129)
    p.add_argument("--nz", type=int, default=129)
    p.add_argument("--nphi", type=int, default=64)
    p.add_argument("--rmin", type=float, default=0.25)
    p.add_argument("--rmax", type=float, default=0.78)
    p.add_argument("--zmin", type=float, default=-0.22)
    p.add_argument("--zmax", type=float, default=0.22)
    p.add_argument("--coil-group", default="simsopt")
    args = p.parse_args()

    coils, nfp_json = load_coils(str(args.json))
    nfp = args.nfp if args.nfp is not None else nfp_json
    print(f"loaded {len(coils)} coils, nfp={nfp}", flush=True)

    midpoints, current_dl = coil_filaments(coils)
    print(f"writing {args.output}: R=[{args.rmin},{args.rmax}] "
          f"Z=[{args.zmin},{args.zmax}] nphi/nz/nr={args.nphi}/{args.nz}/{args.nr}",
          flush=True)
    br, bp, bz = evaluate_on_grid(
        midpoints, current_dl, nfp=nfp, nr=args.nr, nz=args.nz, nphi=args.nphi,
        rmin=args.rmin, rmax=args.rmax, zmin=args.zmin, zmax=args.zmax)
    write_mgrid(args.output, nfp=nfp, rmin=args.rmin, rmax=args.rmax,
                zmin=args.zmin, zmax=args.zmax, br=br, bp=bp, bz=bz,
                coil_group=args.coil_group)
    bmag = np.sqrt(br * br + bp * bp + bz * bz)
    print(f"done. |B| = {bmag.min():.4g} .. {bmag.max():.4g} T", flush=True)


if __name__ == "__main__":
    main()
