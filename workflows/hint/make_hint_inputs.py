#!/usr/bin/env python3
"""Generate the MKVAC / MKFLX / MKLIM / HINT namelist inputs for a free-boundary
HINT run from a small set of geometry parameters.

This writes the four .inp files into a run directory. The actual tools are run by
run_designA.sh (which calls mkvac/mkflx/mklim then HINT). Defaults match the
validated designA star_lite case in HINT_Neu/run_designA_eq1.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from textwrap import dedent


def write_inputs(d: Path, *, tag, mtor, nr, nz, ntor,
                 rminb, rmaxb, zminb, zmaxb,
                 mgrid_file, vac_file, flx_file, limiter_file,
                 wout_file, vessel_file, eq_file, history_file,
                 beta, bt0, rstart, zstart, nstep, nstepb, dt_b,
                 flx_type, kprocs):
    grid = f"""\
  mtor     =  {mtor},
  nr       =  {nr},
  nz       =  {nz},
  ntor     =  {ntor},
  rminb    =  {rminb},
  rmaxb    =  {rmaxb},
  zminb    =  {zminb},
  zmaxb    =  {zmaxb},"""

    (d / "mkvac.inp").write_text(dedent(f"""\
 &nlinp1
  vac_form = 'netcdf',
  vac_file = '{vac_file}',
{grid}
 &end
 &nlinp_coil_dat
  lsymmetry   = .false.,
  mag_form    = 'mgrid',
  file_format = 'netcdf',
  mag_file    = '{mgrid_file}',
  extcur(1)   = 1.0,
  cturn(1)    = 1.0,
  badjust     = 1.0,
 &end
"""))

    (d / "mklim.inp").write_text(dedent(f"""\
 &nlinp
  lim_form     = 'netcdf',
  lim_file     = '{limiter_file}',
  vessel_model = '3D',
  vessel_file  = '{vessel_file}',
{grid}
 &end
"""))

    (d / "mkflx.inp").write_text(dedent(f"""\
 &nlinp1
  flx_form    = 'netcdf',
  flx_file    = '{flx_file}',
  file_format = 'nc',
  wout_file   = '{wout_file}',
{grid}
  ntheta      =  181,
  slimit      =  1.0,
 &end
"""))

    (d / "hint.inp").write_text(dedent(f"""\
 &mpi_inp1
  iprocs = 1,
  jprocs = 1,
  kprocs = {kprocs}
 /
 &nlinp1
  lfile    = .true.,
  run_mode = 'initial',
  flx_type = '{flx_type}'
 /
 &nlinp2
  beta    = {beta},
  bt0     = {bt0},
  am0(0)  = 1.0,
  nstep   = {nstep},
  nsave   = 5
 /
 &nlinp3
{grid}
 /
 &nlinp4
  rstart = {rstart},
  zstart = {zstart}
 /
 &nlinp5
  lpedge = .false.
 /
 &stepa_inp1
  h_in  = 0.01,
  lc_in = 2.0
 /
 &stepb_inp1
  nstepb = {nstepb},
  dt_b   = {dt_b}
 /
 &fopen_stepb
  historyb_file = '{history_file}'
 /
 &fopen
  file_type    = 'netcdf',
  vac_file     = '{vac_file}',
  flx_file     = '{flx_file}',
  limiter_file = '{limiter_file}',
  mag_file     = '{eq_file}'
 /
"""))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, default=Path("."))
    p.add_argument("--tag", default="designA")
    # grid box (must sit inside the mgrid box)
    p.add_argument("--mtor", type=int, default=2)
    p.add_argument("--nr", type=int, default=128)
    p.add_argument("--nz", type=int, default=128)
    p.add_argument("--ntor", type=int, default=64)
    p.add_argument("--rminb", type=float, default=0.30)
    p.add_argument("--rmaxb", type=float, default=0.72)
    p.add_argument("--zminb", type=float, default=-0.17)
    p.add_argument("--zmaxb", type=float, default=0.17)
    # files
    p.add_argument("--mgrid-file", default="mgrid_designA.nc")
    p.add_argument("--wout-file", default="wout_design_A.nc")
    p.add_argument("--vessel-file", default="vessel_3D_fixed2.dat")
    # physics
    p.add_argument("--beta", type=float, default=0.0001)
    p.add_argument("--bt0", type=float, default=0.0875)
    p.add_argument("--rstart", type=float, default=0.475)
    p.add_argument("--zstart", type=float, default=0.0)
    p.add_argument("--nstep", type=int, default=20)
    p.add_argument("--nstepb", type=int, default=50)
    p.add_argument("--dt-b", type=float, default=0.00002)
    p.add_argument("--flx-type", default="file", choices=["file", "calc"])
    p.add_argument("--kprocs", type=int, default=4)
    args = p.parse_args()

    args.dir.mkdir(parents=True, exist_ok=True)
    t = args.tag
    write_inputs(
        args.dir, tag=t, mtor=args.mtor, nr=args.nr, nz=args.nz, ntor=args.ntor,
        rminb=args.rminb, rmaxb=args.rmaxb, zminb=args.zminb, zmaxb=args.zmaxb,
        mgrid_file=args.mgrid_file,
        vac_file=f"vac_{t}.nc", flx_file=f"flx_{t}.nc",
        limiter_file=f"limiter_{t}.nc",
        wout_file=args.wout_file, vessel_file=args.vessel_file,
        eq_file=f"eq_{t}.nc", history_file=f"history_{t}.txt",
        beta=args.beta, bt0=args.bt0, rstart=args.rstart, zstart=args.zstart,
        nstep=args.nstep, nstepb=args.nstepb, dt_b=args.dt_b,
        flx_type=args.flx_type, kprocs=args.kprocs)
    print(f"wrote mkvac.inp mkflx.inp mklim.inp hint.inp into {args.dir}")


if __name__ == "__main__":
    main()
