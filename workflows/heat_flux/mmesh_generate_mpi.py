#!/usr/bin/env python3
"""
MPI-parallel mmesh generation — run via srun or mpirun, NOT directly.

All MPI ranks call model.init() and flare_mmesh.generator() in lockstep.
Only rank 0 writes tag files and prints progress.

Called automatically from heat_flux.py when SLURM_NTASKS > 1.
Direct use (from repo root):
    srun -n 32 python workflows/heat_flux/mmesh_generate_mpi.py \\
        --outdir  runs/heat_flux/<tag>/ \\
        --mgrid   runs/heat_flux/<tag>/mgrid_nr128_nz128_nphi64.nc \\
        --vessel  /data/.../extended_vessel.kisslinger \\
        --vessel-units cm \\
        --axis    runs/heat_flux/<tag>/magnetic_axis.dat \\
        --params  runs/heat_flux/<tag>/mmesh_params.namelist \\
        --tag     nt36_np60_dr0.0050_...
"""

import argparse, os, sys
import numpy as np

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--outdir',       required=True)
parser.add_argument('--mgrid',        required=True)
parser.add_argument('--vessel',       required=True,  help='Kisslinger vessel file path')
parser.add_argument('--vessel-units', default='cm')
parser.add_argument('--axis',         required=True,  help='magnetic_axis.dat path')
parser.add_argument('--params',       required=True,  help='mmesh namelist file (.namelist)')
parser.add_argument('--tag',          required=True,  help='mmesh cache tag string')
args = parser.parse_args()

# ── MPI setup ─────────────────────────────────────────────────────────────────
from mpi4py import MPI
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
nproc = comm.Get_size()

if rank == 0:
    print(f'[mmesh_generate_mpi] nproc={nproc}  outdir={args.outdir}', flush=True)

# ── change to outdir (FLARE writes mmesh.nc relative to cwd) ──────────────────
os.chdir(args.outdir)

# ── read mmesh namelist (all ranks need it) ────────────────────────────────────
with open(args.params) as f:
    mmesh_params = f.read()

# ── FLARE imports (all ranks) ──────────────────────────────────────────────────
from flare        import model
from flare        import mmesh as flare_mmesh

# ── initialize FLARE model (all ranks must call this) ─────────────────────────
if rank == 0:
    print(f'  Initializing FLARE model ...', flush=True)
boundary = {'wall': model.Torosurf(args.vessel, stellarator_symmetry=True,
                                   units=args.vessel_units)}
equi3d   = model.Equi3d_Mgrid(args.mgrid, amplitudes=np.ones(1))
model.init(boundary, equi3d, args.axis)
comm.Barrier()

# ── mmesh tasks (same as heat_flux.py) ────────────────────────────────────────
mmesh_tasks    = np.full(6, True, dtype=bool)
mmesh_tasks[1] = False   # assert_equi2d crashes for 3D equilibria
mmesh_tasks[3] = False   # divertor plates — not needed
mmesh_tasks[4] = False
mmesh_tasks[5] = False

# ── run generator (all ranks participate via MPI round-robin) ─────────────────
if rank == 0:
    print(f'  Running flare_mmesh.generator (nproc={nproc}) ...', flush=True)
    print('  ---- FLARE output starts ----', flush=True)

flare_mmesh.generator(mmesh_params, mmesh_tasks)
comm.Barrier()

# ── write tag file (rank 0 only) ──────────────────────────────────────────────
if rank == 0:
    print('  ---- FLARE output ends ----', flush=True)
    tag_file = os.path.join(args.outdir, 'mmesh_params.txt')
    with open(tag_file, 'w') as f:
        f.write(args.tag)
    # Verify output
    mmesh_nc = os.path.join(args.outdir, 'mmesh.nc')
    mmesh_err = os.path.join(args.outdir, 'mmesh_error.nc')
    if os.path.exists(mmesh_nc):
        print(f'  mmesh.nc written ({os.path.getsize(mmesh_nc)//1024:,} KB)', flush=True)
    elif os.path.exists(mmesh_err):
        print(f'  mmesh_error.nc written (wall-terminating tubes present — normal)',
              flush=True)
        # Rename so heat_flux.py finds it as mmesh.nc
        # (heat_flux.py checks mmesh.nc first, mmesh_error.nc as fallback)
    else:
        print('ERROR: neither mmesh.nc nor mmesh_error.nc was created!', flush=True)
        sys.exit(1)
    print('  Done.', flush=True)
