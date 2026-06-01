#!/usr/bin/env python3
"""Pre-generate the shared mgrid (and vessel file) for a flare_analysis run.

Run once before the analysis jobs so they all reuse one cached mgrid NetCDF
instead of regenerating the BiotSavart field five times in parallel (which would
race on the cache file).  Writes:

    <mgrid_dir>/mgrid_<vessel>_nr<NR>_nz<NZ>_nphi<NPHI>.nc
    <mgrid_dir>/vessel_from_json.kisslinger   (only when --vessel json)

``--json`` is required.
"""

import argparse
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
DATA_DIR = os.path.join(os.path.dirname(REPO_ROOT), 'data')

p = argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--json', required=True)
p.add_argument('--vessel', default='extended')
p.add_argument('--mgrid_dir', required=True)
p.add_argument('--nr', type=int, default=128)
p.add_argument('--nz', type=int, default=128)
p.add_argument('--nphi', type=int, default=64)
args = p.parse_args()

sys.path.insert(0, os.path.join(REPO_ROOT, 'src'))
from preprocessing.simsopt_io import load_design
from preprocessing.flare_model import resolve_vessel_file, generate_or_load_mgrid

os.makedirs(args.mgrid_dir, exist_ok=True)

print(f'Loading design: {args.json}')
design = load_design(args.json)
vessel_file, units, label = resolve_vessel_file(
    design, args.vessel, DATA_DIR, args.mgrid_dir)
print(f'  vessel: {label}  ({vessel_file})')

mgrid_tag = f'mgrid_{label}_nr{args.nr}_nz{args.nz}_nphi{args.nphi}.nc'
mgrid_file = generate_or_load_mgrid(
    design, vessel_file, units, os.path.join(args.mgrid_dir, mgrid_tag),
    nr=args.nr, nz=args.nz, nphi=args.nphi)
print(f'mgrid ready: {mgrid_file}')
