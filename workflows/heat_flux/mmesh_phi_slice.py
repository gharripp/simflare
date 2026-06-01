#!/usr/bin/env python3
"""
Extract and save one phi-plane cross-section from an mmesh.nc file.

One SLURM array task calls this script for a single phi_idx.  The plot
script (mmesh_3x3_plot.py) reassembles all slices into a 3×3 figure.

Usage (from repo root):
    python workflows/heat_flux/mmesh_phi_slice.py \\
        --mmesh  runs/heat_flux/orginal_designs/mmesh.nc \\
        --phi_idx 4 \\
        --n_phi   9 \\
        --json    /data/common/raffael.wendlinger/data/orginal_designs/designA_after_scaled.json \\
        --vessel  extended \\
        --outdir  runs/heat_flux/mmesh_3x3_orginal_designs_12345
"""

import argparse, os, sys
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.dirname(os.path.dirname(SCRIPT_DIR))
DATA_DIR   = os.path.join(os.path.dirname(REPO_ROOT), 'data')

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--mmesh',   required=True,          help='Path to mmesh.nc')
parser.add_argument('--phi_idx', required=True, type=int, help='Phi slice index (SLURM_ARRAY_TASK_ID)')
parser.add_argument('--n_phi',   default=9,    type=int, help='Total number of phi slices (default: 9)')
parser.add_argument('--json',    default=None,            help='Simsopt JSON for LCFS overlay')
parser.add_argument('--vessel',  default='extended',      help='Vessel name or kisslinger path')
parser.add_argument('--outdir',  required=True,           help='Output root directory')
args = parser.parse_args()

MMESH_PATH = os.path.abspath(args.mmesh)
if not os.path.exists(MMESH_PATH):
    sys.exit(f'ERROR: mmesh not found: {MMESH_PATH}')

# output: phi_data/phi<idx>_n<n>/mmesh_slice.npz
SLICE_DIR = os.path.join(args.outdir, 'phi_data',
                         f'phi{args.phi_idx:02d}_n{args.n_phi}')
os.makedirs(SLICE_DIR, exist_ok=True)
OUT_NPZ = os.path.join(SLICE_DIR, 'mmesh_slice.npz')

print(f'phi_idx={args.phi_idx}/{args.n_phi}  mmesh={os.path.basename(MMESH_PATH)}')
print(f'output : {OUT_NPZ}')

# ── load mmesh ────────────────────────────────────────────────────────────────
from flare.mmesh.unstructured import Mmesh
mmesh   = Mmesh.loadnc(MMESH_PATH)
phi_arr = mmesh.phi
nphi    = int(mmesh.nphi)

# map phi_idx (0..n_phi-1) → actual phi plane index (0..nphi-2)
# The last phi plane (iphi=nphi-1) uses half-open intervals so it always has 0 tubes.
iphi    = int(round(np.linspace(0, nphi - 2, args.n_phi)[args.phi_idx]))
phi_deg = float(phi_arr[iphi])
print(f'  iphi={iphi}  phi={phi_deg:.2f}°  ntubes={mmesh.ntubes:,}')

# ── extract flux-tube wireframe (bypasses MOOSE view() to avoid dtype bug) ────
rz     = mmesh.rzmesh(iphi, 0)
nodes  = rz.nodes                           # (nnodes, 2) float64
x, y   = nodes[:, 0], nodes[:, 1]
quads  = np.asarray(rz.quads, dtype=np.int32)  # (ncells, 4)

i0 = quads.ravel()
i1 = np.roll(quads, -1, 1).ravel()
pairs    = np.column_stack([np.minimum(i0, i1), np.maximum(i0, i1)])
edge_idx = np.unique(pairs, axis=0).astype(np.int32)   # (n_edges, 2)
print(f'  nodes={len(x):,}  edges={len(edge_idx):,}')

# ── vessel slice ──────────────────────────────────────────────────────────────
vessel_R = vessel_Z = np.empty(0)
half_period = 90.0   # updated below from JSON if available
try:
    from moose.geometry.surfaces.torosurf import Torosurf
    vpath = args.vessel
    if not os.path.exists(vpath):
        vpath = os.path.join(DATA_DIR, 'boundries', f'{args.vessel}_vessel.kisslinger')
    if os.path.exists(vpath):
        vessel = Torosurf.loadtxt(vpath, units='cm')
        # phi_deg is already in [0°, half_period] — pass directly, no modulo
        vc = vessel.rzslice(phi_deg, units='m').nodes
        vessel_R, vessel_Z = vc[:, 0], vc[:, 1]
        print(f'  vessel: R=[{vessel_R.min():.3f}, {vessel_R.max():.3f}]  '
              f'Z=[{vessel_Z.min():.3f}, {vessel_Z.max():.3f}]')
    else:
        print(f'  WARNING: vessel file not found: {vpath}')
except Exception as e:
    print(f'  WARNING: vessel load failed: {e}')

# ── LCFS from JSON ────────────────────────────────────────────────────────────
lcfs_R = lcfs_Z = np.empty(0)
if args.json and os.path.exists(args.json):
    try:
        from simsopt._core import load as simsopt_load
        from simsopt.geo import SurfaceXYZTensorFourier
        data    = simsopt_load(args.json)
        bs_surf = data[0][0] if isinstance(data[0], (list, tuple)) else data[0]
        surf    = bs_surf.surface
        half_period = 360.0 / surf.nfp   # full field period; mmesh covers [0, half_period/2]
        surf_hi = SurfaceXYZTensorFourier(
            mpol=surf.mpol, ntor=surf.ntor, nfp=surf.nfp, stellsym=surf.stellsym,
            quadpoints_phi=np.linspace(0, 1, 128, endpoint=False),
            quadpoints_theta=np.linspace(0, 1, 256, endpoint=False))
        surf_hi.x = surf.x.copy()
        gamma    = surf_hi.gamma()             # (128, ntheta, 3)
        phis_deg = np.linspace(0, 360, 128, endpoint=False)
        # phi_deg is in [0°, 90°] — look it up directly in the full 0–360° gamma array
        idx      = int(np.argmin(np.abs(phis_deg - phi_deg)))
        g        = gamma[idx]
        lcfs_R   = np.sqrt(g[:, 0]**2 + g[:, 1]**2)
        lcfs_Z   = g[:, 2]
        print(f'  LCFS loaded (nfp={surf.nfp}  half_period={half_period}°)')
    except Exception as e:
        print(f'  WARNING: LCFS load failed: {e}')

# ── save ──────────────────────────────────────────────────────────────────────
np.savez_compressed(OUT_NPZ,
    nodes_x   = x.astype(np.float32),
    nodes_y   = y.astype(np.float32),
    edges     = edge_idx,
    vessel_R  = vessel_R.astype(np.float32),
    vessel_Z  = vessel_Z.astype(np.float32),
    lcfs_R    = lcfs_R.astype(np.float32),
    lcfs_Z    = lcfs_Z.astype(np.float32),
    phi_deg   = np.float32(phi_deg),
    phi_idx   = np.int32(args.phi_idx),
    half_period = np.float32(half_period),
)
print(f'  Saved: {OUT_NPZ}  ({os.path.getsize(OUT_NPZ)//1024} KB)')
