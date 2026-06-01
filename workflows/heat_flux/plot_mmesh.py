#!/usr/bin/env python3
"""
Quick visualizer for mmesh.nc / mmesh_error.nc files.

Usage:
    python workflows/heat_flux/plot_mmesh.py <mmesh.nc> [--vessel extended] [--json design.json]

Produces:
    mmesh_overview.png   — 4 cross-sections evenly distributed across half-period
    mmesh_detail.png     — zoomed near-LCFS view at phi=0 and phi=half-period/2
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('mmesh',  help='Path to mmesh.nc or mmesh_error.nc')
parser.add_argument('--vessel', default=None,
                    help='Vessel Kisslinger file path (or name like "extended")')
parser.add_argument('--json', default=None, metavar='FILE',
                    help='Simsopt JSON to overlay LCFS contour')
parser.add_argument('--outdir', default=None,
                    help='Output directory for PNGs (default: same dir as mmesh)')
args = parser.parse_args()

MMESH_PATH = os.path.abspath(args.mmesh)
if not os.path.exists(MMESH_PATH):
    print(f'ERROR: {MMESH_PATH} not found')
    sys.exit(1)

OUTDIR = args.outdir or os.path.dirname(MMESH_PATH)
os.makedirs(OUTDIR, exist_ok=True)

# ── load mmesh ────────────────────────────────────────────────────────────────
from flare.mmesh.unstructured import Mmesh

print(f'Loading mmesh: {os.path.basename(MMESH_PATH)} ...')
mmesh   = Mmesh.loadnc(MMESH_PATH)
phi_arr = mmesh.phi          # toroidal angles [deg], length = nphi
nphi    = mmesh.nphi
print(f'  nphi={nphi}, phi range: [{phi_arr[0]:.1f}, {phi_arr[-1]:.1f}] deg')

# ── optional: vessel cross-section ───────────────────────────────────────────
vessel = None
VESSEL_UNITS = 'cm'
if args.vessel:
    from moose.geometry.surfaces.torosurf import Torosurf
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    REPO_ROOT  = os.path.dirname(os.path.dirname(SCRIPT_DIR))
    DATA_DIR   = os.path.join(os.path.dirname(REPO_ROOT), 'data')
    vpath = args.vessel
    if not os.path.exists(vpath):
        vpath = os.path.join(DATA_DIR, 'boundries', f'{args.vessel}_vessel.kisslinger')
    if os.path.exists(vpath):
        vessel = Torosurf.loadtxt(vpath, units=VESSEL_UNITS)
        print(f'  Vessel: {os.path.basename(vpath)}')
    else:
        print(f'  WARNING: vessel file not found: {vpath}')

# ── optional: LCFS from simsopt JSON ─────────────────────────────────────────
gamma = None
phis_deg = None
nfp = None
if args.json:
    from simsopt._core import load as simsopt_load
    from simsopt.geo import SurfaceXYZTensorFourier
    print(f'  Loading LCFS from {os.path.basename(args.json)} ...')
    data    = simsopt_load(args.json)
    bs_surf = data[0][0] if isinstance(data[0], (list, tuple)) else data[0]
    surf    = bs_surf.surface
    nfp     = surf.nfp
    surf_hi = SurfaceXYZTensorFourier(
        mpol=surf.mpol, ntor=surf.ntor, nfp=surf.nfp, stellsym=surf.stellsym,
        quadpoints_phi=np.linspace(0, 1, 128, endpoint=False),
        quadpoints_theta=np.linspace(0, 1, 256, endpoint=False))
    surf_hi.x = surf.x.copy()
    gamma    = surf_hi.gamma()
    phis_deg = np.linspace(0, 360, 128, endpoint=False)
    half_period = 180.0 / nfp
else:
    half_period = phi_arr[-1]   # use mmesh range as proxy

# ── helpers ───────────────────────────────────────────────────────────────────
def _add_vessel(ax, phi_d):
    if vessel is None:
        return
    try:
        vslice = vessel.rzslice(phi_d % half_period, units='m')
        R_v, Z_v = vslice.nodes[:, 0], vslice.nodes[:, 1]
        ax.fill(R_v, Z_v, color='lightgrey', alpha=0.3)
        ax.plot(np.append(R_v, R_v[0]), np.append(Z_v, Z_v[0]),
                'k-', lw=1.2, label='Vessel')
    except Exception:
        pass

def _add_lcfs(ax, phi_d):
    if gamma is None:
        return
    idx = int(np.argmin(np.abs(phis_deg - phi_d % half_period)))
    g   = gamma[idx]
    R_l = np.sqrt(g[:, 0]**2 + g[:, 1]**2)
    Z_l = g[:, 2]
    ax.plot(np.append(R_l, R_l[0]), np.append(Z_l, Z_l[0]),
            'r-', lw=1.2, label='LCFS')

# ── figure 1: 4 cross-sections across half-period ────────────────────────────
n_show    = 4
iphi_list = np.linspace(0, nphi - 1, n_show, dtype=int)

fig, axes = plt.subplots(1, n_show, figsize=(5 * n_show, 6))
fig.suptitle(f'Magnetic mesh — {os.path.basename(MMESH_PATH)}', fontsize=11)

for ax, iphi in zip(axes, iphi_list):
    phi_d = float(phi_arr[iphi])
    _add_vessel(ax, phi_d)
    _add_lcfs(ax, phi_d)

    rzmesh = mmesh.rzmesh(iphi, 0)
    rzmesh.view(ax=ax, color='cornflowerblue', linewidth=0.4, label='Flux tubes')

    ax.set_xlabel('R [m]');  ax.set_ylabel('Z [m]')
    ax.set_title(f'φ = {phi_d:.1f}°')
    ax.set_aspect('equal', adjustable='box')
    if ax is axes[0]:
        ax.legend(fontsize=7, loc='upper right')

plt.tight_layout()
out1 = os.path.join(OUTDIR, 'mmesh_overview.png')
plt.savefig(out1, dpi=150, bbox_inches='tight')
plt.close()
print(f'Saved: {out1}')

# ── figure 2: zoomed detail at phi=0 and mid-half-period ─────────────────────
mid_iphi  = nphi // 2
phi_pairs = [(0, 'phi=0°'), (mid_iphi, f'phi={phi_arr[mid_iphi]:.1f}°')]

fig, axes = plt.subplots(1, 2, figsize=(13, 6))
fig.suptitle(f'Mesh detail — {os.path.basename(MMESH_PATH)}', fontsize=10)

for ax, (iphi, label) in zip(axes, phi_pairs):
    phi_d  = float(phi_arr[iphi])
    _add_vessel(ax, phi_d)
    _add_lcfs(ax, phi_d)

    nodes  = mmesh.rzmesh(iphi, 0).nodes
    ax.scatter(nodes[:, 0], nodes[:, 1], s=1, color='steelblue',
               alpha=0.4, label='Mesh nodes')

    ax.set_xlabel('R [m]');  ax.set_ylabel('Z [m]')
    ax.set_title(label)
    ax.set_aspect('equal', adjustable='box')
    ax.legend(fontsize=7, loc='upper right')

plt.tight_layout()
out2 = os.path.join(OUTDIR, 'mmesh_detail.png')
plt.savefig(out2, dpi=150, bbox_inches='tight')
plt.close()
print(f'Saved: {out2}')

print('Done.')
