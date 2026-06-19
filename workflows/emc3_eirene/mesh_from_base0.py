"""Plot the FLARE 2D base mesh from geometry/base0.dat, with optional Poincaré overlays.

Poincaré sources (auto-detected from run_dir, warned if absent):
  - FLARE:    <runs_root>/flare_analysis/<config>/poincare/poincare_maps_<phi_idx>.dat
                cols: R  Z  ...  (space-separated, comment lines skipped)
  - pyoculus: <runs_root>/manifolds/<config>/
                poincare_interior_<phi_idx>.txt  — cols: seed_id x y z (CSV)
                flux_punctures/flux_punctures_<phi_idx>.txt  — R Z (header line)
                poincare_bot_<phi_idx>_*.txt / poincare_top_<phi_idx>_*.txt
                    — cols: seed_id s x y z (CSV)

R,Z from Cartesian: R = sqrt(x²+y²), Z = z

Usage:
    python workflows/emc3_eirene/mesh_from_base0.py <run_dir> [--phi-idx N]

    <run_dir>   path to the EMC3-EIRENE run directory (e.g. runs/emc3_eirene/jellyfish)
                defaults to runs/emc3_eirene/jellyfish
    --phi-idx   phi-plane index for Poincaré overlays (default: 0 = phi=0°)

Output: <run_dir>/geometry/base_mesh.png
"""

import argparse
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('run_dir', nargs='?',
                    default='runs/emc3_eirene/jellyfish',
                    help='EMC3-EIRENE run directory (default: runs/emc3_eirene/jellyfish)')
parser.add_argument('--phi-idx', type=int, default=0, metavar='N',
                    help='Phi-plane index for Poincaré overlays (default: 0)')
args = parser.parse_args()

run_dir  = Path(args.run_dir)
geom_dir = run_dir / 'geometry'
base0    = geom_dir / 'base0.dat'
phi_idx  = args.phi_idx

if not base0.exists():
    sys.exit(f'base0.dat not found at {base0}')

# config name and runs root (e.g. "jellyfish" from "runs/emc3_eirene/jellyfish")
config     = run_dir.name
runs_root  = run_dir.parent.parent

# ---------------------------------------------------------------------------
# Load base mesh
# Data layout: poloidal-outer, radial-inner
#   header: "# NODES  n_rad  n_pol"
#   then n_rad*n_pol rows of (R, Z)
# ---------------------------------------------------------------------------
with open(base0) as fh:
    fh.readline()                   # '# TYPE qmesh'
    _, _, n_rad, n_pol = fh.readline().split()
n_rad, n_pol = int(n_rad), int(n_pol)

raw = np.loadtxt(base0, skiprows=2)   # shape (n_rad*n_pol, 2)
# reshape: (n_pol, n_rad) so axis-0 walks the poloidal loop
R_mesh = raw[:, 0].reshape(n_pol, n_rad)
Z_mesh = raw[:, 1].reshape(n_pol, n_rad)

# ---------------------------------------------------------------------------
# Load optional overlays: guiding contours + inner boundaries
# Each file is a plain (n_pol, 2) R/Z array (no header)
# ---------------------------------------------------------------------------
def _load_contour(path):
    if path.exists():
        d = np.loadtxt(path)
        return d[:, 0], d[:, 1]
    return None, None

overlays = {}
for name in ('gc1', 'gc2', 'gc3', 'gc4'):
    R, Z = _load_contour(geom_dir / f'{name}.dat')
    if R is not None:
        overlays[name] = (R, Z)
for name in ('1st_inner_boundary0', '2nd_inner_boundary0'):
    R, Z = _load_contour(geom_dir / f'{name}.dat')
    if R is not None:
        overlays[name] = (R, Z)

# ---------------------------------------------------------------------------
# Poincaré helpers
# ---------------------------------------------------------------------------
def _xyz_to_RZ(xyz):
    """Convert Cartesian (x,y,z) columns to (R,Z)."""
    R = np.sqrt(xyz[:, 0]**2 + xyz[:, 1]**2)
    Z = xyz[:, 2]
    return R, Z


def _poincare_subdir(pyoculus_dir, phi_idx):
    """Return the directory that contains poincare_interior_{phi_idx}.txt.

    New layout: <pyoculus_dir>/poincare/poincare_interior_*.txt
    Old layout: <pyoculus_dir>/poincare_interior_*.txt  (flat)
    """
    new = pyoculus_dir / 'poincare'
    if (new / f'poincare_interior_{phi_idx}.txt').exists():
        return new
    return pyoculus_dir


def _load_flare_poincare(runs_root, config, phi_idx):
    """Load FLARE poincare_maps_{phi_idx}.dat → (R, Z) or (None, None)."""
    p = runs_root / 'flare_analysis' / config / 'poincare' / f'poincare_maps_{phi_idx}.dat'
    if not p.exists():
        return None, None
    try:
        data = np.loadtxt(p, comments='#')
        if data.ndim == 1:
            data = data[None, :]
        return data[:, 0], data[:, 1]
    except Exception as exc:
        warnings.warn(f'Could not load FLARE Poincaré {p}: {exc}')
        return None, None


def _load_pyoculus_interior(pyoculus_dir, phi_idx):
    """poincare_interior_{phi_idx}.txt — CSV: seed_id x y z → (R, Z) or (None, None)."""
    d = _poincare_subdir(pyoculus_dir, phi_idx)
    p = d / f'poincare_interior_{phi_idx}.txt'
    if not p.exists():
        return None, None
    try:
        data = np.loadtxt(p, delimiter=',')
        if data.ndim == 1:
            data = data[None, :]
        return _xyz_to_RZ(data[:, 1:4])
    except Exception as exc:
        warnings.warn(f'Could not load pyoculus interior {p}: {exc}')
        return None, None


def _load_pyoculus_flux_punctures(pyoculus_dir, phi_idx):
    """flux_punctures/flux_punctures_{phi_idx}.txt — 'R[m] Z[m]' header then R Z."""
    p = pyoculus_dir / 'flux_punctures' / f'flux_punctures_{phi_idx}.txt'
    if not p.exists():
        return None, None
    try:
        data = np.loadtxt(p, comments='#', skiprows=1)
        if data.ndim == 1:
            data = data[None, :]
        return data[:, 0], data[:, 1]
    except Exception as exc:
        warnings.warn(f'Could not load pyoculus flux_punctures {p}: {exc}')
        return None, None


def _load_pyoculus_manifold_legs(pyoculus_dir, phi_idx):
    """poincare_{bot,top}_{phi_idx}_*.txt — CSV: seed_id s x y z → (R, Z) or (None, None)."""
    d = _poincare_subdir(pyoculus_dir, phi_idx)
    all_R, all_Z = [], []
    for kind in ('bot', 'top'):
        for p in sorted(d.glob(f'poincare_{kind}_{phi_idx}_*.txt')):
            try:
                data = np.loadtxt(p, delimiter=',')
                if data.ndim == 1:
                    data = data[None, :]
                R, Z = _xyz_to_RZ(data[:, 2:5])
                all_R.append(R)
                all_Z.append(Z)
            except Exception as exc:
                warnings.warn(f'Could not load manifold leg {p}: {exc}')
    if not all_R:
        return None, None
    return np.concatenate(all_R), np.concatenate(all_Z)


# ---------------------------------------------------------------------------
# Load Poincaré data
# ---------------------------------------------------------------------------
poincare_pts = {}   # name → (R, Z) for scatter

flare_dir = runs_root / 'flare_analysis' / config / 'poincare'
if not flare_dir.exists():
    print(f'Warning: FLARE Poincaré directory not found: {flare_dir}')
else:
    R, Z = _load_flare_poincare(runs_root, config, phi_idx)
    if R is None:
        print(f'Warning: FLARE poincare_maps_{phi_idx}.dat not found in {flare_dir}')
    else:
        poincare_pts['FLARE Poincaré'] = (R, Z)

pyoculus_dir = runs_root / 'manifolds' / config
if not pyoculus_dir.exists():
    print(f'Warning: pyoculus directory not found: {pyoculus_dir}')
else:
    R, Z = _load_pyoculus_interior(pyoculus_dir, phi_idx)
    if R is None:
        d = _poincare_subdir(pyoculus_dir, phi_idx)
        print(f'Warning: pyoculus poincare_interior_{phi_idx}.txt not found in {d}')
    else:
        poincare_pts['pyoculus interior'] = (R, Z)

    R, Z = _load_pyoculus_flux_punctures(pyoculus_dir, phi_idx)
    if R is None:
        print(f'Warning: pyoculus flux_punctures_{phi_idx}.txt not found')
    else:
        poincare_pts['pyoculus flux surfs'] = (R, Z)

    R, Z = _load_pyoculus_manifold_legs(pyoculus_dir, phi_idx)
    if R is None:
        d = _poincare_subdir(pyoculus_dir, phi_idx)
        print(f'Warning: pyoculus manifold leg files (poincare_{{bot,top}}_{phi_idx}_*.txt) not found in {d}')
    else:
        poincare_pts['manifold legs'] = (R, Z)

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 8))

# Poincaré scatter (behind mesh lines)
poincare_styles = {
    'FLARE Poincaré':     dict(color='lightgrey', s=1.5, alpha=0.3, zorder=1),
    'pyoculus interior':  dict(color='#f4a0a0',   s=2.0, alpha=0.4, zorder=1),
    'pyoculus flux surfs':dict(color='#c0392b',   s=2.5, alpha=0.4, zorder=1),
    'manifold legs':      dict(color='black',     s=2.0, alpha=0.7, zorder=1),
}
for label, (R, Z) in poincare_pts.items():
    kw = poincare_styles.get(label, dict(s=2, alpha=0.5, zorder=1))
    ax.scatter(R, Z, label=label, **kw)

# Radial lines (constant poloidal index j) — every 10th to avoid clutter
for j in range(0, n_pol, 10):
    ax.plot(R_mesh[j, :], Z_mesh[j, :], color='tomato', lw=0.4, zorder=2)

# Poloidal lines (constant radial index i)
for i in range(n_rad):
    ax.plot(R_mesh[:, i], Z_mesh[:, i], color='steelblue', lw=0.4, zorder=2)

# Guiding contours
gc_colors  = {'gc1': 'green',  'gc2': 'limegreen', 'gc3': 'orange', 'gc4': 'darkorange'}
ib_colors  = {'1st_inner_boundary0': 'purple', '2nd_inner_boundary0': 'violet'}
for name, (R, Z) in overlays.items():
    color = gc_colors.get(name) or ib_colors.get(name, 'gray')
    label = name.replace('_boundary0', ' boundary').replace('st_', 'st ').replace('nd_', 'nd ')
    ax.plot(np.append(R, R[0]), np.append(Z, Z[0]),
            color=color, lw=1.2, zorder=3, label=label)

config_tag = run_dir.name
ax.set_aspect('equal')
ax.set_xlabel('R (m)')
ax.set_ylabel('Z (m)')

# phi label from pyoculus phis.txt if available
phi_deg_label = f'phi_idx={phi_idx}'
phis_file = pyoculus_dir / 'phis.txt' if pyoculus_dir.exists() else None
if phis_file and phis_file.exists():
    try:
        phis = np.loadtxt(phis_file)
        if phi_idx < len(phis):
            phi_deg_label = f'φ={phis[phi_idx]*360:.2f}°'
    except Exception:
        pass

ax.set_title(f'FLARE base mesh — {config_tag} {phi_deg_label}  ({n_rad}×{n_pol} nodes)')
handles, labels = ax.get_legend_handles_labels()
if handles:
    ax.legend(loc='upper right', fontsize=7, markerscale=3)

out = geom_dir / 'base_mesh.png'
fig.savefig(out, dpi=150, bbox_inches='tight')
print(f'Saved: {out}')
