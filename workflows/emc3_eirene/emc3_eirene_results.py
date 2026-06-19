#!/usr/bin/env python3
"""
Post-process an EMC3-EIRENE run using the eelab Python toolkit.

Reads converged output from a completed run directory and generates:
  results_Te.pdf     — 3×3 R-Z cross-sections of electron temperature [eV]
  results_ni.pdf     — 3×3 R-Z cross-sections of plasma density [m⁻³]
  results_radial.pdf — radial profiles at the base-plane phi (n, Te, M vs surface index)

The run directory must have been produced by setup.py (geometry/ + sim/ layout) and the
emc3_eirene run must have completed (run_dir/EMC3_OUTPUT/DENSITY must exist).

Usage
-----
  python workflows/emc3_eirene/emc3_eirene_results.py \
      --run-dir runs/emc3_eirene/orginal_designA_scaled_extended \
      [--json  /path/to/design.json] \
      [--vessel /path/to/vessel.kisslinger]
"""

import argparse
import glob
import os
import sys

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# ── repo root on path ─────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.dirname(os.path.dirname(SCRIPT_DIR))
for p in [REPO_ROOT, os.path.join(REPO_ROOT, 'src'), os.path.join(REPO_ROOT, 'ext')]:
    if p not in sys.path:
        sys.path.insert(0, p)

# ── argument parsing ──────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--run-dir', required=True, metavar='DIR', dest='run_dir',
                    help='EMC3-EIRENE run directory (from setup.py)')
parser.add_argument('--json', default=None, metavar='FILE',
                    help='simsopt JSON for opt-surface overlay (optional)')
parser.add_argument('--vessel', default=None, metavar='FILE',
                    help='vessel Kisslinger file for overlay (optional)')
args = parser.parse_args()

RUN_DIR = os.path.abspath(args.run_dir)
if not os.path.isdir(RUN_DIR):
    print(f'ERROR: run directory not found: {RUN_DIR}', file=sys.stderr)
    sys.exit(1)

# ── check output exists ───────────────────────────────────────────────────────
emc3_out = os.path.join(RUN_DIR, 'EMC3_OUTPUT')
if not os.path.isdir(emc3_out):
    # also check inside sim/ (run may not have created the run-root symlink yet)
    emc3_out_sim = os.path.join(RUN_DIR, 'sim', 'EMC3_OUTPUT')
    if os.path.isdir(emc3_out_sim):
        emc3_out = emc3_out_sim
        print(f'Note: using sim/EMC3_OUTPUT (run-root symlink not yet present)')
    else:
        print(f'ERROR: EMC3_OUTPUT not found in {RUN_DIR} or {RUN_DIR}/sim/\n'
              f'Submit the run first: bash workflows/emc3_eirene/sbatch/run_emc3_eirene.sh '
              f'--run-dir {RUN_DIR}', file=sys.stderr)
        sys.exit(1)

density_file = os.path.join(emc3_out, 'DENSITY')
if not os.path.isfile(density_file):
    print(f'ERROR: DENSITY not found in {emc3_out} — run has not completed.',
          file=sys.stderr)
    sys.exit(1)

print(f'Loading EMC3-EIRENE results from: {RUN_DIR}')

# ── load eelab Simulation ─────────────────────────────────────────────────────
try:
    from eelab import Simulation
except ImportError:
    print('ERROR: eelab not found. Activate emsimflare environment first.', file=sys.stderr)
    sys.exit(1)

sim = Simulation(RUN_DIR)
print(f'  Available quantities: {list(sim.keys())}')

# ── helpers ───────────────────────────────────────────────────────────────────

def _load_quantity(sim, key, fallback_keys=()):
    """Try loading key from sim; return (data, key_used) or (None, None)."""
    for k in (key,) + tuple(fallback_keys):
        try:
            d = sim[k]
            return d, k
        except (KeyError, Exception):
            pass
    return None, None


def _load_vessel_contour(run_dir, vessel_arg):
    """Return (R_m, Z_m) of vessel at phi=0, or (None, None)."""
    paths = []
    if vessel_arg:
        paths.append(vessel_arg)
    for pat in ['vessel_from_json.kisslinger', '*.kisslinger']:
        paths += glob.glob(os.path.join(run_dir, pat))
    for p in paths:
        if os.path.isfile(p):
            try:
                from preprocessing.kisslinger import load_kisslinger
                v = load_kisslinger(p, units='cm')
                pts = v.rzslice(0.0, units='m').nodes if hasattr(v, 'rzslice') else None
                if pts is not None:
                    R = np.append(pts[:, 0], pts[0, 0])
                    Z = np.append(pts[:, 1], pts[0, 1])
                    return R, Z
            except Exception:
                pass
    return None, None


def _load_opt_surface(json_arg, run_dir, phi_deg):
    """Return (R_m, Z_m) of opt. surface at phi_deg, or (None, None)."""
    json_path = json_arg
    if not json_path:
        matches = glob.glob(os.path.join(run_dir, '*.json'))
        json_path = matches[0] if matches else None
    if not json_path or not os.path.isfile(json_path):
        return None, None
    try:
        from simsopt._core import load as simsopt_load
        from preprocessing.flare_model import lcfs_rz_closed
        data = simsopt_load(json_path)
        bs_surf = data[0][0] if isinstance(data[0], (list, tuple)) else data[0]
        R, Z = lcfs_rz_closed(bs_surf.surface, float(phi_deg))
        return np.append(R, R[0]), np.append(Z, Z[0])
    except Exception:
        return None, None


def _phi_angles(sim, n=9):
    """Return n evenly-spaced toroidal angles spanning the simulation domain."""
    try:
        geo = sim.geometry
        phi_all = np.array([geo.phi(k) for k in range(geo.ntor)])
    except Exception:
        phi_all = np.linspace(0.0, 90.0, 37)
    idx = np.round(np.linspace(0, len(phi_all) - 1, n)).astype(int)
    return phi_all[idx]


def _make_3x3_pdf(quantity, quantity_label, units_label, phi_angles,
                  R_vessel, Z_vessel, phi_surf_cache, out_path, cmap='inferno'):
    """Plot 3×3 R-Z cross-sections of quantity at phi_angles."""
    fig, axes = plt.subplots(3, 3, figsize=(13, 11), constrained_layout=True)
    fig.suptitle(f'{quantity_label}  [{units_label}]   —   '
                 f'{os.path.basename(out_path.rsplit(os.sep, 2)[-2])}', fontsize=10)

    # first pass: collect slices + auto-scale
    vmin = vmax = None
    slices = []
    for phi in phi_angles:
        try:
            sl = quantity.rzslice(float(phi))
            slices.append((phi, sl))
            finite = np.array(sl.values)[np.isfinite(sl.values)]
            if finite.size:
                lo, hi = np.nanpercentile(finite, [2, 98])
                vmin = lo if vmin is None else min(vmin, lo)
                vmax = hi if vmax is None else max(vmax, hi)
        except Exception as e:
            slices.append((phi, None))
            print(f'  Warning: rzslice at phi={phi:.1f}° failed: {e}')

    if vmin is None or vmin == vmax:
        vmin, vmax = 0, 1

    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
    sm   = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)

    legend_done = False
    for ax, (phi, sl) in zip(axes.flat, slices):
        ax.set_aspect('equal')
        ax.set_xlabel('R [m]', fontsize=7)
        ax.set_ylabel('Z [m]', fontsize=7)
        ax.tick_params(labelsize=6)
        ax.set_title(f'φ = {phi:.1f}°', fontsize=8)

        if sl is not None:
            # grid.u, grid.v are in cm → convert to m
            R_cm = np.array(sl.grid.u)
            Z_cm = np.array(sl.grid.v)
            vals = np.array(sl.values)
            ax.pcolormesh(R_cm / 100., Z_cm / 100., vals,
                          cmap=cmap, norm=norm, shading='auto')

        if R_vessel is not None:
            ax.plot(R_vessel, Z_vessel, color='white', lw=0.8, alpha=0.7, zorder=5)

        R_s, Z_s = phi_surf_cache.get(round(float(phi), 1), (None, None))
        if R_s is not None:
            lbl = 'Opt. surface' if not legend_done else ''
            ax.plot(R_s, Z_s, color='cyan', lw=0.9, ls='--', alpha=0.85, zorder=6, label=lbl)
            legend_done = True

    if legend_done:
        axes[0, 0].legend(fontsize=6, loc='upper right')

    fig.colorbar(sm, ax=axes, shrink=0.6, pad=0.02,
                 label=f'{quantity_label} [{units_label}]')
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f'  Saved: {out_path}')


# ── pre-load opt surface for each phi angle ───────────────────────────────────
phi_angles = _phi_angles(sim)
print(f'  Phi angles: {[f"{p:.1f}°" for p in phi_angles]}')

_phi_surf_cache = {}
for phi in phi_angles:
    R_s, Z_s = _load_opt_surface(args.json, RUN_DIR, phi)
    if R_s is not None:
        _phi_surf_cache[round(phi, 1)] = (R_s, Z_s)

R_vessel, Z_vessel = _load_vessel_contour(RUN_DIR, args.vessel)

# ── Output 1: electron temperature R-Z slices ────────────────────────────────
Te, Te_key = _load_quantity(sim, 'Te')
if Te is not None:
    print(f'\nPlotting electron temperature ({Te_key}) ...')
    out_Te = os.path.join(RUN_DIR, 'results_Te.pdf')
    _make_3x3_pdf(Te, 'Electron temperature', 'eV', phi_angles,
                  R_vessel, Z_vessel, _phi_surf_cache, out_Te, cmap='inferno')
else:
    print('Warning: Te not available in output — skipping results_Te.pdf')

# ── Output 2: plasma density R-Z slices ──────────────────────────────────────
ni, ni_key = _load_quantity(sim, 'ni', fallback_keys=('ne',))
if ni is not None:
    print(f'\nPlotting plasma density ({ni_key}) ...')
    out_ni = os.path.join(RUN_DIR, 'results_ni.pdf')
    _make_3x3_pdf(ni, 'Plasma density', 'cm⁻³', phi_angles,
                  R_vessel, Z_vessel, _phi_surf_cache, out_ni, cmap='viridis')
else:
    print('Warning: ni not available — skipping results_ni.pdf')

# ── Output 3: radial profiles at base-plane phi ───────────────────────────────
# Use the middle phi angle as the base plane
phi_base = float(phi_angles[len(phi_angles) // 2])
print(f'\nPlotting radial profiles at phi={phi_base:.1f}° ...')

fig_r, axes_r = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
fig_r.suptitle(f'Radial profiles at φ={phi_base:.1f}°  —  '
               f'{os.path.basename(RUN_DIR)}', fontsize=10)

for ax, (key, fallbacks, label, units, cval) in zip(axes_r, [
        ('Te', ('Te',),  'Electron temperature', 'eV',      'tab:red'),
        ('ni', ('ne',),  'Plasma density',       'cm⁻³',    'tab:blue'),
        ('M',  (),       'Mach number',           '',         'tab:green'),
]):
    data, used_key = _load_quantity(sim, key, fallbacks)
    ax.set_xlabel('Radial surface index', fontsize=8)
    ax.set_ylabel(f'{label}  [{units}]' if units else label, fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title(label, fontsize=9)
    if data is None:
        ax.text(0.5, 0.5, f'{key} not available', ha='center', va='center',
                transform=ax.transAxes, fontsize=9, color='grey')
        continue
    try:
        sl = data.rzslice(phi_base)
        # average over poloidal direction to get a radial profile
        vals_2d = np.array(sl.values)     # shape depends on eelab version
        radial_mean = np.nanmean(vals_2d, axis=0) if vals_2d.ndim == 2 else np.nanmean(vals_2d, axis=1)
        ax.plot(radial_mean, color=cval, lw=1.5)
        ax.axhline(0, color='k', lw=0.5, ls='--')
    except Exception as e:
        ax.text(0.5, 0.5, f'Error: {e}', ha='center', va='center',
                transform=ax.transAxes, fontsize=7, color='red', wrap=True)

out_rad = os.path.join(RUN_DIR, 'results_radial.pdf')
fig_r.savefig(out_rad, dpi=150)
plt.close(fig_r)
print(f'  Saved: {out_rad}')

# ── Output 4: summary text ────────────────────────────────────────────────────
summary_path = os.path.join(RUN_DIR, 'results_summary.txt')
with open(summary_path, 'w') as f:
    f.write(f'EMC3-EIRENE results summary\n')
    f.write(f'Run directory: {RUN_DIR}\n\n')
    for key, fallbacks in [('Te', ()), ('Ti', ()), ('ni', ('ne',)), ('M', ())]:
        data, used = _load_quantity(sim, key, fallbacks)
        if data is not None:
            try:
                sl = data.rzslice(phi_base)
                vals = np.array(sl.values)
                finite = vals[np.isfinite(vals)]
                f.write(f'{used:6s}: min={finite.min():.3g}  '
                        f'max={finite.max():.3g}  '
                        f'mean={finite.mean():.3g}\n')
            except Exception as e:
                f.write(f'{key:6s}: (error: {e})\n')
        else:
            f.write(f'{key:6s}: not available\n')
print(f'  Saved: {summary_path}')

print(f'\nDone. Output files written to {RUN_DIR}/')
