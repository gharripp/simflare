#!/usr/bin/env python3
"""
Quick test of the Firefly pipeline from mmesh onwards.

Loads an existing mmesh.nc + pfc.nc and runs:
  1. mmesh visualization — 3×3 cross-sections at 9 phi angles (nodes scatter)
  2. firefly_geometry.init_workspace
  3. firefly_geometry.set_pfc
  4. firefly_tasks.heat_load_proxy (small N for speed)
  5. heat flux 3×3 — vessel coloured by heat flux at 9 toroidal angles

Usage (from repo root):
    python workflows/heat_flux/test_firefly.py \\
        --mmesh  runs/heat_flux/orginal_designs/mmesh.nc \\
        --pfc    runs/heat_flux/orginal_designs/pfc.nc \\
        --json   /data/common/raffael.wendlinger/data/orginal_designs/designA_after_scaled.json \\
        [--vessel extended] [--nparticles 1000] [--outdir runs/heat_flux/orginal_designs]
"""

import argparse, os, sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

# ── args ───────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--mmesh',      required=True,  help='Path to mmesh.nc')
parser.add_argument('--pfc',        required=True,  help='Path to pfc.nc')
parser.add_argument('--json',       required=True,  help='Simsopt design JSON for LCFS overlay')
parser.add_argument('--vessel',     default='extended', help='Vessel name or kisslinger path')
parser.add_argument('--nparticles', type=int, default=1000, help='Particles for heat_load_proxy test')
parser.add_argument('--outdir',     default=None,   help='Output directory for PNGs (default: mmesh dir)')
args = parser.parse_args()

MMESH_PATH = os.path.abspath(args.mmesh)
PFC_PATH   = os.path.abspath(args.pfc)
OUTDIR     = os.path.abspath(args.outdir) if args.outdir else os.path.dirname(MMESH_PATH)
os.makedirs(OUTDIR, exist_ok=True)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.dirname(os.path.dirname(SCRIPT_DIR))
DATA_DIR   = os.path.join(os.path.dirname(REPO_ROOT), 'data')

for p, label in [(MMESH_PATH, 'mmesh'), (PFC_PATH, 'pfc')]:
    if not os.path.exists(p):
        print(f'ERROR: {label} file not found: {p}')
        sys.exit(1)

print(f'mmesh : {MMESH_PATH}')
print(f'pfc   : {PFC_PATH}')
print(f'outdir: {OUTDIR}')

# ── imports ────────────────────────────────────────────────────────────────────
from flare.mmesh.unstructured import Mmesh
from firefly import geometry as firefly_geometry
from firefly import tasks    as firefly_tasks

# ── optional: LCFS from simsopt JSON ──────────────────────────────────────────
gamma    = None
phis_deg = None
# field_period = 360/nfp (e.g. 180° for nfp=2).  The mmesh covers [0°, field_period/2].
# We do NOT apply a modulo to phi_d — mmesh phi values are already within that range.
field_period = 180.0   # updated below from JSON
if args.json and os.path.exists(args.json):
    try:
        from simsopt._core import load as simsopt_load
        from simsopt.geo import SurfaceXYZTensorFourier
        data    = simsopt_load(args.json)
        bs_surf = data[0][0] if isinstance(data[0], (list, tuple)) else data[0]
        surf    = bs_surf.surface
        field_period = 360.0 / surf.nfp
        surf_hi = SurfaceXYZTensorFourier(
            mpol=surf.mpol, ntor=surf.ntor, nfp=surf.nfp, stellsym=surf.stellsym,
            quadpoints_phi=np.linspace(0, 1, 128, endpoint=False),
            quadpoints_theta=np.linspace(0, 1, 256, endpoint=False))
        surf_hi.x = surf.x.copy()
        gamma    = surf_hi.gamma()
        phis_deg = np.linspace(0, 360, 128, endpoint=False)
        print(f'LCFS loaded from {os.path.basename(args.json)}  '
              f'(nfp={surf.nfp}  field_period={field_period:.0f}°)')
    except Exception as e:
        print(f'WARNING: could not load LCFS: {e}')

# ── optional: vessel ───────────────────────────────────────────────────────────
vessel = None
VESSEL_UNITS = 'cm'
if args.vessel:
    try:
        from moose.geometry.surfaces.torosurf import Torosurf
        vpath = args.vessel
        if not os.path.exists(vpath):
            vpath = os.path.join(DATA_DIR, 'boundries', f'{args.vessel}_vessel.kisslinger')
        if os.path.exists(vpath):
            vessel = Torosurf.loadtxt(vpath, units=VESSEL_UNITS)
            print(f'Vessel loaded: {os.path.basename(vpath)}')
        else:
            print(f'WARNING: vessel file not found: {vpath}')
    except Exception as e:
        print(f'WARNING: could not load vessel: {e}')


# ── overlay helpers ────────────────────────────────────────────────────────────
def _vessel_nodes(phi_d):
    if vessel is None:
        return None
    try:
        # phi_d is already in [0°, field_period/2]; no modulo needed
        return vessel.rzslice(phi_d, units='m').nodes
    except Exception:
        return None

def _lcfs_coords(phi_d):
    if gamma is None:
        return None, None
    try:
        idx = int(np.argmin(np.abs(phis_deg - phi_d)))
        g   = gamma[idx]
        R_l = np.sqrt(g[:, 0]**2 + g[:, 1]**2)
        Z_l = g[:, 2]
        return np.append(R_l, R_l[0]), np.append(Z_l, Z_l[0])
    except Exception:
        return None, None


# ── shared 3×3 figure geometry (same as connection_length_grid_plot.py) ────────
N_SHOW = 9
NCOLS  = 3
NROWS  = 3

def _fig_dims(xlim_g, ylim_g):
    data_r = (xlim_g[1] - xlim_g[0]) if xlim_g else 1.0
    data_z = (ylim_g[1] - ylim_g[0]) if ylim_g else 1.0
    cell_w = 2.79
    cell_h = cell_w * data_z / data_r * 0.80
    left_m, right_m, top_m, bot_m = 0.55, 0.55, 0.75, 0.38
    figw = NCOLS * cell_w + left_m + right_m
    figh = NROWS * cell_h + top_m  + bot_m
    l = left_m / figw;  r = 1.0 - right_m / figw
    t = 1.0 - top_m / figh;  b = bot_m / figh
    return figw, figh, l, r, t, b


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — mmesh 3×3 cross-section visualization
# ══════════════════════════════════════════════════════════════════════════════
print('\n[Step 1] Loading mmesh ...')
mmesh = Mmesh.loadnc(MMESH_PATH)
phi_arr = mmesh.phi
nphi    = int(mmesh.nphi)
print(f'  Loaded: {nphi} phi planes, {mmesh.ntubes:,} tubes')

# Exclude iphi=nphi-1: the last phi plane always has 0 tubes (half-open interval convention)
iphi_list = [int(round(k)) for k in np.linspace(0, nphi - 2, N_SHOW)]

# global axis limits from vessel across ALL phi slices (not just phi=0)
xlim_g = ylim_g = None
_all_vR, _all_vZ = [], []
for _iphi in iphi_list:
    _vc = _vessel_nodes(float(phi_arr[_iphi]))
    if _vc is not None:
        _all_vR.append(_vc[:, 0]);  _all_vZ.append(_vc[:, 1])
if _all_vR:
    _vR = np.concatenate(_all_vR);  _vZ = np.concatenate(_all_vZ)
    _pad_r = 0.03 * (_vR.max() - _vR.min())
    _pad_z = 0.03 * (_vZ.max() - _vZ.min())
    xlim_g = (float(_vR.min()) - _pad_r, float(_vR.max()) + _pad_r)
    ylim_g = (float(_vZ.min()) - _pad_z, float(_vZ.max()) + _pad_z)

figw, figh, l, r, t, b = _fig_dims(xlim_g, ylim_g)

fig, axes = plt.subplots(NROWS, NCOLS, figsize=(figw, figh),
                         sharex=True, sharey=True,
                         gridspec_kw={'hspace': 0, 'wspace': 0},
                         squeeze=False)

print(f'[Step 1] Plotting 3×3 mmesh cross-sections ...')
for i, iphi in enumerate(iphi_list):
    ax    = axes[i // NCOLS][i % NCOLS]
    phi_d = float(phi_arr[iphi])

    vc = _vessel_nodes(phi_d)
    if vc is not None:
        ax.fill(vc[:, 0], vc[:, 1], color='lightgrey', alpha=0.25)
        ax.plot(np.append(vc[:, 0], vc[0, 0]),
                np.append(vc[:, 1], vc[0, 1]), 'k-', lw=0.8)

    R_l, Z_l = _lcfs_coords(phi_d)
    if R_l is not None:
        ax.fill(R_l, Z_l, color='white', zorder=2)
        ax.plot(R_l, Z_l, 'r-', lw=0.9, zorder=3)

    try:
        rz    = mmesh.rzmesh(iphi, 0)
        x, y  = rz.nodes[:, 0], rz.nodes[:, 1]
        quads = np.asarray(rz.quads, dtype=np.int32)
        i0, i1 = quads.ravel(), np.roll(quads, -1, 1).ravel()
        edge_idx = np.unique(
            np.column_stack([np.minimum(i0, i1), np.maximum(i0, i1)]), axis=0)
        lx = np.insert(x[edge_idx], 2, np.nan, axis=1)
        ly = np.insert(y[edge_idx], 2, np.nan, axis=1)
        ax.plot(lx.ravel(), ly.ravel(),
                color='cornflowerblue', lw=0.25, alpha=0.6, rasterized=True)
    except Exception as e:
        ax.text(0.5, 0.5, f'err:\n{e}', transform=ax.transAxes,
                fontsize=5, ha='center', va='center', color='red')

    ax.text(0.03, 0.97, f'φ = {phi_d:.1f}°',
            transform=ax.transAxes, fontsize=7, va='top', ha='left',
            bbox=dict(facecolor='white', alpha=0.65, edgecolor='none', pad=2))
    ax.set_xlabel('R [m]', fontsize=7)
    ax.set_ylabel('Z [m]', fontsize=7)
    ax.tick_params(labelsize=6)
    ax.label_outer()

if xlim_g is not None:
    axes[0, 0].set_xlim(xlim_g)
    axes[0, 0].set_ylim(ylim_g)

fig.subplots_adjust(left=l, right=r, top=t, bottom=b, hspace=0, wspace=0)
fig.legend(
    handles=[Line2D([0], [0], color='k',            lw=0.8, label='Vessel'),
             Line2D([0], [0], color='r',            lw=0.8, label='LCFS'),
             Line2D([0], [0], color='cornflowerblue', lw=0.8, label='Flux tubes')],
    fontsize=7, ncol=3,
    bbox_to_anchor=((l + r) / 2, b - 0.01), bbox_transform=fig.transFigure,
    loc='upper center', framealpha=0.8)
fig.suptitle(f'Magnetic mesh — {os.path.basename(MMESH_PATH)}',
             fontsize=10, x=(l + r) / 2, y=(t + 1.0) / 2)

out = os.path.join(OUTDIR, 'test_mmesh_3x3.png')
plt.savefig(out, dpi=150, bbox_inches='tight')
plt.close()
print(f'  Saved: {out}')


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Firefly init_workspace
# ══════════════════════════════════════════════════════════════════════════════
print(f'\n[Step 2] firefly_geometry.init_workspace({os.path.basename(MMESH_PATH)}) ...')
os.chdir(OUTDIR)   # FLARE writes files relative to cwd
firefly_geometry.init_workspace(os.path.basename(MMESH_PATH))
print('  OK — workspace initialised.')


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Firefly set_pfc
# ══════════════════════════════════════════════════════════════════════════════
print(f'\n[Step 3] firefly_geometry.set_pfc({os.path.basename(PFC_PATH)}) ...')
firefly_geometry.set_pfc(os.path.basename(PFC_PATH))
print('  OK — PFC loaded.')


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — heat_load_proxy
# ══════════════════════════════════════════════════════════════════════════════
print(f'\n[Step 4] firefly_tasks.heat_load_proxy (N={args.nparticles:,}) ...')
HLOAD_NC = 'test_hload.nc'
summary = firefly_tasks.heat_load_proxy(
    1e19, 10.0, 1.0, args.nparticles,
    dphi=0.5, dl=0.01,
    output=HLOAD_NC)
print('  OK — heat_load_proxy complete.')
if summary is not None:
    for key, res in zip(['wall'], summary):
        print(f'  "{key}": f_hload={res.get("f_hload", float("nan")):.2f}%  '
              f'q_peak={res.get("q_peak", float("nan")):.3e} m⁻²')


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 — heat flux 3×3
# ══════════════════════════════════════════════════════════════════════════════
print('\n[Step 5] Plotting heat flux 3×3 ...')
try:
    import matplotlib as mpl
    from matplotlib.collections import LineCollection
    from moose.data import Dataset

    hload = Dataset.loadnc(os.path.join(OUTDIR, HLOAD_NC))
    varnames = list(hload.keys())
    print(f'  Dataset variables: {varnames}')

    q_var = next((v for v in varnames
                  if v.lower() in ('q', 'q_hload', 'q_heat', 'heat_flux', 'hload')),
                 varnames[0] if varnames else None)
    if q_var is None:
        raise ValueError('Empty heat load Dataset')

    vals = np.asarray(hload[q_var].values)
    print(f'  "{q_var}"  shape={vals.shape}')

    if vals.ndim == 2:
        n_tor     = vals.shape[1]
        itor_list = [int(round(k)) for k in np.linspace(0, n_tor - 1, N_SHOW)]
        phi_step  = 360.0 / n_tor

        q_min = float(np.nanmin(vals[vals > 0])) if (vals > 0).any() else 0.0
        q_max = float(np.nanmax(vals))
        norm  = mpl.colors.Normalize(vmin=q_min, vmax=q_max)
        cmap  = mpl.colormaps['inferno']

        fig2, axes2 = plt.subplots(NROWS, NCOLS, figsize=(figw, figh),
                                   sharex=True, sharey=True,
                                   gridspec_kw={'hspace': 0, 'wspace': 0},
                                   squeeze=False)
        for i, itor in enumerate(itor_list):
            ax    = axes2[i // NCOLS][i % NCOLS]
            phi_d = itor * phi_step

            vc = _vessel_nodes(phi_d)
            if vc is not None:
                q_arc = vals[:, itor]
                ds  = np.sqrt(np.diff(vc[:, 0])**2 + np.diff(vc[:, 1])**2)
                s_v = np.concatenate([[0], np.cumsum(ds)])
                s_q = np.linspace(0, s_v[-1], len(q_arc))
                q_i = np.interp(s_v, s_q, q_arc)
                pts  = np.array([vc[:, 0], vc[:, 1]]).T.reshape(-1, 1, 2)
                segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
                lc_c = LineCollection(segs, cmap=cmap, norm=norm, linewidth=2.5)
                lc_c.set_array(q_i[:-1])
                ax.add_collection(lc_c)
                ax.plot(np.append(vc[:, 0], vc[0, 0]),
                        np.append(vc[:, 1], vc[0, 1]), 'k-', lw=0.3, alpha=0.4)

            R_l, Z_l = _lcfs_coords(phi_d)
            if R_l is not None:
                ax.fill(R_l, Z_l, color='white', zorder=2)
                ax.plot(R_l, Z_l, 'w-', lw=0.8, zorder=3)

            ax.text(0.03, 0.97, f'φ = {phi_d:.1f}°',
                    transform=ax.transAxes, fontsize=7, va='top', ha='left',
                    bbox=dict(facecolor='white', alpha=0.65, edgecolor='none', pad=2))
            ax.set_xlabel('R [m]', fontsize=7)
            ax.set_ylabel('Z [m]', fontsize=7)
            ax.tick_params(labelsize=6)
            ax.label_outer()
            ax.set_aspect('equal', adjustable='box')

        if xlim_g is not None:
            axes2[0, 0].set_xlim(xlim_g)
            axes2[0, 0].set_ylim(ylim_g)

        right_m2 = 1.65
        r2 = 1.0 - right_m2 / figw
        fig2.subplots_adjust(left=l, right=r2, top=t, bottom=b, hspace=0, wspace=0)

        sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        cbar_ax = fig2.add_axes([r2 + 0.18 / figw, b + 0.04 * (t - b),
                                  0.22 / figw,       0.92 * (t - b)])
        cbar = fig2.colorbar(sm, cax=cbar_ax)
        cbar.set_label(f'{q_var} [m⁻²]', fontsize=9)
        cbar.ax.tick_params(labelsize=7)
        fig2.suptitle(
            f'Heat flux on vessel — {HLOAD_NC}\n'
            f'n0=1e19  T0=10 eV  chi=1.0  N={args.nparticles:,}',
            fontsize=10, x=(l + r2) / 2, y=(t + 1.0) / 2)

        out2 = os.path.join(OUTDIR, 'test_hflux_3x3.png')
        plt.savefig(out2, dpi=150, bbox_inches='tight')
        plt.close()
        print(f'  Saved: {out2}')

    else:
        fig2, ax2 = plt.subplots(figsize=(9, 4))
        ax2.plot(vals.ravel())
        ax2.set_xlabel('Index');  ax2.set_ylabel(q_var)
        ax2.set_title(f'Heat flux — {q_var}  shape={vals.shape}')
        out2 = os.path.join(OUTDIR, 'test_hflux_profile.png')
        plt.savefig(out2, dpi=150, bbox_inches='tight')
        plt.close()
        print(f'  Saved: {out2}')

except Exception as e:
    print(f'  WARNING: heat flux 3×3 plot failed: {e}')

print('\nAll steps completed successfully.')
