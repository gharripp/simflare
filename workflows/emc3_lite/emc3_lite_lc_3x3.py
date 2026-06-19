#!/usr/bin/env python3
"""
EMC3-Lite connection-length 3×3 cross-section grid.

Runs the CONNECTION step at N_PHI toroidal angles spread across the
stellarator-symmetric half-period (0 → field_period/2), then assembles a
tight 3×3 figure identical in style to the FLARE Lc_3x3 workflow:

  • Each panel: full (R, Z) scatter coloured by L_c [m]
  • Vessel contour from WALL_DIV/vessel.kisslinger (solid black)
  • LCFS outline from the simsopt JSON (dashed, white fill)
  • Shared colorbar with viridis; zero-L_c cells hidden
  • hspace = wspace = 0 tight grid

Output: OUTPUT/lc_3x3.pdf

Prerequisites: the full EMC3-Lite pipeline must already have completed
(GRID_3D.txt + PLATES_MAG must exist in the run directory).

Usage
-----
    python workflows/emc3_lite/emc3_lite_lc_3x3.py \\
        --json /data/common/raffael.wendlinger/data/jellyfish/singular.json \\
        --run-dir runs/emc3_lite_jellyfish

    python workflows/emc3_lite/emc3_lite_lc_3x3.py --no-run   # plot from existing lc_*.txt files
"""

import argparse
import os
import shutil
import subprocess
import sys
import textwrap

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.dirname(os.path.dirname(SCRIPT_DIR))
EMC3_BIN   = os.path.join(REPO_ROOT, 'ext', 'emc3_lite', 'JOB', 'emc3_lite')

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--json', default=None, metavar='FILE',
                    help='simsopt archive JSON (for LCFS overlay); '
                         'defaults to the JSON copied into the run directory')
parser.add_argument('--run-dir', default=os.path.join(REPO_ROOT, 'runs', 'emc3_lite', 'designA_after_scaled'),
                    metavar='DIR', help='EMC3-Lite run directory')
parser.add_argument('--n-phi', type=int, default=9, metavar='N',
                    help='Number of phi slices (default 9 → 3×3 grid)')
parser.add_argument('--phi-max', type=float, default=None, dest='phi_max',
                    help='Upper phi [deg] for the slice spread (default: read from '
                         'start_input.ctr = half field period). Pass the mesh span '
                         'for an external/bobgrid grid (e.g. full period if no stellsym).')
parser.add_argument('--lc-max', type=float, default=None,
                    help='Colorbar upper limit [m] (default: 99th percentile)')
parser.add_argument('--no-run', action='store_true',
                    help='Skip EMC3-Lite; reuse existing lc_*.txt files in OUTPUT/')
parser.add_argument('--fl-max', type=float, default=500)
parser.add_argument('--lc-max-cm', type=float, default=5e3)
args = parser.parse_args()

RUN_DIR     = os.path.abspath(args.run_dir)
OUT_DIR     = os.path.join(RUN_DIR, 'OUTPUT')
os.makedirs(OUT_DIR, exist_ok=True)
VESSEL_FILE = os.path.join(RUN_DIR, 'WALL_DIV', 'vessel.kisslinger')
if not os.path.exists(VESSEL_FILE):           # bobgrid keeps the vessel at root too
    VESSEL_FILE = os.path.join(RUN_DIR, 'vessel.kisslinger')

# ── import shared helpers ──────────────────────────────────────────────────────
sys.path.insert(0, SCRIPT_DIR)
from emc3_lite_plot_lc import read_lc_txt
from preprocessing.kisslinger import vessel_contour_at_phi

# ── phi spread: explicit --phi-max, else read field period from start_input.ctr ─
phi_max_deg = 90.0   # default: nfp=2 half-period
if args.phi_max is not None:
    phi_max_deg = args.phi_max
else:
    try:
        with open(os.path.join(RUN_DIR, 'start_input.ctr')) as fh:
            for line in fh:
                parts = line.split()
                # K_REF  PHI_A  PHI_B  NRAD  NTOR
                if len(parts) >= 5 and parts[0].replace('.', '').isdigit():
                    phi_max_deg = float(parts[2]) / 2.0   # half of full field period
                    break
    except Exception:
        pass
print(f'Phi range: 0 → {phi_max_deg:.1f}°  ({args.n_phi} slices)')

phi_angles = np.linspace(0.0, phi_max_deg, args.n_phi, endpoint=False)

# ── locate the simsopt JSON (for LCFS) ────────────────────────────────────────
json_path = args.json
if json_path is None:
    # look for a JSON copied into the run directory
    for f in os.listdir(RUN_DIR):
        if f.endswith('.json'):
            json_path = os.path.join(RUN_DIR, f)
            break

# ── verify the upstream pipeline has actually produced the required files ─────
if not args.no_run:
    # The grid + target geometry must exist. The internal basemesh pipeline writes
    # them into IN_FILES/; the external (bobgrid) grid writes them at the run-dir
    # root and has NO Reference_Mesh (it doesn't use a basemesh), so only require
    # the grid + plates and accept either location.
    def _have(name):
        return any(os.path.exists(p := os.path.join(RUN_DIR, d, name))
                   and os.path.getsize(p) > 0 for d in ('IN_FILES', '.'))
    missing = [n for n in ('GRID_3D.txt', 'PLATES_MAG') if not _have(n)]
    if missing:
        sys.exit(
            'ERROR: missing EMC3-Lite grid/target files: ' + ', '.join(missing) +
            '\nRun the compute pipeline (emc3_lite_designA_test.py) or the bobgrid '
            'mesh+run stages first.'
        )

# ── run CONNECTION for each phi angle ─────────────────────────────────────────
lc_files = []
for phi in phi_angles:
    lc_out = os.path.join(OUT_DIR, f'lc_{phi:07.2f}deg.txt')
    lc_files.append((phi, lc_out))
    if args.no_run:
        if not os.path.exists(lc_out):
            sys.exit(f'ERROR --no-run: {lc_out} missing. Run without --no-run first.')
        continue

    ctr = os.path.join(RUN_DIR, f'lc_phi_{phi:07.2f}.ctr')
    with open(ctr, 'w') as fh:
        fh.write(textwrap.dedent(f"""\
            CONNECTION
            * Phi_plot  FL_MAX  LC_MAX(cm)
            {phi:.4f}   {int(args.fl_max)}   {args.lc_max_cm:.1e}
            END
        """))

    # Remove any existing LC.txt (real file or symlink) so we know the fresh
    # one was written by this CONNECTION call, not a previous run.
    for candidate in (os.path.join(RUN_DIR, 'LC.txt'),
                      os.path.join(OUT_DIR, 'LC.txt')):
        if os.path.islink(candidate) or os.path.exists(candidate):
            os.remove(candidate)

    print(f'  CONNECTION phi={phi:.1f}° ...', end=' ', flush=True)
    res = subprocess.run([EMC3_BIN], stdin=open(ctr), cwd=RUN_DIR,
                         capture_output=True, text=True)
    if res.returncode != 0:
        print('FAILED'); print(res.stderr[-400:]); sys.exit(1)

    # LC.txt is written to cwd (RUN_DIR) when no symlink is present,
    # or to OUTPUT/LC.txt when the symlink from the main RUN script exists.
    raw = os.path.join(RUN_DIR, 'LC.txt')
    if not os.path.exists(raw):
        raw = os.path.join(OUT_DIR, 'LC.txt')
    if not os.path.exists(raw):
        sys.exit(f'ERROR: LC.txt not found after CONNECTION at phi={phi:.1f}°')
    shutil.copy(raw, lc_out)
    print(f'→ {os.path.basename(lc_out)}')

# ── read all LC files ──────────────────────────────────────────────────────────
datasets = []
for phi, lc_file in lc_files:
    RR, ZZ, LC, phi_actual = read_lc_txt(lc_file)
    valid = LC[LC > 0]
    datasets.append(dict(RR=RR, ZZ=ZZ, LC=LC, phi=phi_actual))
    print(f'  phi={phi_actual:.1f}°  Lc=[{valid.min():.2f},{valid.max():.1f}] m  '
          f'zeros={(LC==0).sum()}' if valid.size else f'  phi={phi_actual:.1f}°  no valid cells')

# ── shared color scale ─────────────────────────────────────────────────────────
all_valid = np.concatenate([d['LC'][d['LC']>0] for d in datasets if (d['LC']>0).any()])
lc_max = args.lc_max or (np.percentile(all_valid, 99) if all_valid.size else 1.0)
lc_min = all_valid.min() if all_valid.size else 0.0
print(f'\nShared Lc: [{lc_min:.3f}, {lc_max:.1f}] m')

viridis = mpl.colormaps['viridis'].copy()
norm    = mpl.colors.Normalize(vmin=lc_min, vmax=lc_max)

# ── load LCFS from simsopt JSON ────────────────────────────────────────────────
lcfs_data = {}   # phi_deg → (R_lcfs, Z_lcfs) in metres
if json_path and os.path.exists(json_path):
    try:
        from simsopt._core import load as simsopt_load
        from simsopt.geo   import SurfaceXYZTensorFourier
        data   = simsopt_load(json_path)
        bssurf = data[0][0] if isinstance(data[0], (list, tuple)) else data[0]
        surf   = bssurf.surface
        surf_hi = SurfaceXYZTensorFourier(
            mpol=surf.mpol, ntor=surf.ntor, nfp=surf.nfp, stellsym=surf.stellsym,
            quadpoints_phi=np.linspace(0, 1, 256, endpoint=False),
            quadpoints_theta=np.linspace(0, 1, 256, endpoint=False))
        surf_hi.x = surf.x.copy()
        gamma    = surf_hi.gamma()           # (nphi, ntheta, 3)
        phis_deg = np.linspace(0, 360, 256, endpoint=False)
        for d in datasets:
            phi = d['phi']
            idx = int(np.argmin(np.abs(phis_deg - phi)))
            g   = gamma[idx]
            R   = np.sqrt(g[:, 0]**2 + g[:, 1]**2)
            Z   = g[:, 2]
            lcfs_data[phi] = (R, Z)
        print(f'LCFS loaded from {os.path.basename(json_path)}')
    except Exception as e:
        print(f'WARNING: LCFS load failed ({e}) — omitting LCFS overlay')

# ── figure layout (mirrors FLARE 3×3) ─────────────────────────────────────────
n_phi  = len(datasets)
n_cols = max(1, int(np.ceil(np.sqrt(n_phi))))
n_rows = max(1, int(np.ceil(n_phi / n_cols)))

# Panel geometry from vessel bounding box
try:
    vR0, vZ0, _ = vessel_contour_at_phi(VESSEL_FILE, 0.0)
    pad_r = 0.03 * (vR0.max() - vR0.min())
    pad_z = 0.03 * (vZ0.max() - vZ0.min())
    xlim  = (vR0.min() - pad_r, vR0.max() + pad_r)
    ylim  = (vZ0.min() - pad_z, vZ0.max() + pad_z)
except Exception:
    xlim, ylim = (0.15, 0.85), (-0.25, 0.25)

R_span   = xlim[1] - xlim[0]
Z_span   = ylim[1] - ylim[0]
cell_w   = 2.79
cell_h   = cell_w * Z_span / R_span * 0.80
lm, rm, tm, bm = 0.55, 1.65, 0.65, 0.38
figw = n_cols * cell_w + lm + rm
figh = n_rows * cell_h + tm + bm
l    = lm / figw;  r  = 1.0 - rm / figw
t    = 1.0 - tm / figh;  b  = bm / figh

fig, axes = plt.subplots(n_rows, n_cols, figsize=(figw, figh),
                         sharex=True, sharey=True,
                         gridspec_kw={'hspace': 0, 'wspace': 0},
                         squeeze=False)

sc_ref = None
for i, d in enumerate(datasets):
    ax   = axes[i // n_cols][i % n_cols]
    phi  = d['phi']

    # ── vessel ────────────────────────────────────────────────────────────────
    try:
        vR, vZ, _ = vessel_contour_at_phi(VESSEL_FILE, phi)
        if vR is not None:
            ax.plot(np.append(vR, vR[0]), np.append(vZ, vZ[0]), 'k-', lw=0.8)
    except Exception:
        pass

    # ── LCFS ──────────────────────────────────────────────────────────────────
    if phi in lcfs_data:
        R_l, Z_l = lcfs_data[phi]
        ax.fill(np.append(R_l, R_l[0]), np.append(Z_l, Z_l[0]),
                color='white', zorder=2)
        ax.plot(np.append(R_l, R_l[0]), np.append(Z_l, Z_l[0]),
                'k--', lw=0.8, zorder=3)

    # ── Lc filled mesh ────────────────────────────────────────────────────────
    # LC.txt is a structured flux-aligned quad mesh: nodes RR/ZZ are (NPOL+1, NRAD)
    # and one cell value LC is (NPOL, NRAD-1) — exactly pcolormesh's flat-shading
    # layout.  Mask LC<=0 (un-gridded core + dead SOL cells); no valid cell touches
    # a dead (0,0) node, so the fill is clean (continuous colormap, no marker gaps).
    LCm = np.ma.masked_less_equal(d['LC'], 0.0)
    if LCm.count():
        pc = ax.pcolormesh(d['RR'], d['ZZ'], LCm,
                           cmap=viridis, norm=norm, shading='flat',
                           rasterized=True, zorder=4)
        sc_ref = pc

    ax.text(0.03, 0.97,
            f'φ={phi:.1f}°',
            transform=ax.transAxes, fontsize=7, va='top', ha='left',
            bbox=dict(facecolor='white', alpha=0.65, edgecolor='none', pad=2), zorder=5)
    ax.set_xlabel('R [m]', fontsize=7)
    ax.set_ylabel('Z [m]', fontsize=7)
    ax.tick_params(labelsize=6)
    ax.label_outer()

# hide unused panels
for i in range(n_phi, n_rows * n_cols):
    axes[i // n_cols][i % n_cols].set_visible(False)

axes[0, 0].set_xlim(xlim)
axes[0, 0].set_ylim(ylim)
fig.subplots_adjust(left=l, right=r, top=t, bottom=b, hspace=0, wspace=0)

# ── shared colorbar ────────────────────────────────────────────────────────────
sm   = mpl.cm.ScalarMappable(norm=norm, cmap=viridis)
sm.set_array([])
cbar_ax = fig.add_axes([r + 0.18/figw, b + 0.04*(t-b), 0.22/figw, 0.92*(t-b)])
cbar    = fig.colorbar(sm, cax=cbar_ax)
cbar.set_label(r'$L_c$ [m]', fontsize=9)
cbar.ax.tick_params(labelsize=7)

# ── legend ─────────────────────────────────────────────────────────────────────
leg_handles = [Line2D([0],[0], color='k', lw=0.8, label='Vessel')]
if lcfs_data:
    leg_handles.append(Line2D([0],[0], color='k', lw=0.8, ls='--', label='LCFS'))
fig.legend(handles=leg_handles, fontsize=7, ncol=len(leg_handles),
           bbox_to_anchor=((l+r)/2, b - 0.01), bbox_transform=fig.transFigure,
           loc='upper center', framealpha=0.8)

run_name = os.path.basename(RUN_DIR)
fig.suptitle(f'EMC3-Lite  $L_c$  —  {run_name}',
             fontsize=10, x=(l+r)/2, y=(t+1.0)/2)

out_pdf = os.path.join(OUT_DIR, 'lc_3x3.pdf')
plt.savefig(out_pdf, bbox_inches='tight')
plt.close()
print(f'\nSaved: {out_pdf}')
