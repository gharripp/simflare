#!/usr/bin/env python3
"""
Prepare and run an EMC3-Lite test case for designA_after_scaled.json.

Pipeline:
  1. Load coils from simsopt JSON, evaluate B on a cylindrical grid.
  2. Condition the field:
       a. Mark cells near coil wires (|B|>B_BAD_G) as bad.
       b. Inpaint bad cells with nearest-good-neighbour values.
       c. Apply mild Gaussian smooth to blend inpainted boundaries.
       d. Enforce minimum |Bphi| (prevents RK-tracer zero-crossing crash).
  3. Write the field in Gourdon (.gou) binary format with ZERO stored
     derivatives.  This forces INTPOL_VACUUM into linear (trilinear)
     interpolation, which never undershoots between positive grid values.
  4. Write all EMC3-Lite config files and run basemesh → connection length.

Usage:
    python scripts/emc3_lite_designA_test.py
    python scripts/emc3_lite_designA_test.py --no-run   # prepare only

Run directory: runs/emc3_lite_designA/
"""

import argparse
import os
import shutil
import struct
import subprocess
import sys
import textwrap
import time

import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt

# ── paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT   = os.path.dirname(SCRIPT_DIR)
DATA_DIR    = '/data/common/raffael.wendlinger/data'
EMC3_BIN    = os.path.join(REPO_ROOT, 'ext', 'emc3_lite', 'JOB', 'emc3_lite')

sys.path.insert(0, os.path.join(REPO_ROOT, 'src'))
sys.path.insert(0, os.path.join(REPO_ROOT, 'ext'))

# ── args ───────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--json', default=None, metavar='FILE',
                    help='simsopt archive JSON (default: designA_after_scaled.json)')
parser.add_argument('--vessel', default=None, metavar='FILE',
                    help='Vessel Kisslinger file (default: extended_vessel.kisslinger)')
parser.add_argument('--run-dir', default=None, metavar='DIR',
                    help='Run directory (default: runs/emc3_lite_<config_name>)')
parser.add_argument('--no-run', action='store_true',
                    help='Prepare files but do not execute EMC3-Lite')
parser.add_argument('--nr',  type=int, default=64, help='Radial grid points (default 64)')
parser.add_argument('--nz',  type=int, default=64, help='Vertical grid points (default 64)')
parser.add_argument('--nf',  type=int, default=32,
                    help='Toroidal planes per field period (default 32)')
args = parser.parse_args()

_default_json    = os.path.join(DATA_DIR, 'orginal_designs', 'designA_after_scaled.json')
_default_vessel  = os.path.join(DATA_DIR, 'boundries', 'extended_vessel.kisslinger')
JSON_PATH        = os.path.abspath(args.json)   if args.json   else _default_json
VESSEL_FILE      = os.path.abspath(args.vessel) if args.vessel else _default_vessel
_config_name     = os.path.splitext(os.path.basename(JSON_PATH))[0]
RUN_DIR          = (os.path.abspath(args.run_dir) if args.run_dir
                    else os.path.join(REPO_ROOT, 'runs', 'emc3_lite', _config_name))

# ── load design ────────────────────────────────────────────────────────────────
print(f'\nLoading: {os.path.basename(JSON_PATH)} ...')
from preprocessing.simsopt_io import load_design
design = load_design(JSON_PATH)
bs   = design.bs
surf = design.surf
nfp  = design.nfp
print(f'  nfp={nfp}, stellsym={surf.stellsym}, {len(bs.coils)} coils (full device)')

# ── field grid ────────────────────────────────────────────────────────────────
NR, NZ, NF = args.nr, args.nz, args.nf
N_PER = nfp  # number of field periods stored in .gou

# Grid covers plasma (R=[37,58] cm, Z=[-15,15] cm) + SOL up to the vessel wall.
# designA vessel at phi=0: R=[18,77] cm, Z=[-17,17] cm.
# Use modest margins so the tracer can reach the wall without leaving the grid.
RMIN_CM, RMAX_CM = 20.0, 85.0
ZMIN_CM, ZMAX_CM = -45.0, 45.0

delta_R = (RMAX_CM - RMIN_CM) / (NR - 1)
delta_Z = (ZMAX_CM - ZMIN_CM) / (NZ - 1)
delta_F = 2.0 * np.pi / (NF * N_PER)   # rad — toroidal step between planes

R_cm = RMIN_CM + np.arange(NR) * delta_R
Z_cm = ZMIN_CM + np.arange(NZ) * delta_Z
phi_planes = np.arange(NF) * delta_F   # one field period

print(f'\nField grid:  R=[{RMIN_CM},{RMAX_CM}] cm ({NR} pts, dR={delta_R:.2f} cm)  '
      f'Z=[{ZMIN_CM},{ZMAX_CM}] cm ({NZ} pts, dZ={delta_Z:.2f} cm)  '
      f'{NF} phi-planes × {N_PER} periods')

# ── evaluate B ────────────────────────────────────────────────────────────────
# simsopt B_cyl() returns [BR, Bphi, BZ] in Tesla; we convert to Gauss (×1e4).
# ba[:,0] = BF (Bphi), ba[:,1] = BR, ba[:,2] = BZ — Gourdon convention.
T_TO_G = 1.0e4

print(f'\nEvaluating B at {NF}×{NR}×{NZ} = {NF*NR*NZ:,} points ...')
t0 = time.time()

BF = np.zeros((NF, NR, NZ), dtype=np.float32)
BR = np.zeros((NF, NR, NZ), dtype=np.float32)
BZ = np.zeros((NF, NR, NZ), dtype=np.float32)

R_m = R_cm * 0.01
Z_m = Z_cm * 0.01
RR, ZZ = np.meshgrid(R_m, Z_m, indexing='ij')

for iphi, phi in enumerate(phi_planes):
    pts = np.column_stack([RR.ravel(), np.full(NR * NZ, phi), ZZ.ravel()])
    bs.set_points_cyl(pts)
    Bc = bs.B_cyl()
    BF[iphi] = (Bc[:, 1] * T_TO_G).reshape(NR, NZ).astype(np.float32)  # Bphi
    BR[iphi] = (Bc[:, 0] * T_TO_G).reshape(NR, NZ).astype(np.float32)  # BR
    BZ[iphi] = (Bc[:, 2] * T_TO_G).reshape(NR, NZ).astype(np.float32)  # BZ
    if (iphi + 1) % 8 == 0 or iphi == 0:
        Bmax = float(np.max(np.sqrt(BF[iphi]**2 + BR[iphi]**2 + BZ[iphi]**2)))
        print(f'  phi[{iphi+1:2d}/{NF}]={np.degrees(phi):6.2f}°  '
              f'|B|_max={Bmax:.0f} G  ({time.time()-t0:.0f} s)')

print(f'  Done in {time.time()-t0:.1f} s')

# ── condition the field ────────────────────────────────────────────────────────
# Step 1: inpaint cells that are near coil wires (Biot-Savart singularities).
#
# Any cell with |B| above B_BAD_G is "near a coil wire" and gets replaced by
# the value of its nearest GOOD neighbour.  nearest-neighbour inpainting (via
# distance_transform_edt) guarantees continuity: bad cells get values from the
# adjacent plasma field rather than from an artificial cap.
B_BAD_G = 3000.0   # G — ~3× typical plasma |B|; marks near-coil cells

bad = (   (np.abs(BF) > B_BAD_G)
        | (np.abs(BR) > B_BAD_G)
        | (np.abs(BZ) > B_BAD_G) )
n_bad = int(bad.sum())
print(f'\nInpainting {n_bad} bad cells (|B|>{B_BAD_G:.0f} G, '
      f'{100*n_bad/(NF*NR*NZ):.2f}%) ...')

if 0 < n_bad < NF * NR * NZ:
    _, nn_idx = distance_transform_edt(bad, return_indices=True)
    BF = BF[tuple(nn_idx)]
    BR = BR[tuple(nn_idx)]
    BZ = BZ[tuple(nn_idx)]

# Step 2: mild Gaussian smooth to blend inpainted cell boundaries.
# sigma=1.0 cell ≈ 1 delta_R; keeps plasma field essentially unchanged.
print('Gaussian smoothing (sigma=1.0 cell) ...')
BF = gaussian_filter(BF.astype(np.float64), sigma=1.0).astype(np.float32)
BR = gaussian_filter(BR.astype(np.float64), sigma=1.0).astype(np.float32)
BZ = gaussian_filter(BZ.astype(np.float64), sigma=1.0).astype(np.float32)

# Step 3: hard cap to prevent filter artefacts at grid edges.
B_CLIP_G = 5000.0
BF = np.clip(BF, -B_CLIP_G, B_CLIP_G)
BR = np.clip(BR, -B_CLIP_G, B_CLIP_G)
BZ = np.clip(BZ, -B_CLIP_G, B_CLIP_G)

# Step 4: enforce a minimum absolute BF (Bphi) everywhere.
#
# The EMC3-Lite RK field-line tracer uses  dR/dphi = BR/BF.  If BF crosses zero,
# the step size FA = R*H/BF diverges.  Near Z=0 (equatorial plane), stellarator
# symmetry gives BR≈0, so 0*Inf = NaN → bad array index → SIGSEGV.
#
# BF_MIN_G is set to a fraction of the typical on-axis field (~875 G) and well
# above what cubic Hermite interpolation could undershoot even with large stored
# derivatives.  The value only matters in the near-coil/outside-vessel region.
BF_SIGN = float(np.sign(np.median(BF)))   # +1 for positive-Bphi device
BF_MIN_G = 200.0
n_clamped = int(np.sum(BF * BF_SIGN < BF_MIN_G))
if n_clamped > 0:
    print(f'Clamping {n_clamped} cells with |BF|<{BF_MIN_G:.0f} G '
          f'(near-coil / outside-vessel region, sign={BF_SIGN:+.0f})')
    BF = np.where(BF * BF_SIGN < BF_MIN_G,
                  np.float32(BF_SIGN * BF_MIN_G),
                  BF).astype(np.float32)

# Sanity check
mid_R = slice(NR // 4, 3 * NR // 4)
mid_Z = slice(NZ // 4, 3 * NZ // 4)
BF_core = BF[:, mid_R, mid_Z]
print(f'BF (Bphi) in central 50% of grid after conditioning: '
      f'[{BF_core.min():.0f}, {BF_core.max():.0f}] G  '
      f'(mean={BF_core.mean():.0f} G, min_abs={np.abs(BF_core).min():.0f} G)')

# ── assemble ba with ZERO stored derivatives ───────────────────────────────────
# Gourdon format has 8 components per cell:
#   [0] BF (Bphi)   [1] BR   [2] BZ
#   [3] DBFR  [4] DBFZ  [5] DBRR  [6] DBRZ  [7] DBZZ
#
# INTPOL_VACUUM uses a tricubic Hermite interpolation that mixes field values
# with stored derivatives.  With NON-ZERO derivatives, the cubic correction can
# undershoot BF below zero between grid cells (Runge's phenomenon), even when
# all node values are positive.  Setting derivatives to ZERO forces the scheme
# to use a linear (non-overshooting) interpolation of the node values only.
# Accuracy is reduced vs. the full cubic, but correctness is guaranteed.
zeros = np.zeros((NF, NR, NZ), dtype=np.float32)
ba = np.stack([BF, BR, BZ, zeros, zeros, zeros, zeros, zeros], axis=0)

# ── write .gou binary ─────────────────────────────────────────────────────────
# Fortran big-endian unformatted: two records.
# Record 1 (168 bytes):  CHARACTER*72 + 3×REAL*8 + 5×REAL*8 + 8×INTEGER
# Record 2 (4×8×NF×NR×NZ bytes):  REAL*4 ba(8,NF,NR,NZ) in column-major order

def _frec(data: bytes) -> bytes:
    n = struct.pack('>I', len(data))
    return n + data + n

os.makedirs(RUN_DIR, exist_ok=True)
vac_dir = os.path.join(RUN_DIR, 'VAC_FIELDS')
os.makedirs(vac_dir, exist_ok=True)
gou_path = os.path.join(vac_dir, f'{_config_name}.gou')

titre = (_config_name.encode()[:72] + b' ' * 72)[:72]   # exactly 72 bytes
header = (
    titre
    + struct.pack('>3d', delta_F, delta_R, delta_Z)
    + struct.pack('>5d', RMIN_CM, RMAX_CM, (RMIN_CM + RMAX_CM) / 2, ZMIN_CM, ZMAX_CM)
    + struct.pack('>8i', NF, NR, N_PER, NZ, 0, 0, 0, 0)
)
assert len(header) == 168, f'header {len(header)} != 168'

print(f'\nWriting {os.path.relpath(gou_path, REPO_ROOT)} ...')
with open(gou_path, 'wb') as fout:
    fout.write(_frec(header))
    # Must be big-endian: Fortran opens with convert='BIG_ENDIAN'
    fout.write(_frec(ba.flatten(order='F').astype('>f4').tobytes()))
print(f'  {os.path.getsize(gou_path) / 1024:.0f} kB  (zero derivatives — linear interp)')

# Text list file pointing to the binary .gou
field_list = os.path.join(vac_dir, f'{_config_name}.field')
with open(field_list, 'w') as f:
    f.write(f"1  1.0\n'VAC_FIELDS/{_config_name}.gou'  1.0\n")

# ── build run directory ───────────────────────────────────────────────────────
for d in ['WALL_DIV', 'IN_FILES', 'OUTPUT']:
    os.makedirs(os.path.join(RUN_DIR, d), exist_ok=True)

shutil.copy(VESSEL_FILE, os.path.join(RUN_DIR, 'WALL_DIV', 'vessel.kisslinger'))
print(f'Vessel: {os.path.basename(VESSEL_FILE)} → WALL_DIV/vessel.kisslinger')

# input.nml
# fn_target must be a TARGET LIST FILE (not a Kisslinger wall file directly).
# Format:  NLIM\n  'plate_file.kisslinger'  NPOL  NTOR\n ...
# Both OPEN_TARGETS (CASE 4) and TARGET_OPEN (CASE 7/CONNECT_LENGTH) use this.
targets_file = os.path.join(RUN_DIR, 'WALL_DIV', 'targets.kisslinger')
with open(targets_file, 'w') as f:
    f.write("1\n'WALL_DIV/vessel.kisslinger'   50   20\n")

with open(os.path.join(RUN_DIR, 'input.nml'), 'w') as f:
    f.write(f"""&BASIC_INPUTS
fn_field   ='VAC_FIELDS/{_config_name}.field'
fn_wall    ='WALL_DIV/vessel.kisslinger'
fn_target  ='WALL_DIV/targets.kisslinger'
refe_mesh  ='IN_FILES/Reference_Mesh'
/
""")

# basemesh_input.ctr
# Auto-derive R-axis and outboard extent from the LCFS at phi=0.
# The SATISFIED check inside EMC3-Lite needs the R range to start just outside
# the magnetic axis (where iota and r_eff vary smoothly) and extend outward
# toward — but not past — the last closed flux surface.
#
# Strategy: use the LCFS centroid at phi=0 as the axis proxy, then scan two
# annuli covering the outer half of the LCFS.  Dense scanning (NSP≥30) is
# required for the picky SATISFIED check.
gamma_phi0 = surf.gamma()[0]            # (ntheta, 3) at phi=0
R_lcfs_phi0 = np.sqrt(gamma_phi0[:, 0]**2 + gamma_phi0[:, 1]**2) * 100.0  # m → cm
R_axis_cm   = float(R_lcfs_phi0.mean())                                  # centroid
R_lcfs_max  = float(R_lcfs_phi0.max())
R_lcfs_min  = float(R_lcfs_phi0.min())

# Strategy:
#   The simsopt LCFS in the JSON is the *target* boundary used during coil
#   optimisation — it is NOT guaranteed to be the actual vacuum magnetic LCFS.
#   For stellarators with imperfect QS the closed-flux-surface region can be
#   substantially smaller than the simsopt target surface.
#
#   We therefore scan TWO wide overlapping ranges starting just outside the
#   axis and extending nearly to the LCFS outboard edge.  EMC3-Lite picks the
#   first valid flux surface in each range, so this is robust to the actual
#   LCFS being anywhere in the outer half.  NSP=50 in each range gives a
#   bisection resolution of ~0.1 cm.
plasma_r = R_lcfs_max - R_axis_cm
R_inner_lo  = R_axis_cm + 0.10 * plasma_r       # well inside the plasma
R_inner_hi  = R_axis_cm + 0.40 * plasma_r       # 40% of minor radius
R_outer_lo  = R_axis_cm + 0.45 * plasma_r       # overlap inner range slightly
R_outer_hi  = R_lcfs_max - 0.10                 # 1 mm short of the target LCFS

print(f'\nLCFS (simsopt target) at phi=0: R=[{R_lcfs_min:.2f}, {R_lcfs_max:.2f}] cm  '
      f'centroid (axis proxy) = {R_axis_cm:.2f} cm  '
      f'plasma extent (outboard) = {plasma_r:.2f} cm')
print(f'Basemesh scan ranges: '
      f'[{R_inner_lo:.2f}, {R_inner_hi:.2f}]  '
      f'[{R_outer_lo:.2f}, {R_outer_hi:.2f}] cm')

with open(os.path.join(RUN_DIR, 'basemesh_input.ctr'), 'w') as f:
    f.write(f"""BASE MESH
* NT_RF phi planes and their angles [deg]
2   0.  90.
* NR_RF (flux surfaces)   NP_RF (poloidal points per surface)
2   401
* IST: seed phi plane index (1 = phi=0 deg)
1
* R_A  R_B  NSP  (wide outer range — actual LCFS may be inside simsopt target)
{R_inner_lo:.2f}  {R_inner_hi:.2f}  50
{R_outer_lo:.2f}  {R_outer_hi:.2f}  80
* output file
'IN_FILES/Reference_Mesh'
END BASE MESH
""")

# start_input.ctr (3D mesh)
# nfp=2 → field period 0°–180°; K_REF=1 selects the phi=0° seed plane.
with open(os.path.join(RUN_DIR, 'start_input.ctr'), 'w') as f:
    f.write(textwrap.dedent("""\
        MESH
        * NZONE  R_LCFS  PHI_LCFS
        1   0.   0.
        * K_REF  PHI_A  PHI_B  NRAD  NTOR
        1   0.   180.   100   65
        TARGET
        END
    """))

# lc_input.ctr (connection length)
with open(os.path.join(RUN_DIR, 'lc_input.ctr'), 'w') as f:
    f.write(textwrap.dedent("""\
        CONNECTION
        * Phi_plot  FL_MAX(m)  LC_MAX(cm)
        0.0          500    1.E5
        END
    """))

# trac_input.ctr (Poincaré / field-line tracing — optional diagnostic)
with open(os.path.join(RUN_DIR, 'trac_input.ctr'), 'w') as f:
    f.write(textwrap.dedent("""\
        TRAC
        5  0.0
        1   0.5   0.   41.0   0.   300   0.   0.
        1   0.5   0.   44.0   0.   300   0.   0.
        1   0.5   0.   47.0   0.   300   0.   0.
        1   0.5   0.   50.0   0.   300   0.   0.
        1   0.5   0.   53.0   0.   300   0.   0.
        END
    """))

# RUN shell script
run_sh = os.path.join(RUN_DIR, 'RUN')
with open(run_sh, 'w') as f:
    f.write(textwrap.dedent(f"""\
        #!/bin/bash
        # EMC3-Lite run: {_config_name}
        # Usage: bash RUN   (from this directory)
        set -euo pipefail
        EMC3="{EMC3_BIN}"

        # Symlinks expected by EMC3-Lite
        for lnk in Existing_Field_lines.txt Existing_Flux_tubes.txt \\
                    GRID_3D.txt PLATES_MAG LIM_CELLS LC.txt \\
                    TARGET_PROFILES out; do
            rm -f "$lnk"
        done
        ln -sf IN_FILES/Existing_Field_lines.txt Existing_Field_lines.txt || true
        ln -sf IN_FILES/Existing_Flux_tubes.txt  Existing_Flux_tubes.txt  || true
        ln -sf IN_FILES/GRID_3D.txt              GRID_3D.txt              || true
        ln -sf IN_FILES/PLATES_MAG               PLATES_MAG               || true
        ln -sf IN_FILES/LIM_CELLS                LIM_CELLS                || true
        ln -sf OUTPUT/LC.txt                     LC.txt                   || true
        ln -sf OUTPUT/TARGET_PROFILES            TARGET_PROFILES          || true
        ln -sf OUTPUT/out                        out                      || true

        echo "=== Step 1: Base mesh ==="
        "$EMC3" < basemesh_input.ctr 2>&1 | tee OUTPUT/basemesh.log

        echo "=== Step 2: 3D mesh + target ==="
        "$EMC3" < start_input.ctr 2>&1 | tee OUTPUT/start.log

        echo "=== Step 3: Connection length ==="
        "$EMC3" < lc_input.ctr 2>&1 | tee OUTPUT/lc.log

        echo "=== Done — outputs in OUTPUT/ ==="
        ls -lh OUTPUT/
    """))
os.chmod(run_sh, 0o755)

# ── summary ───────────────────────────────────────────────────────────────────
print(f'\n{"─"*60}')
print(f'Run dir: {RUN_DIR}')
for sub in ['VAC_FIELDS', 'WALL_DIV', '']:
    d = os.path.join(RUN_DIR, sub)
    if os.path.isdir(d):
        for fn in sorted(os.listdir(d)):
            fp = os.path.join(d, fn)
            if os.path.isfile(fp):
                rel = os.path.relpath(fp, RUN_DIR)
                print(f'  {rel:45s}  {os.path.getsize(fp):>10,} B')
print(f'{"─"*60}')

# ── run ───────────────────────────────────────────────────────────────────────
if args.no_run:
    print('\n--no-run: skip execution.  Run manually:')
    print(f'  cd {RUN_DIR} && bash RUN')
else:
    print(f'\nRunning EMC3-Lite ...')
    result = subprocess.run(['bash', 'RUN'], cwd=RUN_DIR)
    if result.returncode != 0:
        print(f'\nEMC3-Lite exited with code {result.returncode}')
        sys.exit(result.returncode)
    print('\nDone.')
    lc_file = os.path.join(RUN_DIR, 'OUTPUT', 'LC.txt')
    if os.path.exists(lc_file):
        print(f'Connection-length output: {lc_file}')
