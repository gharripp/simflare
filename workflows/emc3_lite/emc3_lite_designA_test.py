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
    python workflows/emc3_lite/emc3_lite_designA_test.py
    python workflows/emc3_lite/emc3_lite_designA_test.py --no-run   # prepare only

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
REPO_ROOT   = os.path.dirname(os.path.dirname(SCRIPT_DIR))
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
                    help="Vessel Kisslinger file, or the literal 'json' to extract "
                         "the wall from the design's own vessel SDF "
                         '(default: extended_vessel.kisslinger)')
parser.add_argument('--run-dir', default=None, metavar='DIR',
                    help='Run directory (default: runs/emc3_lite/<config>_<vessel>)')
parser.add_argument('--no-run', action='store_true',
                    help='Prepare files but do not execute EMC3-Lite')
parser.add_argument('--nr',  type=int, default=64, help='Radial grid points (default 64)')
parser.add_argument('--nz',  type=int, default=64, help='Vertical grid points (default 64)')
parser.add_argument('--nf',  type=int, default=32,
                    help='Toroidal planes per field period (default 32)')
parser.add_argument('--n-flux-surfaces', type=int, default=3, metavar='N',
                    dest='n_flux_surfaces',
                    help='Number of flux surfaces in the EMC3-Lite basemesh '
                         '(NR_RF). Higher values give shorter wall-extrapolation '
                         'vectors → fewer "X-like cross-section" failures, at the '
                         'cost of more compute. Default 3; designA also works '
                         'with 2; larger configs may need 4–5.')
args = parser.parse_args()

_default_json    = os.path.join(DATA_DIR, 'orginal_designs', 'designA_after_scaled.json')
_default_vessel  = os.path.join(DATA_DIR, 'boundries', 'extended_vessel.kisslinger')
JSON_PATH        = os.path.abspath(args.json)   if args.json   else _default_json

# Vessel: the literal 'json' extracts the wall from the design's own vessel SDF
# (generated after the design is loaded, below); otherwise it is a Kisslinger path.
VESSEL_FROM_JSON = (args.vessel == 'json')
if VESSEL_FROM_JSON:
    VESSEL_FILE  = None            # filled in after the design is loaded
    _vessel_name = 'json'
else:
    VESSEL_FILE  = os.path.abspath(args.vessel) if args.vessel else _default_vessel
    _vessel_name = os.path.splitext(os.path.basename(VESSEL_FILE))[0]
    _vessel_name = _vessel_name[:-len('_vessel')] if _vessel_name.endswith('_vessel') else _vessel_name
_config_name     = os.path.splitext(os.path.basename(JSON_PATH))[0]
RUN_DIR          = (os.path.abspath(args.run_dir) if args.run_dir
                    else os.path.join(REPO_ROOT, 'runs', 'emc3_lite',
                                      f'{_config_name}_{_vessel_name}'))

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

# Extract the wall from the design's own vessel SDF when --vessel json was given.
if VESSEL_FROM_JSON:
    from preprocessing.vessel import vessel_kisslinger_from_json
    VESSEL_FILE = os.path.join(RUN_DIR, 'vessel_from_json.kisslinger')
    print('Vessel: extracting from design SDF → vessel_from_json.kisslinger')
    vessel_kisslinger_from_json(design.raw, VESSEL_FILE)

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
#   optimisation — it is NOT necessarily the actual vacuum magnetic LCFS.
#   For stellarators with imperfect QS the closed-flux-surface region can be
#   substantially smaller than the simsopt target surface.
#
#   We distribute NR_RF flux surfaces evenly across the outboard plasma extent
#   (10% to OUTER_HI_FRAC of plasma_r past the magnetic-axis proxy), with each
#   surface getting a dense R scan range.  The basemesh execution will retry
#   with progressively smaller OUTER_HI_FRAC if the first attempt fails.
#
#   NR_RF=3 (default) gives 3 flux surfaces.  This shortens the wall-extrapolation
#   vector in base_mesh.f line 189 (`RT(2) = RT(1) + (RF(NR_RF-1)-RT(1))*1000`,
#   which uses the LAST TWO surfaces).  With more surfaces those two are closer
#   together, so the ×1000 extrapolation lands more smoothly on the wall and the
#   convexity check at line 201 passes.
NR_RF      = args.n_flux_surfaces
plasma_r   = R_lcfs_max - R_axis_cm
INNER_FRAC = 0.10                # lowest scan starts at 10% past axis

# Retry matrix.  Each row is one attempt: (np_rf, hi_frac, nr_rf_bump)
#   np_rf       — poloidal-mesh resolution.  Lower = larger angular gap
#                 between adjacent J values → wall-extrapolation flips
#                 less likely at the outboard top.
#   hi_frac     — % of plasma_r past axis where the outermost scan ends.
#   nr_rf_bump  — added to base NR_RF for this attempt.  More flux surfaces
#                 mean a shorter wall-extrapolation vector in
#                 base_mesh.f line 189 (`(RF(NR_RF-1)-RF(NR_RF-2))*1000`),
#                 which is the most reliable fix for the "X-like" failures
#                 at the wall slab I=NR_RF-1.
#
# IST is fixed at 1 throughout: empirically IST=2 fails for jellyfish-class
# configs because the R-scan ranges are computed from the phi=0° LCFS but
# SATISFIED then seeds at phi=90° where flux surfaces sit at different R.
RETRY_MATRIX = [
    # standard attempts at user's NR_RF
    (201, 0.85, 0),
    (201, 0.65, 0),
    (101, 0.75, 0),
    (151, 0.55, 0),
    # escalate to NR_RF+1
    (201, 0.85, 1),
    (201, 0.65, 1),
    # escalate to NR_RF+2
    (201, 0.85, 2),
    (201, 0.65, 2),
    # tight band — for configs whose vacuum LCFS is much smaller than the simsopt
    # target (e.g. designA_after_scaled, where the closed-flux region is ~2.6 cm vs
    # an 8.27 cm target). Packs all surfaces inside the real closed region so the
    # finder doesn't scan annuli that fall in the open/stochastic SOL.
    (201, 0.40, 0),
    (201, 0.30, 0),
    (201, 0.20, 0),
    (201, 0.25, 1),
    (201, 0.20, 1),
]

print(f'\nLCFS (simsopt target) at phi=0: R=[{R_lcfs_min:.2f}, {R_lcfs_max:.2f}] cm  '
      f'axis ≈ {R_axis_cm:.2f} cm  plasma_r = {plasma_r:.2f} cm')
print(f'Basemesh:  NR_RF = {NR_RF} flux surface(s) + wall extrapolation')

def _write_basemesh(np_rf, outer_hi_frac, nr_rf_bump=0):
    """Write basemesh_input.ctr with (NR_RF + nr_rf_bump) flux surfaces evenly
    distributed between INNER_FRAC and outer_hi_frac of plasma_r past axis."""
    nr_rf = NR_RF + nr_rf_bump
    edges = np.linspace(INNER_FRAC, outer_hi_frac, nr_rf + 1)
    R_edges = R_axis_cm + edges * plasma_r
    ranges = [(R_edges[i], R_edges[i+1], 50) for i in range(nr_rf)]

    print(f'  Basemesh  NR_RF={nr_rf}  NP_RF={np_rf}  '
          f'outer={100*outer_hi_frac:.0f}% of plasma_r:')
    for i, (lo, hi, nsp) in enumerate(ranges):
        print(f'    sf #{i+1}: R=[{lo:.2f}, {hi:.2f}] cm  NSP={nsp}')

    range_lines = '\n'.join(f'{lo:.2f}  {hi:.2f}  {nsp}' for lo, hi, nsp in ranges)
    with open(os.path.join(RUN_DIR, 'basemesh_input.ctr'), 'w') as f:
        f.write(f"""BASE MESH
* NT_RF phi planes and their angles [deg]
2   0.  90.
* NR_RF (flux surfaces)   NP_RF (poloidal points per surface)
{nr_rf}   {np_rf}
* IST: seed phi plane index
1
* R_A  R_B  NSP  ({nr_rf} ranges, evenly distributed across plasma_r)
{range_lines}
* output file
'IN_FILES/Reference_Mesh'
END BASE MESH
""")

# Initial attempt — first row of the matrix
_write_basemesh(*RETRY_MATRIX[0])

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

    def _run_step(label, ctr_file, log_file):
        """Run a single EMC3-Lite step (basemesh/start/lc) via subprocess.

        EMC3-Lite always returns 0 (Fortran STOP), so success must be detected
        by checking the expected output files after the call.
        """
        print(f'\n=== {label} ===')
        with open(os.path.join(RUN_DIR, log_file), 'w') as logfh, \
             open(os.path.join(RUN_DIR, ctr_file)) as stdin:
            res = subprocess.run([EMC3_BIN], stdin=stdin,
                                 stdout=logfh, stderr=subprocess.STDOUT,
                                 cwd=RUN_DIR)
        with open(os.path.join(RUN_DIR, log_file)) as logfh:
            print(logfh.read()[-1500:])
        return res.returncode

    # Symlinks expected by EMC3-Lite (it reads/writes from cwd)
    for lnk, target in [
        ('Existing_Field_lines.txt', 'IN_FILES/Existing_Field_lines.txt'),
        ('Existing_Flux_tubes.txt',  'IN_FILES/Existing_Flux_tubes.txt'),
        ('GRID_3D.txt',              'IN_FILES/GRID_3D.txt'),
        ('PLATES_MAG',               'IN_FILES/PLATES_MAG'),
        ('LIM_CELLS',                'IN_FILES/LIM_CELLS'),
        ('LC.txt',                   'OUTPUT/LC.txt'),
        ('TARGET_PROFILES',          'OUTPUT/TARGET_PROFILES'),
        ('out',                      'OUTPUT/out'),
    ]:
        lpath = os.path.join(RUN_DIR, lnk)
        if os.path.islink(lpath) or os.path.exists(lpath):
            os.remove(lpath)
        os.symlink(target, lpath)

    # ── Step 1: basemesh with multi-dimension retry (NP_RF × hi_frac × NR_RF) ─
    REF_MESH = os.path.join(RUN_DIR, 'IN_FILES', 'Reference_Mesh')
    success = False
    for attempt, params in enumerate(RETRY_MATRIX, start=1):
        if attempt > 1:
            np_rf, hi_frac, bump = params
            print(f'\n[Retry {attempt-1}/{len(RETRY_MATRIX)-1}] basemesh '
                  f'with NR_RF={NR_RF+bump}, NP_RF={np_rf}, '
                  f'outer_hi={hi_frac} ...')
            _write_basemesh(*params)
            # Remove the stale (incomplete) Reference_Mesh from the previous attempt
            if os.path.exists(REF_MESH):
                os.remove(REF_MESH)
        _run_step('Step 1: Base mesh', 'basemesh_input.ctr', 'OUTPUT/basemesh.log')
        if os.path.exists(REF_MESH) and os.path.getsize(REF_MESH) > 0:
            success = True
            break

    if not success:
        print('\nERROR: basemesh failed for every attempted parameter combination.\n'
              f'Tried (NP_RF, hi_frac, NR_RF_bump) = {RETRY_MATRIX}\n'
              f'Inspect {os.path.join(RUN_DIR, "OUTPUT", "basemesh.log")}.\n'
              f'Suggested next steps:\n'
              f'  * raise --n-flux-surfaces beyond the current {NR_RF + max(p[2] for p in RETRY_MATRIX)}\n'
              f'  * patch ext/emc3_lite/Source/base_mesh.f to soften the convexity\n'
              f'    check at I=NR_RF-1 (wall slab) — see docs/emc3_lite_patches.md')
        sys.exit(2)

    # ── Step 2: 3D mesh + targets ─────────────────────────────────────────────
    _run_step('Step 2: 3D mesh + target', 'start_input.ctr', 'OUTPUT/start.log')
    GRID_3D = os.path.join(RUN_DIR, 'IN_FILES', 'GRID_3D.txt')
    if not (os.path.exists(GRID_3D) and os.path.getsize(GRID_3D) > 0):
        print(f'\nERROR: 3D mesh step did not produce GRID_3D.txt.\n'
              f'Inspect {os.path.join(RUN_DIR, "OUTPUT", "start.log")}')
        sys.exit(2)

    # ── Step 3: connection length ─────────────────────────────────────────────
    _run_step('Step 3: Connection length', 'lc_input.ctr', 'OUTPUT/lc.log')
    LC_TXT = os.path.join(RUN_DIR, 'OUTPUT', 'LC.txt')
    if not (os.path.exists(LC_TXT) and os.path.getsize(LC_TXT) > 0):
        print(f'\nERROR: connection-length step did not produce LC.txt.\n'
              f'Inspect {os.path.join(RUN_DIR, "OUTPUT", "lc.log")}')
        sys.exit(2)

    print('\n=== Pipeline finished successfully ===')
    print(f'Connection-length output: {LC_TXT}')
