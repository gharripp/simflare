#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# hint.sh — submit the full simsopt-JSON → free-boundary HINT equilibrium pipeline
#           for one design, as a single MPI Slurm job.
#
# Pipeline (run_workflow.sh, all into ONE run dir):
#   1. VMEC      — fixed-boundary vacuum wout + mgrid (coil field) from the JSON
#   2. vessel    — HINT vessel .dat from the JSON's vessel SDF
#   3. namelists — MKVAC / MKFLX / MKLIM / HINT .inp files
#   4. MKVAC     — mgrid  → vac.nc        (serial)
#   5. MKFLX     — wout   → flx.nc        (serial)
#   5. MKLIM     — vessel → limiter.nc    (serial)
#   6. HINT      — vac+flx+lim → eq.nc    (MPI, mpirun -np $SLURM_NTASKS)
#
# Engines: VMEC = ext/vmec2000 (vmec py pkg), HINT/MKx = ext/hint/bin.
# Everything runs in the single `simflare` conda env.
#
# Usage (from repo root) — JSON is REQUIRED, no default:
#   JSON=/data/common/raffael.wendlinger/data/orginal_designA_scaled/designA_after_scaled.json \
#       bash workflows/hint/hint.sh
#
# Common overrides (env vars; full list in workflows/hint/run_workflow.sh header):
#   VESSEL=json          # vessel source (default 'json' = extract from design SDF);
#                        # or a boundary stem → data/boundries/<VESSEL>_vessel.kisslinger
#                        # (e.g. VESSEL=origami / extended), or an explicit .kisslinger path
#   KPROCS=4              # HINT MPI ranks (= Slurm --ntasks); must divide NTOR
#   MTOR=2               # field periods used by HINT
#   NR=128 NZ=128 NTOR=64            # HINT R/Z/phi grid resolution
#   BOX=vessel           # fit grid + mgrid to the vessel walls (default); 'manual'
#                        # uses RMINB/RMAXB/ZMINB/ZMAXB + LCFS±40% mgrid instead
#   RMINB=.. RMAXB=.. ZMINB=.. ZMAXB=..  # HINT R-Z box [m] (only when BOX=manual)
#   BETA=0.0001 BT0=0.0875           # plasma beta seed, on-axis B [T]
#   BETA_PERCENT=0.0 IMIN=0.0        # VMEC pressure / current seed
#   VMEC_NPHI=128 VMEC_NR=128 VMEC_NZ=128          # mgrid resolution
#   NSTEP=20 NSTEPB=50 DT_B=0.00002  # HINT relaxation steps
#   TIME=06:00:00 MEM=32G            # Slurm walltime / memory
#   PLOT=1  QUANTITIES="P B"  N_PHI=9   # 3×3 plots, step [7/7] of the job
#                                    # (PLOT=0 skip all; QUANTITIES ⊆ P B B_R B_phi B_Z)
#   POINCARE=1  PC_SEEDS_R=60  PC_SEEDS_OUTER=40  PC_TURNS=400   # 3×3 Poincaré
#                        # flux-surface plot (per-field-line colour, vessel = black,
#                        # optimization surface from the JSON = red dashed)
#
# Run dir: runs/hint/<json_folder>, e.g. for the JSON above →
#   runs/hint/orginal_designA_scaled
# ══════════════════════════════════════════════════════════════════════════════

set -euo pipefail
cd /data/common/raffael.wendlinger/simflare

REPO_ROOT="/data/common/raffael.wendlinger/simflare"
DATA_DIR="/data/common/raffael.wendlinger/data"
ENV_PATH="/data/common/raffael.wendlinger/envs/simflare"
CONDA_INIT="/data/common/software/install/miniconda3/etc/profile.d/conda.sh"

# ── required input ──────────────────────────────────────────────────────────────
if [[ -z "${JSON:-}" ]]; then
    echo "ERROR: JSON must be set (path to the design JSON)." >&2
    echo "  e.g. JSON=${DATA_DIR}/orginal_designA_scaled/designA_after_scaled.json bash $0" >&2
    exit 1
fi
if [[ ! -f "${JSON}" ]]; then
    echo "ERROR: JSON not found: ${JSON}" >&2
    exit 1
fi

# ── vessel: 'json' (extract from the design SDF, default), a boundary stem
#    (data/boundries/<stem>_vessel.kisslinger), or an explicit .kisslinger path ───
VESSEL="${VESSEL:-json}"
if [[ "${VESSEL}" == "json" ]]; then
    VESSEL_FILE="json"                    # run_workflow.sh extracts it from the design SDF
    VESSEL_TAG=""                         # default vessel → no suffix
    VESSEL_DESC="json (extracted from design SDF)"
elif [[ -f "${VESSEL}" ]]; then
    VESSEL_FILE="${VESSEL}"
    _vt="$(basename "${VESSEL%.*}")"      # strip dir + extension
    VESSEL_TAG="_${_vt%_vessel}"          # drop a redundant trailing _vessel
    VESSEL_DESC="${VESSEL_FILE}"
else
    VESSEL_FILE="${DATA_DIR}/boundries/${VESSEL}_vessel.kisslinger"
    VESSEL_TAG="_${VESSEL}"
    VESSEL_DESC="${VESSEL_FILE}"
    if [[ ! -f "${VESSEL_FILE}" ]]; then
        echo "ERROR: vessel file not found: ${VESSEL_FILE}" >&2
        echo "  (set VESSEL to 'json', a boundary stem under ${DATA_DIR}/boundries/, or a .kisslinger path)" >&2
        exit 1
    fi
fi

# ── Slurm-level knobs (also forwarded to run_workflow.sh via the inherited env) ──
KPROCS="${KPROCS:-4}"            # HINT MPI ranks  = Slurm --ntasks
TIME="${TIME:-06:00:00}"
MEM="${MEM:-32G}"

# ── run dir: config tag auto-derived from the JSON's parent folder + vessel ──────
CONFIG_TAG="$(basename "$(dirname "${JSON}")")"
HINT_RUN_DIR="runs/hint/${CONFIG_TAG}${VESSEL_TAG}"
RUN_DIR="${REPO_ROOT}/${HINT_RUN_DIR}"
RUN_LOG_DIR="${RUN_DIR}/logs"
mkdir -p "${RUN_LOG_DIR}"

# keep a copy of the design JSON at the run-folder root (provenance)
cp -f "${JSON}" "${RUN_DIR}/$(basename "${JSON}")"

echo "═══════════════════════════════════════════════════════════════"
echo " HINT free-boundary pipeline launcher"
echo "═══════════════════════════════════════════════════════════════"
echo " Date    : $(date)"
echo " JSON    : ${JSON}"
echo " Config  : ${CONFIG_TAG}"
echo " Vessel  : ${VESSEL_DESC}"
echo " Run dir : ${HINT_RUN_DIR}"
echo " MPI     : KPROCS=${KPROCS} (Slurm --ntasks)"
echo " Slurm   : time=${TIME} mem=${MEM}"
echo "═══════════════════════════════════════════════════════════════"
echo ""

# ── submit: one MPI job running the self-contained run_workflow.sh ───────────────
# sbatch inherits this shell's environment (default --export=ALL), so any extra
# pipeline knobs (MTOR, NR, BETA, …) set on the command line reach run_workflow.sh.
JID=$(sbatch --parsable \
    --job-name=hint_${CONFIG_TAG} \
    --output=${RUN_LOG_DIR}/hint_%j.out \
    --error=${RUN_LOG_DIR}/hint_%j.err \
    --chdir=${REPO_ROOT} \
    --partition=compute \
    --nodes=1 \
    --ntasks=${KPROCS} \
    --cpus-per-task=1 \
    --mem=${MEM} \
    --time=${TIME} \
    --export=ALL,JSON=${JSON},TAG=${CONFIG_TAG},RUN=${RUN_DIR},KPROCS=${KPROCS},VESSEL_FILE=${VESSEL_FILE} \
    --wrap="
set -euo pipefail
export PYTHONUNBUFFERED=1
bash ${REPO_ROOT}/workflows/hint/run_workflow.sh
")
[ -z "${JID}" ] && { echo "ERROR: hint submit failed"; exit 1; }
echo "submitted hint job: ${JID}"
echo ""
echo "Monitor : squeue -u \$USER"
echo "Logs    : ${RUN_LOG_DIR}/hint_${JID}.out"
echo "Output  : ${RUN_DIR}/eq_${CONFIG_TAG}.nc"
echo "Plots   : ${RUN_DIR}/hint_3x3_*.png + hint_poincare_3x3.png  (step [7/7]; PLOT=0 to skip)"
