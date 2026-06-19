#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# emc3_lite.sh — submit the full EMC3-Lite pipeline + plots for one design.
#
# Pipeline (all into ONE run dir, derived from the JSON folder + vessel):
#   1. compute   — field-file generation + basemesh + 3D mesh + Lc + heat-flux
#   2. lc 3×3    — connection-length grid plot (9 phi slices)
#   3. heatflux  — 2-D map + toroidal/poloidal profile
#   4. mesh 3×3  — flux-tube mesh visualisation (9 phi slices)
#
# Jobs 2-4 are chained on `--dependency=afterok:<compute>` (+ --kill-on-invalid-dep
# so they are cancelled, not parked, if compute fails).
#
# Usage (from repo root) — JSON is REQUIRED, no default:
#   JSON=/data/common/raffael.wendlinger/data/orginal_designA_scaled/designA_after_scaled.json \
#       bash workflows/emc3_lite/emc3_lite.sh
#
# Common overrides:
#   VESSEL=origami        # boundary stem → data/boundries/<VESSEL>_vessel.kisslinger
#                         # (default: extended); may also be an explicit .kisslinger path
#   NR=128 NZ=128 NF=64   # field-grid resolution (finer = resolves thin flux regions)
#   NR_RF=3               # number of basemesh flux surfaces
#   NPHI=9                # phi slices in the 3×3 Lc / mesh plots
#   HF_DOWNSAMPLE=5       # heat-flux 2-D downsampling factor
#   STEPS="lc mesh"       # subset of the plot steps (default: lc heatflux mesh)
#
# The run dir is runs/emc3_lite/<json_folder>_<vessel>, e.g. for the JSON above with
# VESSEL=extended → runs/emc3_lite/orginal_designA_scaled_extended.
# ══════════════════════════════════════════════════════════════════════════════

set -euo pipefail
cd /data/common/raffael.wendlinger/simflare

REPO_ROOT="/data/common/raffael.wendlinger/simflare"
DATA_DIR="/data/common/raffael.wendlinger/data"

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
    VESSEL_ARG="json"                     # the driver extracts it from the design SDF
    VESSEL_TAG=""                         # default vessel → no suffix (flare convention)
    VESSEL_DESC="json (extracted from design SDF)"
elif [[ -f "${VESSEL}" ]]; then
    VESSEL_ARG="${VESSEL}"
    _vt="$(basename "${VESSEL%.*}")"      # strip dir + extension
    VESSEL_TAG="_${_vt%_vessel}"          # drop a redundant trailing _vessel
    VESSEL_DESC="${VESSEL_ARG}"
else
    VESSEL_ARG="${DATA_DIR}/boundries/${VESSEL}_vessel.kisslinger"
    VESSEL_TAG="_${VESSEL}"
    VESSEL_DESC="${VESSEL_ARG}"
    if [[ ! -f "${VESSEL_ARG}" ]]; then
        echo "ERROR: vessel file not found: ${VESSEL_ARG}" >&2
        echo "  (set VESSEL to 'json', a boundary stem under ${DATA_DIR}/boundries/, or a .kisslinger path)" >&2
        exit 1
    fi
fi

# ── overridable parameters (flare-style env vars with defaults) ──────────────────
NR="${NR:-128}"                 # radial field-grid points
NZ="${NZ:-128}"                 # vertical field-grid points
NF="${NF:-64}"                  # toroidal planes per field period
NR_RF="${NR_RF:-3}"             # basemesh flux surfaces
NPHI="${NPHI:-9}"               # phi slices for the 3×3 Lc / mesh plots
HF_DOWNSAMPLE="${HF_DOWNSAMPLE:-5}"
STEPS="${STEPS:-lc heatflux mesh}"

# ── run dir: config tag auto-derived from the JSON's parent folder + vessel ──────
CONFIG_TAG="$(basename "$(dirname "${JSON}")")"
EMC3_RUN_DIR="runs/emc3_lite/${CONFIG_TAG}${VESSEL_TAG}"
RUN_DIR="${REPO_ROOT}/${EMC3_RUN_DIR}"
RUN_LOG_DIR="${RUN_DIR}/logs"
mkdir -p "${RUN_LOG_DIR}"

# keep a copy of the design JSON at the run-folder root (provenance)
cp -f "${JSON}" "${RUN_DIR}/$(basename "${JSON}")"

echo "═══════════════════════════════════════════════════════════════"
echo " EMC3-Lite full-pipeline launcher"
echo "═══════════════════════════════════════════════════════════════"
echo " Date    : $(date)"
echo " JSON    : ${JSON}"
echo " Config  : ${CONFIG_TAG}"
echo " Vessel  : ${VESSEL_DESC}"
echo " Run dir : ${EMC3_RUN_DIR}"
echo " Field   : NR=${NR} NZ=${NZ} NF=${NF}  NR_RF=${NR_RF}"
echo " Plots   : NPHI=${NPHI}  steps='${STEPS}'"
echo "═══════════════════════════════════════════════════════════════"
echo ""

# ── job 1: compute ────────────────────────────────────────────────────────────
COMPUTE_JID=$(sbatch --parsable \
    --job-name=emc3l_compute \
    --output=${RUN_LOG_DIR}/01_compute_%j.out \
    --error=${RUN_LOG_DIR}/01_compute_%j.err \
    --chdir=${REPO_ROOT} \
    --partition=compute \
    --ntasks=1 \
    --time=02:00:00 \
    --wrap="
source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate /data/common/raffael.wendlinger/envs/emsimflare
export PYTHONUNBUFFERED=1
python workflows/emc3_lite/emc3_lite_designA_test.py \
    --json             '${JSON}' \
    --vessel           '${VESSEL_ARG}' \
    --run-dir          '${EMC3_RUN_DIR}' \
    --n-flux-surfaces  ${NR_RF} \
    --nr               ${NR} \
    --nz               ${NZ} \
    --nf               ${NF}
")
[ -z "${COMPUTE_JID}" ] && { echo "ERROR: compute submit failed"; exit 1; }
echo "1) compute   : ${COMPUTE_JID}"

# ── job 2: Lc 3×3 plot ────────────────────────────────────────────────────────
if [[ " ${STEPS} " == *" lc "* ]]; then
LC_JID=$(sbatch --parsable \
    --dependency=afterok:${COMPUTE_JID} \
    --kill-on-invalid-dep=yes \
    --job-name=emc3l_lc3x3 \
    --output=${RUN_LOG_DIR}/02_lc3x3_%j.out \
    --error=${RUN_LOG_DIR}/02_lc3x3_%j.err \
    --chdir=${REPO_ROOT} \
    --partition=compute \
    --ntasks=1 \
    --time=00:45:00 \
    --wrap="
source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate /data/common/raffael.wendlinger/envs/emsimflare
export PYTHONUNBUFFERED=1
python workflows/emc3_lite/emc3_lite_lc_3x3.py \
    --json    '${JSON}' \
    --run-dir '${EMC3_RUN_DIR}' \
    --n-phi   ${NPHI}
")
[ -z "${LC_JID}" ] && { echo "ERROR: Lc 3×3 submit failed"; exit 1; }
echo "2) Lc 3×3    : ${LC_JID}  (afterok:${COMPUTE_JID})"
fi

# ── job 3: heat-flux single plot ──────────────────────────────────────────────
if [[ " ${STEPS} " == *" heatflux "* ]]; then
HF_JID=$(sbatch --parsable \
    --dependency=afterok:${COMPUTE_JID} \
    --kill-on-invalid-dep=yes \
    --job-name=emc3l_hf \
    --output=${RUN_LOG_DIR}/03_heatflux_%j.out \
    --error=${RUN_LOG_DIR}/03_heatflux_%j.err \
    --chdir=${REPO_ROOT} \
    --partition=compute \
    --ntasks=1 \
    --time=00:45:00 \
    --wrap="
source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate /data/common/raffael.wendlinger/envs/emsimflare
export PYTHONUNBUFFERED=1
python workflows/emc3_lite/emc3_lite_plot_heatflux.py \
    --run-dir   '${EMC3_RUN_DIR}' \
    --downsample ${HF_DOWNSAMPLE}
")
[ -z "${HF_JID}" ] && { echo "ERROR: heat-flux submit failed"; exit 1; }
echo "3) heat-flux : ${HF_JID}  (afterok:${COMPUTE_JID})"
fi

# ── job 4: mesh 3×3 plot ──────────────────────────────────────────────────────
if [[ " ${STEPS} " == *" mesh "* ]]; then
MESH_JID=$(sbatch --parsable \
    --dependency=afterok:${COMPUTE_JID} \
    --kill-on-invalid-dep=yes \
    --job-name=emc3l_mesh3x3 \
    --output=${RUN_LOG_DIR}/04_mesh3x3_%j.out \
    --error=${RUN_LOG_DIR}/04_mesh3x3_%j.err \
    --chdir=${REPO_ROOT} \
    --partition=compute \
    --ntasks=1 \
    --time=00:15:00 \
    --wrap="
source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate /data/common/raffael.wendlinger/envs/emsimflare
export PYTHONUNBUFFERED=1
python workflows/emc3_lite/emc3_lite_mesh_3x3.py \
    --json    '${JSON}' \
    --run-dir '${EMC3_RUN_DIR}' \
    --n-show  ${NPHI}
")
[ -z "${MESH_JID}" ] && { echo "ERROR: mesh 3×3 submit failed"; exit 1; }
echo "4) mesh 3×3  : ${MESH_JID}  (afterok:${COMPUTE_JID})"
fi

echo ""
echo "Monitor : squeue -u \$USER"
echo "Logs    : ${RUN_LOG_DIR}/"
echo "Outputs : ${RUN_DIR}/OUTPUT/"
