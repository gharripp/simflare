#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# emc3_lite.sh — single entry-point for the full EMC3-Lite pipeline + plots.
#
# Runs four SLURM jobs end-to-end:
#   1. compute   — field-file generation + basemesh + 3D mesh + Lc + heat-flux
#   2. lc 3×3    — connection-length grid plot (9 phi slices)
#   3. heat-flux — 2-D map + toroidal/poloidal profile
#   4. mesh 3×3  — flux-tube mesh visualisation (9 phi slices)
#
# Jobs 2-4 are chained on `--dependency=afterok:<compute>` so they only run
# if the compute step completed without internal errors (the test script
# checks that GRID_3D.txt, PLATES_MAG, Reference_Mesh and LC.txt all exist
# before returning 0).
#
# Usage (from the repo root on the login node):
#
#   bash   workflows/emc3_lite/emc3_lite.sh        # direct submit
#   sbatch workflows/emc3_lite/emc3_lite.sh        # tiny launcher job
#
# Edit the USER CONFIGURATION block below, then run.
# ══════════════════════════════════════════════════════════════════════════════

#SBATCH --job-name=emc3_launch
#SBATCH --output=/data/common/raffael.wendlinger/simflare/runs/emc3_lite/_launch/emc3_launch_%j.out
#SBATCH --error=/data/common/raffael.wendlinger/simflare/runs/emc3_lite/_launch/emc3_launch_%j.err
#SBATCH --chdir=/data/common/raffael.wendlinger/simflare
#SBATCH --partition=compute
#SBATCH --ntasks=1
#SBATCH --time=00:05:00

# ══════════════════════════════════════════════════════════════════════════════
# USER CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════
#EMC3_JSON="/data/common/raffael.wendlinger/data/star_flake/star_flake.json"
#EMC3_JSON="/data/common/raffael.wendlinger/data/jellyfish/singular.json"
EMC3_JSON="/data/common/raffael.wendlinger/data/orginal_designA_scaled/designA_after_scaled.json"

EMC3_VESSEL="/data/common/raffael.wendlinger/data/boundries/extended_vessel.kisslinger"

# Optional human-readable label for the config part of the run dir. Leave empty to
# derive it from the JSON filename. The vessel name is always appended after it, so
# the run dir is "<config>_<vessel>" (e.g. original_designA_scaled_extended).
EMC3_CONFIG_TAG="original_designA_scaled"

# Run directory — set automatically from config tag + vessel if left empty
EMC3_RUN_DIR=""

# Number of phi slices for the 3×3 Lc / mesh plots
EMC3_N_PHI=9

# Number of flux surfaces in the basemesh (NR_RF).  Higher = more robust wall
# extrapolation, fewer "X-like cross-section" failures, more compute.
#   2 → minimum, works for tight near-circular configs (e.g. designA)
#   3 → default, works for jellyfish and most other configs
#   4-5 → for larger / strongly shaped configs
EMC3_NR_RF=3

# Heat-flux downsampling factor for the 2-D plot (TARGET_PROFILES is ~2 GB)
EMC3_HF_DOWNSAMPLE=5
# ══════════════════════════════════════════════════════════════════════════════

# Resolve repo root (works whether sourced via bash or sbatch)
REPO_ROOT="/data/common/raffael.wendlinger/simflare"

# Derive run dir from config tag + vessel basename if not set, so the same config run
# against different vessels lands in distinct "<config>_<vessel>" folders.
if [ -z "${EMC3_RUN_DIR}" ]; then
    if [ -n "${EMC3_CONFIG_TAG}" ]; then
        _base="${EMC3_CONFIG_TAG}"              # explicit readable label
    else
        _base=$(basename "${EMC3_JSON}" .json)  # fall back to JSON filename
    fi
    _vessel=$(basename "${EMC3_VESSEL}")
    _vessel="${_vessel%.*}"                     # strip extension (.kisslinger, …)
    _vessel="${_vessel%_vessel}"                # drop redundant trailing "_vessel"
    EMC3_RUN_DIR="runs/emc3_lite/${_base}_${_vessel}"
fi

# Per-run log directory (logs stay with the run, not in a global pile)
RUN_LOG_DIR="${REPO_ROOT}/${EMC3_RUN_DIR}/logs"
mkdir -p "${RUN_LOG_DIR}"

echo "═══════════════════════════════════════════════════════════════"
echo " EMC3-Lite full-pipeline launcher"
echo "═══════════════════════════════════════════════════════════════"
echo " Date    : $(date)"
echo " JSON    : ${EMC3_JSON}"
echo " Vessel  : ${EMC3_VESSEL}"
echo " Run dir : ${EMC3_RUN_DIR}"
echo " Logs    : ${RUN_LOG_DIR}"
echo " N phi   : ${EMC3_N_PHI}"
echo "═══════════════════════════════════════════════════════════════"
echo ""

# ── job 1: compute ────────────────────────────────────────────────────────────
COMPUTE_JID=$(sbatch --parsable \
    --job-name=emc3_compute \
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
    --json             '${EMC3_JSON}' \
    --vessel           '${EMC3_VESSEL}' \
    --run-dir          '${EMC3_RUN_DIR}' \
    --n-flux-surfaces  ${EMC3_NR_RF}
")
[ -z "${COMPUTE_JID}" ] && { echo "ERROR: compute submit failed"; exit 1; }
echo "1) compute   : ${COMPUTE_JID}"

# ── job 2: Lc 3×3 plot ────────────────────────────────────────────────────────
LC_JID=$(sbatch --parsable \
    --dependency=afterok:${COMPUTE_JID} \
    --kill-on-invalid-dep=yes \
    --job-name=emc3_lc3x3 \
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
    --json    '${EMC3_JSON}' \
    --run-dir '${EMC3_RUN_DIR}' \
    --n-phi   ${EMC3_N_PHI}
")
[ -z "${LC_JID}" ] && { echo "ERROR: Lc 3×3 submit failed"; exit 1; }
echo "2) Lc 3×3    : ${LC_JID}  (afterok:${COMPUTE_JID})"

# ── job 3: heat-flux single plot ──────────────────────────────────────────────
HF_JID=$(sbatch --parsable \
    --dependency=afterok:${COMPUTE_JID} \
    --kill-on-invalid-dep=yes \
    --job-name=emc3_hf \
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
    --downsample ${EMC3_HF_DOWNSAMPLE}
")
[ -z "${HF_JID}" ] && { echo "ERROR: heat-flux submit failed"; exit 1; }
echo "3) heat-flux : ${HF_JID}  (afterok:${COMPUTE_JID})"

# ── job 4: mesh 3×3 plot ──────────────────────────────────────────────────────
MESH_JID=$(sbatch --parsable \
    --dependency=afterok:${COMPUTE_JID} \
    --kill-on-invalid-dep=yes \
    --job-name=emc3_mesh3x3 \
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
    --json    '${EMC3_JSON}' \
    --run-dir '${EMC3_RUN_DIR}' \
    --n-show  ${EMC3_N_PHI}
")
[ -z "${MESH_JID}" ] && { echo "ERROR: mesh 3×3 submit failed"; exit 1; }
echo "4) mesh 3×3  : ${MESH_JID}  (afterok:${COMPUTE_JID})"

echo ""
echo "Monitor : squeue -u \$USER"
echo "Logs    : ${RUN_LOG_DIR}/"
echo "Outputs : ${REPO_ROOT}/${EMC3_RUN_DIR}/OUTPUT/"
