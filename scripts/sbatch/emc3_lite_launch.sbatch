#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# emc3_lite_launch.sbatch — single entry-point for the EMC3-Lite pipeline.
#
# Submits four chained jobs:
#   1. compute   — field-file generation + basemesh + 3D mesh + Lc + heat-flux
#   2. lc 3×3    — 9 phi slices for connection-length grid plot
#   3. heat-flux — 2-D map + toroidal/poloidal profiles
#   4. mesh 3×3  — 9 phi slices of the flux-tube mesh
#
# Jobs 2-4 are chained on `--dependency=afterok:<compute>` so they start
# automatically as soon as the compute pipeline finishes.
#
# Usage (from the repo root on the login node):
#
#   bash   scripts/sbatch/emc3_lite_launch.sbatch        # direct submit
#   sbatch scripts/sbatch/emc3_lite_launch.sbatch        # tiny launcher job
#
# Edit the USER CONFIGURATION block below, then run.
# ══════════════════════════════════════════════════════════════════════════════

#SBATCH --job-name=emc3_launch
#SBATCH --output=/data/common/raffael.wendlinger/simflare/output/logs/emc3_launch_%j.out
#SBATCH --error=/data/common/raffael.wendlinger/simflare/output/logs/emc3_launch_%j.err
#SBATCH --chdir=/data/common/raffael.wendlinger/simflare
#SBATCH --partition=compute
#SBATCH --ntasks=1
#SBATCH --time=00:05:00

# ══════════════════════════════════════════════════════════════════════════════
# USER CONFIGURATION — edit here only
# ══════════════════════════════════════════════════════════════════════════════
EMC3_JSON="/data/common/raffael.wendlinger/data/jellyfish/singular.json"
#EMC3_JSON="/data/common/raffael.wendlinger/data/orginal_designs/designA_after_scaled.json"

EMC3_VESSEL="/data/common/raffael.wendlinger/data/boundries/extended_vessel.kisslinger"

# Run directory — set automatically from JSON filename if left empty
EMC3_RUN_DIR=""

EMC3_N_PHI=9     # number of phi slices for the 3×3 Lc / mesh plots
# ══════════════════════════════════════════════════════════════════════════════

# Derive run dir from JSON name if not set (new layout: runs/emc3_lite/<name>)
if [ -z "${EMC3_RUN_DIR}" ]; then
    _base=$(basename "${EMC3_JSON}" .json)
    EMC3_RUN_DIR="runs/emc3_lite/${_base}"
fi

LOG_DIR="/data/common/raffael.wendlinger/simflare/output/logs"

echo "=== EMC3-Lite launcher ==="
echo "Date    : $(date)"
echo "JSON    : ${EMC3_JSON}"
echo "Vessel  : ${EMC3_VESSEL}"
echo "Run dir : ${EMC3_RUN_DIR}"
echo "N phi   : ${EMC3_N_PHI}"
echo ""

# ── job 1: compute ────────────────────────────────────────────────────────────
COMPUTE_JID=$(sbatch --parsable \
    --job-name=emc3_compute \
    --output=${LOG_DIR}/emc3_compute_%j.out \
    --error=${LOG_DIR}/emc3_compute_%j.err \
    --chdir=/data/common/raffael.wendlinger/simflare \
    --partition=compute \
    --ntasks=1 \
    --time=02:00:00 \
    --wrap="
source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate /data/common/raffael.wendlinger/envs/emsimflare
export PYTHONUNBUFFERED=1
python scripts/emc3_lite_designA_test.py \
    --json    '${EMC3_JSON}' \
    --vessel  '${EMC3_VESSEL}' \
    --run-dir '${EMC3_RUN_DIR}'
")
[ -z "${COMPUTE_JID}" ] && { echo "ERROR: compute submit failed"; exit 1; }
echo "Compute job   : ${COMPUTE_JID}"

# ── job 2: Lc 3×3 plot ────────────────────────────────────────────────────────
LC_JID=$(sbatch --parsable \
    --dependency=afterok:${COMPUTE_JID} \
    --job-name=emc3_lc3x3 \
    --output=${LOG_DIR}/emc3_lc3x3_%j.out \
    --error=${LOG_DIR}/emc3_lc3x3_%j.err \
    --chdir=/data/common/raffael.wendlinger/simflare \
    --partition=compute \
    --ntasks=1 \
    --time=00:45:00 \
    --wrap="
source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate /data/common/raffael.wendlinger/envs/emsimflare
export PYTHONUNBUFFERED=1
python scripts/emc3_lite_lc_3x3.py \
    --json    '${EMC3_JSON}' \
    --run-dir '${EMC3_RUN_DIR}' \
    --n-phi   ${EMC3_N_PHI}
")
[ -z "${LC_JID}" ] && { echo "ERROR: Lc 3×3 submit failed"; exit 1; }
echo "Lc 3×3 job    : ${LC_JID}  (waits for ${COMPUTE_JID})"

# ── job 3: heat-flux single plot ──────────────────────────────────────────────
HF_JID=$(sbatch --parsable \
    --dependency=afterok:${COMPUTE_JID} \
    --job-name=emc3_hf \
    --output=${LOG_DIR}/emc3_hf_%j.out \
    --error=${LOG_DIR}/emc3_hf_%j.err \
    --chdir=/data/common/raffael.wendlinger/simflare \
    --partition=compute \
    --ntasks=1 \
    --time=00:45:00 \
    --wrap="
source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate /data/common/raffael.wendlinger/envs/emsimflare
export PYTHONUNBUFFERED=1
python scripts/emc3_lite_plot_heatflux.py \
    --run-dir '${EMC3_RUN_DIR}' \
    --downsample 5
")
[ -z "${HF_JID}" ] && { echo "ERROR: heat-flux submit failed"; exit 1; }
echo "Heat-flux job : ${HF_JID}  (waits for ${COMPUTE_JID})"

# ── job 4: mesh 3×3 plot ──────────────────────────────────────────────────────
MESH_JID=$(sbatch --parsable \
    --dependency=afterok:${COMPUTE_JID} \
    --job-name=emc3_mesh3x3 \
    --output=${LOG_DIR}/emc3_mesh3x3_%j.out \
    --error=${LOG_DIR}/emc3_mesh3x3_%j.err \
    --chdir=/data/common/raffael.wendlinger/simflare \
    --partition=compute \
    --ntasks=1 \
    --time=00:15:00 \
    --wrap="
source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate /data/common/raffael.wendlinger/envs/emsimflare
export PYTHONUNBUFFERED=1
python scripts/emc3_lite_mesh_3x3.py \
    --json    '${EMC3_JSON}' \
    --run-dir '${EMC3_RUN_DIR}' \
    --n-show  ${EMC3_N_PHI}
")
[ -z "${MESH_JID}" ] && { echo "ERROR: mesh 3×3 submit failed"; exit 1; }
echo "Mesh 3×3 job  : ${MESH_JID}  (waits for ${COMPUTE_JID})"

echo ""
echo "Monitor : squeue -u \$USER"
echo "Logs    :"
echo "  ${LOG_DIR}/emc3_compute_${COMPUTE_JID}.out"
echo "  ${LOG_DIR}/emc3_lc3x3_${LC_JID}.out"
echo "  ${LOG_DIR}/emc3_hf_${HF_JID}.out"
echo "  ${LOG_DIR}/emc3_mesh3x3_${MESH_JID}.out"
