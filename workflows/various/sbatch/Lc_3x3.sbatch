#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# Lc_3x3.sbatch — single entry-point for the two-phase connection-length pipeline
#
# Edit the USER CONFIGURATION block below (once), then run:
#
#   bash   scripts/sbatch/Lc_3x3.sbatch          # from the login node
#   sbatch scripts/sbatch/Lc_3x3.sbatch          # as a tiny launcher job
#
# Both routes submit the compute array and chain the plot job automatically.
# ══════════════════════════════════════════════════════════════════════════════

#SBATCH --job-name=Lc_3x3_launch
# Launcher's own log (only used when submitted via `sbatch`, not `bash`). The compute
# and plot jobs log into a shared per-run dir under output/connection_length_grid/,
# named by the compute job ID (passed via --output below).
#SBATCH --output=/data/common/raffael.wendlinger/simflare/output/connection_length_grid/_launch/Lc_3x3_launch_%j.out
#SBATCH --error=/data/common/raffael.wendlinger/simflare/output/connection_length_grid/_launch/Lc_3x3_launch_%j.err
#SBATCH --chdir=/data/common/raffael.wendlinger/simflare
#SBATCH --partition=compute
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=64GB

# ══════════════════════════════════════════════════════════════════════════════
# USER CONFIGURATION — edit here only, propagates to both sub-jobs
# ══════════════════════════════════════════════════════════════════════════════
export LC_MODE="single"     # "single" → LC_JSON  │  "dataset" → LC_DATASET

export LC_JSON="/data/common/raffael.wendlinger/data/jellyfish/singular.json"
#export LC_JSON="/data/common/raffael.wendlinger/data/star_flake/star_flake.json"
export LC_DATASET="/data/common/raffael.wendlinger/data/archive_may13/all_in_one_array/output"

# dataset mode: total number of config folders in LC_DATASET (update if it changes)
N_CONFIGS=1093

export LC_N_PHI=9
export LC_NR=512
export LC_NZ=512
export LC_NPHI=256
export LC_RES=2048
export LC_MAXLEN=50
export LC_VESSEL="json"
# ══════════════════════════════════════════════════════════════════════════════

# ── resolve array bounds ──────────────────────────────────────────────────────
if [ "${LC_MODE}" = "single" ]; then
    ARRAY_SPEC="0-$((LC_N_PHI - 1))"
elif [ "${LC_MODE}" = "dataset" ]; then
    ARRAY_SPEC="0-$((N_CONFIGS * LC_N_PHI - 1))"
else
    echo "ERROR: unknown LC_MODE='${LC_MODE}' — set to 'single' or 'dataset'"
    exit 1
fi

# resolve sbatch script directory (works both run directly and via sbatch)
if [ -n "${SLURM_JOB_ID}" ]; then
    SBATCH_DIR="scripts/sbatch"           # chdir already set to repo root
else
    SBATCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi

echo "=== Lc_3x3 launcher ==="
echo "Date    : $(date)"
echo "Mode    : ${LC_MODE}"
echo "Array   : ${ARRAY_SPEC}"
echo "Vessel  : ${LC_VESSEL}   maxlen=${LC_MAXLEN} m"
echo ""

# Per-run log dir under the grid output base; %A resolves to the compute array job ID.
RUN_LOG_BASE="/data/common/raffael.wendlinger/simflare/output/connection_length_grid"

# ── submit compute array ──────────────────────────────────────────────────────
COMPUTE_JID=$(sbatch --parsable \
    --array="${ARRAY_SPEC}" \
    --export=ALL \
    --output="${RUN_LOG_BASE}/lc_3x3_%A/slurm_%A_%a.out" \
    --error="${RUN_LOG_BASE}/lc_3x3_%A/slurm_%A_%a.err" \
    "${SBATCH_DIR}/Lc_array_3x3.sbatch")

if [ $? -ne 0 ] || [ -z "${COMPUTE_JID}" ]; then
    echo "ERROR: compute array submission failed"
    exit 1
fi
echo "Compute job : ${COMPUTE_JID}  (array ${ARRAY_SPEC})"

# ── submit plot job chained on compute ────────────────────────────────────────
PLOT_JID=$(sbatch --parsable \
    --dependency=afterok:${COMPUTE_JID} \
    --export=ALL \
    --output="${RUN_LOG_BASE}/lc_3x3_${COMPUTE_JID}/slurm_plot_%j.out" \
    --error="${RUN_LOG_BASE}/lc_3x3_${COMPUTE_JID}/slurm_plot_%j.err" \
    "${SBATCH_DIR}/Lc_plot_3x3.sbatch")

if [ $? -ne 0 ] || [ -z "${PLOT_JID}" ]; then
    echo "ERROR: plot job submission failed"
    exit 1
fi
echo "Plot job    : ${PLOT_JID}  (waits for ${COMPUTE_JID})"
echo ""
echo "Monitor : squeue -u \$USER"
echo "Logs    : output/connection_length_grid/lc_3x3_${COMPUTE_JID}/  (compute + plot)"
