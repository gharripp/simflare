#!/bin/bash
# Assemble 3×3 connection-length plots from pre-computed phi-slice data.
# Submit after all Lc_array_3x3.sbatch tasks have finished.
# Use --dependency=afterok:<JOBID> to chain automatically:
#
#   COMPUTE_JOB=$(sbatch --parsable scripts/sbatch/Lc_array_3x3.sbatch)
#   sbatch --dependency=afterok:${COMPUTE_JOB} scripts/sbatch/Lc_plot_3x3.sbatch

#SBATCH --job-name=3x3_Lc_plot
# NOTE: --output/--error are overridden by Lc_3x3.sbatch so logs land in the per-run
# dir alongside the compute logs. This static path is the fallback for direct submit.
#SBATCH --output=/data/common/raffael.wendlinger/simflare/output/connection_length_grid/lc_3x3_%j/slurm_plot_%j.out
#SBATCH --error=/data/common/raffael.wendlinger/simflare/output/connection_length_grid/lc_3x3_%j/slurm_plot_%j.err
#SBATCH --chdir=/data/common/raffael.wendlinger/simflare
#SBATCH --partition=compute
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=02:00:00

# ── USER CONFIGURATION — defaults used when run standalone; overridden by Lc_3x3.sbatch ──
MODE="${LC_MODE:-single}"
JSON_PATH="${LC_JSON:-/data/common/raffael.wendlinger/data/star_flake/star_flake.json}"
DATASET_DIR="${LC_DATASET:-/data/common/raffael.wendlinger/data/archive_may13/all_in_one_array/output}"
N_PHI="${LC_N_PHI:-9}"
NR="${LC_NR:-128}"
NZ="${LC_NZ:-128}"
NPHI="${LC_NPHI:-64}"
RES="${LC_RES:-256}"
MAXLEN="${LC_MAXLEN:-50}"
VESSEL="${LC_VESSEL:-even_bigger_torus}"

# ── environment ───────────────────────────────────────────────────────────────
USER_DATA="/data/common/raffael.wendlinger"
ENV_PATH="${USER_DATA}/envs/simflare"

source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_PATH}"

echo "=== connection_length_grid_plot ==="
echo "Host : $(hostname)"
echo "Date : $(date)"
echo "Mode : ${MODE}"
echo ""

if [ "${MODE}" = "single" ]; then
    python workflows/connection_length/connection_length_grid_plot.py \
        --json    "${JSON_PATH}" \
        --n_phi   "${N_PHI}"     \
        --vessel  "${VESSEL}"    \
        --maxlen  "${MAXLEN}"    \
        --res     "${RES}"       \
        --nr      "${NR}"        \
        --nz      "${NZ}"        \
        --nphi    "${NPHI}"
elif [ "${MODE}" = "dataset" ]; then
    python workflows/connection_length/connection_length_grid_plot.py \
        --dataset "${DATASET_DIR}" \
        --n_phi   "${N_PHI}"       \
        --vessel  "${VESSEL}"      \
        --maxlen  "${MAXLEN}"      \
        --res     "${RES}"         \
        --nr      "${NR}"          \
        --nz      "${NZ}"          \
        --nphi    "${NPHI}"
else
    echo "ERROR: unknown MODE='${MODE}' — set to 'single' or 'dataset'"
    exit 1
fi

status=$?
echo ""
echo "Done at $(date)  exit=${status}"
exit $status
