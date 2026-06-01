#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# connection_length_grid — SLURM array compute job
#
# Each array task runs one phi slice for one config.  After all tasks finish,
# run the plot job (connection_length_grid_plot.sbatch) to assemble the PNGs.
#
# MODE="single"   → one config from JSON_PATH
#                   set --array=0-8  (or 0-N_PHI-1 for custom n_phi)
#
# MODE="dataset"  → full dataset, all configs × all phi slices
#                   set --array=0-TOTAL-1  where TOTAL = N_CONFIGS * N_PHI
#                   (count configs:  ls "${DATASET_DIR}" | wc -l)
#                   array task ID encodes:
#                       config_idx = SLURM_ARRAY_TASK_ID / N_PHI
#                       phi_idx    = SLURM_ARRAY_TASK_ID % N_PHI
# ══════════════════════════════════════════════════════════════════════════════

# ── SLURM directives — adjust --array before submitting ───────────────────────
#SBATCH --job-name=3x3_Lc_compute
# NOTE: --output/--error are overridden by Lc_3x3.sbatch so logs land in the per-run
# dir. This static path is the fallback used only on direct submit.
#SBATCH --output=/data/common/raffael.wendlinger/simflare/output/connection_length_grid/lc_3x3_%A/slurm_%A_%a.out
#SBATCH --error=/data/common/raffael.wendlinger/simflare/output/connection_length_grid/lc_3x3_%A/slurm_%A_%a.err
#SBATCH --chdir=/data/common/raffael.wendlinger/simflare
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --array=0-8          # single: 0-N_PHI-1 │ dataset: 0-(N_CONFIGS*N_PHI-1)
#SBATCH --time=12:00:00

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

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}

echo "Job ${SLURM_JOB_ID}  array task ${SLURM_ARRAY_TASK_ID}  on $(hostname)  at $(date)"
echo "Python: $(which python)"
echo "Mode:   ${MODE}"
echo ""

# ── decode indices and build python call ─────────────────────────────────────
if [ "${MODE}" = "single" ]; then
    PHI_IDX=${SLURM_ARRAY_TASK_ID}
    echo "phi_idx=${PHI_IDX}  (of ${N_PHI})"

    python workflows/connection_length/connection_length_grid_compute.py \
        --json       "${JSON_PATH}"  \
        --phi_idx    "${PHI_IDX}"    \
        --n_phi      "${N_PHI}"      \
        --vessel     "${VESSEL}"     \
        --res        "${RES}"        \
        --maxlen     "${MAXLEN}"     \
        --nr         "${NR}"         \
        --nz         "${NZ}"         \
        --nphi       "${NPHI}"       \
        --no_skip

elif [ "${MODE}" = "dataset" ]; then
    CONFIG_IDX=$((SLURM_ARRAY_TASK_ID / N_PHI))
    PHI_IDX=$((SLURM_ARRAY_TASK_ID % N_PHI))
    echo "config_idx=${CONFIG_IDX}  phi_idx=${PHI_IDX}  (of ${N_PHI})"

    python workflows/connection_length/connection_length_grid_compute.py \
        --dataset    "${DATASET_DIR}" \
        --config_idx "${CONFIG_IDX}"  \
        --phi_idx    "${PHI_IDX}"     \
        --n_phi      "${N_PHI}"       \
        --vessel     "${VESSEL}"      \
        --res        "${RES}"         \
        --maxlen     "${MAXLEN}"      \
        --nr         "${NR}"          \
        --nz         "${NZ}"          \
        --nphi       "${NPHI}"       \
        --no_skip

else
    echo "ERROR: unknown MODE='${MODE}' — set to 'single' or 'dataset'"
    exit 1
fi

status=$?
echo ""
echo "Done at $(date)  exit=${status}"
exit $status
