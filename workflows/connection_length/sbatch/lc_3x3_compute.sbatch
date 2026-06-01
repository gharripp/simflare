#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# lc_3x3_compute — SLURM array: one phi slice per task (9 tasks for a 3×3 grid)
#
# Submit via lc_3x3.sh (chains compute → plot automatically).
# Direct submit:
#   sbatch workflows/connection_length/sbatch/lc_3x3_compute.sbatch
#
# Override any parameter by exporting LC_* variables before submitting:
#   LC_JSON=/data/.../mydesign.json  sbatch lc_3x3_compute.sbatch
# ══════════════════════════════════════════════════════════════════════════════

# ── SLURM directives ──────────────────────────────────────────────────────────
# NOTE: --output/--error are set dynamically by lc_3x3.sh so the config name
# appears in the path. When submitting directly, logs go to a fallback location.
#SBATCH --job-name=lc_3x3_compute
#SBATCH --output=/data/common/raffael.wendlinger/simflare/runs/connection_length/lc_3x3_%A/slurm_%A_%a.out
#SBATCH --error=/data/common/raffael.wendlinger/simflare/runs/connection_length/lc_3x3_%A/slurm_%A_%a.err
#SBATCH --chdir=/data/common/raffael.wendlinger/simflare
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --array=0-8
#SBATCH --time=12:00:00

# ── USER CONFIGURATION — override via lc_3x3.sh or export before sbatch ──────
USER_DATA="/data/common/raffael.wendlinger"
ENV_PATH="${USER_DATA}/envs/simflare"
JSON_PATH="${LC_JSON:-${USER_DATA}/data/star_flake/star_flake.json}"
VESSEL="${LC_VESSEL:-even_bigger_torus}"
N_PHI="${LC_N_PHI:-9}"
NR="${LC_NR:-128}"
NZ="${LC_NZ:-128}"
NPHI="${LC_NPHI:-64}"
RES="${LC_RES:-256}"
MAXLEN="${LC_MAXLEN:-50}"
# Derive config tag from the JSON parent folder name (e.g. "star_flake")
CONFIG_TAG=$(basename "$(dirname "${JSON_PATH}")")
OUTDIR="${LC_OUTDIR:-${USER_DATA}/simflare/runs/connection_length/lc_3x3_${CONFIG_TAG}_${SLURM_ARRAY_JOB_ID}}"

mkdir -p "${OUTDIR}/phi_data"

# ── environment ───────────────────────────────────────────────────────────────
source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_PATH}"

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}

echo "Job ${SLURM_JOB_ID}  task ${SLURM_ARRAY_TASK_ID}  on $(hostname)  at $(date)"
echo "Python:  $(which python)"
echo "JSON:    ${JSON_PATH}"
echo "Vessel:  ${VESSEL}"
echo "phi_idx: ${SLURM_ARRAY_TASK_ID} / ${N_PHI}"
echo "outdir:  ${OUTDIR}"
echo ""

# ── compute ───────────────────────────────────────────────────────────────────
python workflows/connection_length/connection_length_grid_compute.py \
    --json    "${JSON_PATH}"            \
    --phi_idx "${SLURM_ARRAY_TASK_ID}" \
    --n_phi   "${N_PHI}"               \
    --vessel  "${VESSEL}"              \
    --res     "${RES}"                 \
    --maxlen  "${MAXLEN}"              \
    --nr      "${NR}"                  \
    --nz      "${NZ}"                  \
    --nphi    "${NPHI}"                \
    --outdir  "${OUTDIR}"              \
    --no_skip

status=$?
echo ""
echo "Done at $(date)  exit=${status}"
exit ${status}
