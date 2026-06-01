#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# mmesh_3x3_compute — SLURM array: one phi slice per task (9 tasks for 3×3)
#
# Submit via mmesh_3x3.sh (chains compute → plot automatically).
# Direct submit:
#   sbatch workflows/heat_flux/sbatch/mmesh_3x3_compute.sbatch
#
# Override any parameter by exporting HF_* variables before submitting:
#   HF_MMESH=/data/.../mmesh.nc  sbatch mmesh_3x3_compute.sbatch
# ══════════════════════════════════════════════════════════════════════════════

#SBATCH --job-name=mmesh_3x3_compute
#SBATCH --output=/data/common/raffael.wendlinger/simflare/runs/heat_flux/mmesh_3x3_%A/slurm_%A_%a.out
#SBATCH --error=/data/common/raffael.wendlinger/simflare/runs/heat_flux/mmesh_3x3_%A/slurm_%A_%a.err
#SBATCH --chdir=/data/common/raffael.wendlinger/simflare
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --array=0-8
#SBATCH --time=01:00:00

# ── USER CONFIGURATION — override via mmesh_3x3.sh or export before sbatch ───
USER_DATA="/data/common/raffael.wendlinger"
ENV_PATH="${USER_DATA}/envs/simflare"
HF_MMESH="${HF_MMESH:-${USER_DATA}/simflare/runs/heat_flux/orginal_designs/mmesh.nc}"
HF_JSON="${HF_JSON:-${USER_DATA}/data/orginal_designs/designA_after_scaled.json}"
HF_VESSEL="${HF_VESSEL:-extended}"
HF_N_PHI="${HF_N_PHI:-9}"
CONFIG_TAG=$(basename "$(dirname "${HF_JSON}")")
HF_OUTDIR="${HF_OUTDIR:-${USER_DATA}/simflare/runs/heat_flux/mmesh_3x3_${CONFIG_TAG}_${SLURM_ARRAY_JOB_ID}}"

mkdir -p "${HF_OUTDIR}/phi_data/phi$(printf '%02d' ${SLURM_ARRAY_TASK_ID})_n${HF_N_PHI}"

# ── environment ───────────────────────────────────────────────────────────────
source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_PATH}"

export PYTHONUNBUFFERED=1

echo "Job ${SLURM_JOB_ID}  task ${SLURM_ARRAY_TASK_ID}  on $(hostname)  at $(date)"
echo "Python:  $(which python)"
echo "mmesh:   ${HF_MMESH}"
echo "JSON:    ${HF_JSON}"
echo "vessel:  ${HF_VESSEL}"
echo "phi_idx: ${SLURM_ARRAY_TASK_ID} / ${HF_N_PHI}"
echo "outdir:  ${HF_OUTDIR}"
echo ""

# ── compute ───────────────────────────────────────────────────────────────────
python workflows/heat_flux/mmesh_phi_slice.py \
    --mmesh   "${HF_MMESH}"               \
    --phi_idx "${SLURM_ARRAY_TASK_ID}"    \
    --n_phi   "${HF_N_PHI}"               \
    --json    "${HF_JSON}"                \
    --vessel  "${HF_VESSEL}"              \
    --outdir  "${HF_OUTDIR}"

status=$?
echo ""
echo "Done at $(date)  exit=${status}"
exit ${status}
