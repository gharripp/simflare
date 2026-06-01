#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# mmesh_3x3_plot — assemble 3×3 mmesh figure from pre-computed phi slices.
#
# Submitted automatically by mmesh_3x3.sh with --dependency=afterok:<compute_id>
# ══════════════════════════════════════════════════════════════════════════════

#SBATCH --job-name=mmesh_3x3_plot
#SBATCH --chdir=/data/common/raffael.wendlinger/simflare
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00

# ── USER CONFIGURATION ────────────────────────────────────────────────────────
USER_DATA="/data/common/raffael.wendlinger"
ENV_PATH="${USER_DATA}/envs/simflare"
HF_N_PHI="${HF_N_PHI:-9}"
HF_JSON="${HF_JSON:-${USER_DATA}/data/orginal_designs/designA_after_scaled.json}"
CONFIG_TAG=$(basename "$(dirname "${HF_JSON}")")
HF_OUTDIR="${HF_OUTDIR:-${USER_DATA}/simflare/runs/heat_flux/mmesh_3x3_${CONFIG_TAG}_${HF_COMPUTE_JOB_ID}}"
HF_TITLE="${HF_TITLE:-Magnetic mesh cross-sections — ${CONFIG_TAG}}"

# ── environment ───────────────────────────────────────────────────────────────
source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_PATH}"

export PYTHONUNBUFFERED=1

echo "Job ${SLURM_JOB_ID}  on $(hostname)  at $(date)"
echo "outdir: ${HF_OUTDIR}"
echo ""

# ── plot ──────────────────────────────────────────────────────────────────────
python workflows/heat_flux/mmesh_3x3_plot.py \
    --outdir "${HF_OUTDIR}" \
    --n_phi  "${HF_N_PHI}"  \
    --title  "${HF_TITLE}"

status=$?
echo ""
echo "Done at $(date)  exit=${status}"
exit ${status}
