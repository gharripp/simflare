#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# mmesh_3x3.sh — submit the full mmesh 3×3 pipeline:
#   1. Array compute job  (9 phi slices in parallel, one task each)
#   2. Plot job           (runs after all array tasks succeed)
#
# Usage (from repo root):
#   bash workflows/heat_flux/sbatch/mmesh_3x3.sh
#
# Override parameters via environment variables:
#   HF_JSON=/data/.../mydesign.json  bash mmesh_3x3.sh
#   HF_VESSEL=extended HF_N_PHI=9   bash mmesh_3x3.sh
# ══════════════════════════════════════════════════════════════════════════════

set -euo pipefail
cd /data/common/raffael.wendlinger/simflare

USER_DATA="/data/common/raffael.wendlinger"

# ── parameters — override any via HF_* env vars ──────────────────────────────
export HF_JSON="${HF_JSON:-${USER_DATA}/data/orginal_designs/designA_after_scaled.json}"
export HF_VESSEL="${HF_VESSEL:-extended}"
export HF_MMESH="${HF_MMESH:-${USER_DATA}/simflare/runs/heat_flux/orginal_designs/mmesh.nc}"
export HF_N_PHI="${HF_N_PHI:-9}"

CONFIG_TAG=$(basename "$(dirname "${HF_JSON}")")
ARRAY_SPEC="0-$((HF_N_PHI - 1))"
RUNS_BASE="${USER_DATA}/simflare/runs/heat_flux"

echo "=== Submitting mmesh 3×3 pipeline ==="
echo "  JSON:    ${HF_JSON}"
echo "  Config:  ${CONFIG_TAG}"
echo "  mmesh:   ${HF_MMESH}"
echo "  vessel:  ${HF_VESSEL}"
echo "  n_phi:   ${HF_N_PHI}  (array=${ARRAY_SPEC})"
echo ""

# ── stage 1: submit compute array ────────────────────────────────────────────
COMPUTE_JOB=$(sbatch --parsable \
    --array="${ARRAY_SPEC}" \
    --output="${RUNS_BASE}/mmesh_3x3_%A/slurm_%A_%a.out" \
    --error="${RUNS_BASE}/mmesh_3x3_%A/slurm_%A_%a.err" \
    workflows/heat_flux/sbatch/mmesh_3x3_compute.sbatch)
echo "  Compute job submitted: ${COMPUTE_JOB}  (${HF_N_PHI} tasks)"

export HF_COMPUTE_JOB_ID="${COMPUTE_JOB}"
export HF_OUTDIR="${RUNS_BASE}/mmesh_3x3_${CONFIG_TAG}_${COMPUTE_JOB}"
export HF_TITLE="Magnetic mesh cross-sections — ${CONFIG_TAG}"

# ── stage 2: submit plot job (depends on all compute tasks) ──────────────────
PLOT_JOB=$(sbatch --parsable \
    --dependency=afterok:${COMPUTE_JOB} \
    --output="${HF_OUTDIR}/slurm_plot_%j.out" \
    --error="${HF_OUTDIR}/slurm_plot_%j.err" \
    workflows/heat_flux/sbatch/mmesh_3x3_plot.sbatch)
echo "  Plot job submitted:    ${PLOT_JOB}  (depends on ${COMPUTE_JOB})"
echo ""
echo "Output: ${HF_OUTDIR}/mmesh_3x3.png"
echo "Monitor: squeue -u \$USER"
