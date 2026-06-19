#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# scaling_point.sbatch — one node of the reactor scaling grid:
#   scale design → 0D physics → VMEC (fixed-boundary) → Mercier + ballooning → CSV row
#
# Submitted by workflows/scaling/sbatch/scaling_grid.sh, which exports the per-node
# parameters below. The in-file #SBATCH directives are fallbacks for direct
# submission; the launcher overrides --output/--error on the CLI.
# ══════════════════════════════════════════════════════════════════════════════
#SBATCH --job-name=scaling_pt
#SBATCH --output=/data/common/raffael.wendlinger/simflare/runs/scaling/slurm_%j.out
#SBATCH --error=/data/common/raffael.wendlinger/simflare/runs/scaling/slurm_%j.err
#SBATCH --chdir=/data/common/raffael.wendlinger/simflare
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=12:00:00

set -euo pipefail

REPO_ROOT="/data/common/raffael.wendlinger/simflare"
ENV_PATH="/data/common/raffael.wendlinger/envs/simflare"
CONDA_INIT="/data/common/software/install/miniconda3/etc/profile.d/conda.sh"

# ── per-node inputs (exported by the launcher; defaults for direct submission) ──
TAG="${TAG:?TAG must be set}"
OUTDIR="${OUTDIR:?OUTDIR must be set}"
BASE_JSON="${BASE_JSON:-/data/common/raffael.wendlinger/data/orginal_designA_scaled/designA_after_scaled.json}"
SCALE="${SCALE:-1.0}"
B0="${B0:?B0 must be set}"
P_MW="${P_MW:-10.0}"
HFAC="${HFAC:-1.0}"
IOTA="${IOTA:-0.46}"
IMIN="${IMIN:-0.0}"
EXTRA_ARGS="${EXTRA_ARGS:-}"   # e.g. "--debug-grid" or scan-resolution overrides

source "${CONDA_INIT}"
set +u; conda activate "${ENV_PATH}"; set -u
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1

echo "════════════════════════════════════════════════════════════════"
echo "=== scaling point: ${TAG} === $(date)  host $(hostname)"
echo " base=${BASE_JSON}"
echo " L=${SCALE}  B0=${B0} T  P=${P_MW} MW  H=${HFAC}  iota=${IOTA}  imin=${IMIN}"
echo " outdir=${OUTDIR}  extra='${EXTRA_ARGS}'"
echo "════════════════════════════════════════════════════════════════"

python "${REPO_ROOT}/workflows/scaling/run_scaling_point.py" \
    --base-json "${BASE_JSON}" \
    --tag "${TAG}" \
    --outdir "${OUTDIR}" \
    --scale "${SCALE}" \
    --b0 "${B0}" \
    --P-MW "${P_MW}" \
    --H "${HFAC}" \
    --iota "${IOTA}" \
    --imin "${IMIN}" \
    ${EXTRA_ARGS}

status=$?
echo "Job finished with exit code $status  $(date)"
exit $status
