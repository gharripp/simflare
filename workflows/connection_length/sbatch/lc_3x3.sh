#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# lc_3x3.sh — submit the full 3×3 connection-length pipeline:
#   1. Array compute job  (9 phi slices in parallel)
#   2. Plot job           (runs after all array tasks succeed)
#
# Usage (from repo root):
#   bash workflows/connection_length/sbatch/lc_3x3.sh
#
# Override parameters via environment variables:
#   LC_JSON=/data/.../mydesign.json LC_VESSEL=json bash lc_3x3.sh
#   LC_NR=256 LC_NZ=256 bash lc_3x3.sh
# ══════════════════════════════════════════════════════════════════════════════

set -euo pipefail
cd /data/common/raffael.wendlinger/simflare

# ── parameters — override any via LC_* env vars ───────────────────────────────
export LC_JSON="${LC_JSON:-/data/common/raffael.wendlinger/data/star_flake/star_flake.json}"
export LC_VESSEL="${LC_VESSEL:-even_bigger_torus}"
export LC_N_PHI="${LC_N_PHI:-9}"
export LC_NR="${LC_NR:-128}"
export LC_NZ="${LC_NZ:-128}"
export LC_NPHI="${LC_NPHI:-64}"
export LC_RES="${LC_RES:-256}"
export LC_MAXLEN="${LC_MAXLEN:-50}"

echo "=== Submitting 3×3 Lc pipeline ==="
echo "  JSON:    ${LC_JSON}"
echo "  Vessel:  ${LC_VESSEL}"
echo "  mgrid:   ${LC_NR}×${LC_NZ}×${LC_NPHI}"
echo "  res:     ${LC_RES}  maxlen: ${LC_MAXLEN}m  n_phi: ${LC_N_PHI}"
echo ""

COMPUTE_JOB=$(sbatch --parsable \
    workflows/connection_length/sbatch/lc_3x3_compute.sbatch)
echo "  Compute job submitted: ${COMPUTE_JOB}"

export LC_COMPUTE_JOB_ID="${COMPUTE_JOB}"
PLOT_JOB=$(sbatch --parsable \
    --dependency=afterok:${COMPUTE_JOB} \
    workflows/connection_length/sbatch/lc_3x3_plot.sbatch)
echo "  Plot job submitted:    ${PLOT_JOB}  (depends on ${COMPUTE_JOB})"
echo ""
echo "Output: runs/connection_length/lc_3x3_${COMPUTE_JOB}/"
echo "Monitor: squeue -u \$USER"
