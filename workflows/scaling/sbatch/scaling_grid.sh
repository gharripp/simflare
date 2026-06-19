#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# scaling_grid.sh — submit the full reactor scaling grid.
#
#   1. One scaling_point.sbatch job per grid node (size L, field B0, power, H)
#   2. A plot job (scaling_results.csv → PNGs) that runs after all nodes succeed
#
# Usage (from repo root):
#   bash workflows/scaling/sbatch/scaling_grid.sh                 # full grid
#   SMOKE=1 bash workflows/scaling/sbatch/scaling_grid.sh         # 1 fast debug node
#
# Grid nodes are defined in the GRID array below as:
#   "TAG  SCALE  B0[T]  P_MW  H  IOTA"
# L is the geometric scale of the base design (base R≈0.5 m → R≈0.5·L; A≈6.67 fixed).
# ══════════════════════════════════════════════════════════════════════════════

set -euo pipefail
cd /data/common/raffael.wendlinger/simflare

REPO_ROOT="/data/common/raffael.wendlinger/simflare"
RUNS_BASE="${REPO_ROOT}/runs/scaling"
RUN_ID="grid_$(date +%Y%m%d_%H%M%S)"
OUTDIR="${RUNS_BASE}/${RUN_ID}"
mkdir -p "${OUTDIR}"

BASE_JSON="${BASE_JSON:-/data/common/raffael.wendlinger/data/orginal_designA_scaled/designA_after_scaled.json}"

# ── grid definition ──────────────────────────────────────────────────────────
# Anchors chosen to bracket experiment → reactor scale. Base R≈0.5 m, so:
#   AUG-like  R≈1.65 → L≈3.3 ;  ITER-like R≈6.2 → L≈12.4 ;  Helios R≈8 → L≈16.
# Field set directly via B0. H=1.0 baseline; Helios point uses H=1.4 (W7-X-achieved).
# Stage-1 scale-invariance check: same B0 & H across an L sweep at low fixed power
# should give near-constant stability (it isolates the L knob at ~fixed beta).
# Grid row format: "TAG  L  B0[T]  P_MW  H  IOTA  BETA_OVR"
# BETA_OVR (last column): if "-", VMEC uses the self-consistent 0D-physics beta;
# otherwise that beta [%] is forced into VMEC (used for the scale-invariance sweep
# and the Helios-style hard cap; the 0D physics is still computed and recorded).
if [[ "${SMOKE:-0}" == "1" ]]; then
    GRID=(
        "smoke_base   1.0   0.0875   10   1.0   0.46   0.01"
    )
    EXTRA_ARGS="--debug-grid"
    TIME="01:00:00"
else
    GRID=(
        # TAG          L      B0      P_MW  H     IOTA  BETA_OVR
        "base          1.0    0.0875   1     1.0   0.46   -"
        "aug_like      3.3    2.5      20    1.0   0.46   -"
        "iter_like    12.4    5.3      50    1.0   0.46   -"
        "helios_like  16.0    6.0      40    1.4   0.46   2.7"
        # Stage-1 scale-invariance sweep: fixed beta, vary L only -> stability flat.
        "inv_L1        1.0    2.5      20    1.0   0.46   1.0"
        "inv_L3        3.3    2.5      20    1.0   0.46   1.0"
        "inv_L8        8.0    2.5      20    1.0   0.46   1.0"
    )
    EXTRA_ARGS="${EXTRA_ARGS:-}"
    TIME="${TIME:-12:00:00}"
fi

echo "=== Submitting scaling grid (${#GRID[@]} nodes) ==="
echo "  run id : ${RUN_ID}"
echo "  outdir : ${OUTDIR}"
echo "  base   : ${BASE_JSON}"
echo "  extra  : '${EXTRA_ARGS}'"
echo ""

JOB_IDS=()
for node in "${GRID[@]}"; do
    read -r TAG SCALE B0 P_MW HFAC IOTA BETA_OVR <<< "${node}"
    NODE_EXTRA="${EXTRA_ARGS}"
    if [[ "${BETA_OVR}" != "-" ]]; then
        NODE_EXTRA="${NODE_EXTRA} --beta-percent-override ${BETA_OVR}"
    fi
    mkdir -p "${OUTDIR}/${TAG}"
    JID=$(sbatch --parsable \
        --time="${TIME}" \
        --output="${OUTDIR}/${TAG}/slurm_%j.out" \
        --error="${OUTDIR}/${TAG}/slurm_%j.err" \
        --export=ALL,TAG="${TAG}",OUTDIR="${OUTDIR}",BASE_JSON="${BASE_JSON}",SCALE="${SCALE}",B0="${B0}",P_MW="${P_MW}",HFAC="${HFAC}",IOTA="${IOTA}",EXTRA_ARGS="${NODE_EXTRA}" \
        workflows/scaling/sbatch/scaling_point.sbatch)
    JOB_IDS+=("${JID}")
    echo "  node ${TAG}: job ${JID}  (L=${SCALE} B0=${B0} P=${P_MW} H=${HFAC} beta_ovr=${BETA_OVR})"
done

# ── dependent plot job ───────────────────────────────────────────────────────
DEP=$(IFS=:; echo "${JOB_IDS[*]}")
PLOT_JID=$(sbatch --parsable \
    --job-name=scaling_plot \
    --dependency=afterany:${DEP} \
    --chdir="${REPO_ROOT}" \
    --partition=compute --ntasks=1 --time=00:30:00 \
    --output="${OUTDIR}/slurm_plot_%j.out" \
    --error="${OUTDIR}/slurm_plot_%j.err" \
    --wrap="source ${CONDA_INIT:-/data/common/software/install/miniconda3/etc/profile.d/conda.sh}; conda activate /data/common/raffael.wendlinger/envs/simflare; python workflows/scaling/plot_scaling.py --csv ${OUTDIR}/scaling_results.csv")
echo ""
echo "  plot job: ${PLOT_JID}  (afterany: ${DEP})"
echo ""
echo "Output : ${OUTDIR}/"
echo "Results: ${OUTDIR}/scaling_results.csv"
echo "Monitor: squeue -u \$USER"
