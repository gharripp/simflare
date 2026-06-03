#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# firefly_analysis.sh — submit the full FIREFLY analysis bundle for one design.
#
# Pipeline (all into ONE run dir named after the design's folder):
#   0. ffa_mmesh   build the shared mesh (mmesh.nc + pfc.nc) + 3×3 plot  (serial)
#   1. ffa_lc      connection-length reconstruction        (depends on mmesh)
#   2. ffa_strike  strike-point density                    (depends on mmesh)
#   3. ffa_heat    heat-load proxy                          (depends on mmesh)
#
# Usage (from repo root) — JSON is REQUIRED, no default:
#   JSON=/data/common/raffael.wendlinger/data/star_flake/star_flake.json \
#       bash workflows/firefly_analysis/sbatch/firefly_analysis.sh
#
# Common overrides (plain env vars):
#   VESSEL=extended            # named boundary file (else: json = design SDF)
#   NT=36 NP=180 DR=0.005      # flux-tube mesh resolution
#   STEPS="mmesh lc"           # run only a subset (default: all four)
#   PHI_REF=45                 # toroidal angle for the inner boundary [deg]
#   INNER_OFFSET=0.003         # p1 distance INSIDE the JSON LCFS [m] (negative = SOL)
#   INNER_DELTA=0.003          # radial gap p1→p2 [m]
# ══════════════════════════════════════════════════════════════════════════════

set -euo pipefail
cd /data/common/raffael.wendlinger/simflare

if [[ -z "${JSON:-}" ]]; then
    echo "ERROR: JSON must be set (path to the design JSON)." >&2
    echo "  e.g. JSON=/data/.../star_flake/star_flake.json bash $0" >&2
    exit 1
fi
if [[ ! -f "${JSON}" ]]; then
    echo "ERROR: JSON not found: ${JSON}" >&2
    exit 1
fi

# defaults + export so the child sbatch jobs inherit them
export JSON
export VESSEL="${VESSEL:-json}"
export NR="${NR:-128}" NZ="${NZ:-128}" NPHI="${NPHI:-64}"
export NT="${NT:-36}" NP="${NP:-180}" DR="${DR:-0.005}"
export PHI_REF="${PHI_REF:-0.0}" INNER_OFFSET="${INNER_OFFSET:-0.003}" INNER_DELTA="${INNER_DELTA:-0.003}"
STEPS="${STEPS:-mmesh lc strike heat}"

CONFIG_TAG=$(basename "$(dirname "${JSON}")")
RUNS_BASE="/data/common/raffael.wendlinger/simflare/runs/firefly_analysis"
RUN_DIR="${RUNS_BASE}/${CONFIG_TAG}"
LOG_DIR="${RUN_DIR}/logs"
export OUTDIR="${RUN_DIR}"
mkdir -p "${RUN_DIR}" "${LOG_DIR}"

# keep a copy of the design JSON at the run-folder root (provenance)
cp -f "${JSON}" "${RUN_DIR}/$(basename "${JSON}")"

SB="workflows/firefly_analysis/sbatch"

echo "=== Submitting firefly_analysis bundle ==="
echo "  JSON:    ${JSON}"
echo "  Config:  ${CONFIG_TAG}"
echo "  Vessel:  ${VESSEL}"
echo "  mgrid:   ${NR}x${NZ}x${NPHI}   mesh: nt=${NT} np=${NP} dr=${DR}"
echo "  Steps:   ${STEPS}"
echo "  Run dir: ${RUN_DIR}"
echo ""

# ── 0. mmesh (shared mesh build) ─────────────────────────────────────────────
MMESH_JOB=""
if [[ " ${STEPS} " == *" mmesh "* ]]; then
    MMESH_JOB=$(sbatch --parsable \
        --output="${LOG_DIR}/slurm_mmesh_%j.out" \
        --error="${LOG_DIR}/slurm_mmesh_%j.err" \
        "${SB}/ffa_mmesh.sbatch")
    echo "  [0] mmesh        job ${MMESH_JOB}"
fi

# ── 1-3. analysis jobs (depend on mmesh when it was submitted) ───────────────
submit_dep() {   # $1 = step tag, $2 = sbatch file
    local tag="$1" file="$2" dep="" jid
    [[ -n "${MMESH_JOB}" ]] && dep="--dependency=afterok:${MMESH_JOB}"
    jid=$(sbatch --parsable ${dep} \
        --output="${LOG_DIR}/slurm_${tag}_%j.out" \
        --error="${LOG_DIR}/slurm_${tag}_%j.err" \
        "${file}")
    echo "  [+] ${tag}    job ${jid}${MMESH_JOB:+  (after ${MMESH_JOB})}"
}

[[ " ${STEPS} " == *" lc "*     ]] && submit_dep lc     "${SB}/ffa_lc.sbatch"
[[ " ${STEPS} " == *" strike "* ]] && submit_dep strike "${SB}/ffa_strike.sbatch"
[[ " ${STEPS} " == *" heat "*   ]] && submit_dep heat   "${SB}/ffa_heat.sbatch"

echo ""
echo "Outputs will land in: ${RUN_DIR}/"
echo "  mmesh_3x3.png  mmesh.nc  pfc.nc  mmesh.ctr  model/"
echo "  connection_length/connection_length.png"
echo "  strike_points/strike_point_density.{nc,png}"
echo "  heat_load/heat_load_proxy.nc"
echo "Monitor: squeue -u \$USER"
