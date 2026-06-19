#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# standard_analysis.sh — run a curated bundle of analyses for one design and
#                        assemble a single combined dashboard you can look at.
#
# This is an ORCHESTRATOR: it submits the existing analysis workflows for the
# design, then submits one lightweight dashboard job (dependency: afterany on all
# of them) that gathers each analysis's key figure into a montage + index.html.
# Each sub-workflow writes to its OWN run dir; the dashboard only aggregates.
#
# Bundles (STEPS), and what each contributes to the dashboard:
#   ballooning  → workflows/ballooning           : lambda_max(s) stability profile
#   flare       → workflows/flare_analysis        : Poincare, X-point manifolds,
#                                                    connection length, strike points,
#                                                    field-line trace
#   firefly     → workflows/firefly_analysis      : heat-load proxy (heat flux)
#
# Usage (from repo root) — JSON is REQUIRED, no default:
#   JSON=/data/common/raffael.wendlinger/data/star_flake/star_flake.json \
#       bash workflows/standard_analysis/sbatch/standard_analysis.sh
#
# Common overrides (env vars):
#   STEPS="ballooning flare firefly"   # which bundles to run (default: all three)
#   VESSEL=json            # vessel for the flare/firefly bundles (json = design SDF)
#   NR=128 NZ=128 NPHI=64  # mgrid resolution for the flare/firefly bundles
#   BETA_PERCENT=0.01      # ballooning VMEC pressure seed (STAR_LITE default)
#   FLARE_STEPS="poincare manifolds lc strike trace"   # sub-steps of the flare bundle
#   FIREFLY_STEPS="mmesh heat"                          # sub-steps of the firefly bundle
#   DASH_ONLY=1            # skip submission; just (re)build the dashboard from
#                          # whatever sub-workflow outputs already exist
#
# Combined output:  runs/standard_analysis/<config_tag>[_vessel]/
#   standard_analysis_<tag>.png/.pdf   +   index.html
# ══════════════════════════════════════════════════════════════════════════════

set -euo pipefail
cd /data/common/raffael.wendlinger/simflare

REPO_ROOT="/data/common/raffael.wendlinger/simflare"
ENV_PATH="/data/common/raffael.wendlinger/envs/simflare"
CONDA_INIT="/data/common/software/install/miniconda3/etc/profile.d/conda.sh"

# ── required input ──────────────────────────────────────────────────────────────
if [[ -z "${JSON:-}" ]]; then
    echo "ERROR: JSON must be set (path to the design JSON)." >&2
    echo "  e.g. JSON=/data/.../star_flake/star_flake.json bash $0" >&2
    exit 1
fi
[[ -f "${JSON}" ]] || { echo "ERROR: JSON not found: ${JSON}" >&2; exit 1; }

# ── config ───────────────────────────────────────────────────────────────────────
export JSON
export VESSEL="${VESSEL:-json}"
export NR="${NR:-128}" NZ="${NZ:-128}" NPHI="${NPHI:-64}"
export BETA_PERCENT="${BETA_PERCENT:-0.01}"
BUNDLES="${STEPS:-ballooning flare firefly}"   # top-level bundle selector
FLARE_STEPS="${FLARE_STEPS:-poincare manifolds lc strike trace}"
FIREFLY_STEPS="${FIREFLY_STEPS:-mmesh heat}"

CONFIG_TAG="$(basename "$(dirname "${JSON}")")"
VESSEL_TAG=""; [[ "${VESSEL}" != "json" ]] && VESSEL_TAG="_${VESSEL}"
RUN_DIR="${REPO_ROOT}/runs/standard_analysis/${CONFIG_TAG}${VESSEL_TAG}"
LOG_DIR="${RUN_DIR}/logs"
mkdir -p "${LOG_DIR}"
cp -f "${JSON}" "${RUN_DIR}/$(basename "${JSON}")"

echo "═══════════════════════════════════════════════════════════════"
echo " Standard analysis orchestrator"
echo "═══════════════════════════════════════════════════════════════"
echo " JSON    : ${JSON}"
echo " Config  : ${CONFIG_TAG}${VESSEL_TAG}"
echo " Bundles : ${BUNDLES}"
echo " Run dir : runs/standard_analysis/${CONFIG_TAG}${VESSEL_TAG}"
echo "═══════════════════════════════════════════════════════════════"
echo ""

# ── submit a sub-launcher, echo its output, harvest the SLURM job IDs it printed ─
ALL_JIDS=()
run_bundle() {   # $1 = human name, rest = command to run
    local name="$1"; shift
    echo "── submitting ${name} bundle ───────────────────────────────"
    local out rc
    set +e
    out="$("$@" 2>&1)"; rc=$?
    set -e
    echo "${out}"
    if [[ ${rc} -ne 0 ]]; then
        echo "WARN: ${name} launcher exited ${rc} — continuing (dashboard will show what exists)"
    fi
    # capture IDs printed as "job 12345" / "job: 12345"; ignore "(after 12345)"
    local ids
    ids=$(echo "${out}" | grep -oiE 'job:?[[:space:]]+[0-9]+' | grep -oE '[0-9]+' || true)
    for id in ${ids}; do ALL_JIDS+=("${id}"); done
    echo ""
}

if [[ "${DASH_ONLY:-0}" != "1" ]]; then
    # JSON, VESSEL, NR/NZ/NPHI, BETA_PERCENT are already exported, so the sub-launchers
    # inherit them; STEPS is exported per bundle to drive each one's sub-steps.
    if [[ " ${BUNDLES} " == *" ballooning "* ]]; then
        run_bundle ballooning bash workflows/ballooning/sbatch/ballooning.sh
    fi
    if [[ " ${BUNDLES} " == *" flare "* ]]; then
        export STEPS="${FLARE_STEPS}"
        run_bundle flare bash workflows/flare_analysis/sbatch/flare_analysis.sh
    fi
    if [[ " ${BUNDLES} " == *" firefly "* ]]; then
        export STEPS="${FIREFLY_STEPS}"
        run_bundle firefly bash workflows/firefly_analysis/sbatch/firefly_analysis.sh
    fi
fi

# ── dashboard job: aggregate the key figures (waits for all sub-jobs, any result)
DEP=""
if [[ ${#ALL_JIDS[@]} -gt 0 ]]; then
    DEP="--dependency=afterany:$(IFS=:; echo "${ALL_JIDS[*]}")"
    echo "Dashboard waits on jobs: ${ALL_JIDS[*]}"
fi

DASH_JOB=$(sbatch --parsable \
    --job-name="stdan_${CONFIG_TAG}" \
    --output="${LOG_DIR}/dashboard_%j.out" \
    --error="${LOG_DIR}/dashboard_%j.err" \
    --chdir="${REPO_ROOT}" \
    --partition=compute --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=8G --time=00:20:00 \
    ${DEP} \
    --export=ALL,JSON="${JSON}",VESSEL="${VESSEL}",STDAN_OUT="${RUN_DIR}" \
    --wrap="
set -euo pipefail
source ${CONDA_INIT}
set +u; conda activate ${ENV_PATH}; set -u
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
python workflows/standard_analysis/standard_analysis_dashboard.py \
    --json '${JSON}' --vessel '${VESSEL}' --outdir '${RUN_DIR}'
")

echo ""
echo "submitted dashboard job: ${DASH_JOB}${DEP:+  (${DEP#--dependency=})}"
echo "Combined output : runs/standard_analysis/${CONFIG_TAG}${VESSEL_TAG}/standard_analysis_${CONFIG_TAG}.png + index.html"
echo "Monitor         : squeue -u \$USER"
echo ""
echo "Tip: re-aggregate anytime from existing outputs with"
echo "  DASH_ONLY=1 JSON=${JSON} bash $0"
echo "  (or run workflows/standard_analysis/standard_analysis_dashboard.py directly)"
