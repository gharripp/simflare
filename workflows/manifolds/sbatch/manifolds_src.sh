#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# manifolds_src.sh — submit the src-based manifold engine (manifolds_src.py +
# plot_manifolds_src.py) for one or more designs, one MPI job per config, with
# outputs + SLURM logs in runs/manifolds/<config>/ (grouped subfolders).
#
# Usage (from repo root) — one or more JSON paths or a glob:
#   bash workflows/manifolds/sbatch/manifolds_src.sh \
#       /data/common/raffael.wendlinger/data/pf_star_flake/design_tmp.json
#
# Env overrides: NTASKS=32  PARABOLIC_TOL=0.1  TIME=12:00:00
#   VESSEL=extended|/path/wall.kisslinger|json|none|auto   VESSEL_UNITS=cm|m
#   INDEX=0   (which bundled config for multi-config archives, e.g. designA)
#   MANIFOLD_TARGET_LEN, MANIFOLD_BUDGET, MANIFOLD_MAX_GENERATIONS, MANIFOLD_TMAX_FL,
#   MANIFOLD_NSEEDS, MANIFOLD_NSEEDS_HYPER  (compute);
#   MANIFOLD_DOT_SIZE, MANIFOLD_PLOT_LINES, MANIFOLD_LINE_WIDTH  (plot).
#
# Older archives with no vessel SDF (e.g. orginal_designA_scaled) are supported:
# pass VESSEL=<stem|path> to supply the wall. star_flake/star_flake_pre have no
# X-point at all and are still skipped.
# ══════════════════════════════════════════════════════════════════════════════
set -euo pipefail
cd /data/common/raffael.wendlinger/simflare

if [[ $# -lt 1 ]]; then
    echo "ERROR: pass one or more design JSON paths (or a glob)." >&2
    echo "  e.g. bash $0 /data/.../pf_star_flake/design_tmp.json" >&2
    exit 1
fi

REPO="/data/common/raffael.wendlinger/simflare"
SBATCH_FILE="workflows/manifolds/sbatch/manifolds_src.sbatch"
NTASKS="${NTASKS:-16}"
TIME="${TIME:-12:00:00}"
PARABOLIC_TOL="${PARABOLIC_TOL:-0.1}"
VESSEL="${VESSEL:-auto}"
VESSEL_UNITS="${VESSEL_UNITS:-cm}"
INDEX="${INDEX:-0}"
# Label for an EXTERNAL vessel (stem or path) — appended to the run-dir + plot
# name. JSON-sourced vessels (auto/json) and 'none' add nothing.
case "${VESSEL}" in
    auto|json|none) VLABEL="" ;;
    *) VLABEL=$(basename "${VESSEL}"); VLABEL="${VLABEL%.kisslinger}"; VLABEL="${VLABEL%_vessel}" ;;
esac
# Optional tuning knobs forwarded to the drivers (only if set in the environment).
FORWARD=()
for v in MANIFOLD_TARGET_LEN MANIFOLD_BUDGET MANIFOLD_MAX_GENERATIONS MANIFOLD_TMAX_FL \
         MANIFOLD_NSEEDS MANIFOLD_NSEEDS_HYPER \
         MANIFOLD_DOT_SIZE MANIFOLD_PLOT_LINES MANIFOLD_LINE_WIDTH; do
    [[ -n "${!v:-}" ]] && FORWARD+=("$v")
done

# Configs with NO X-point at all (2-element archives) — nothing to trace, skip.
# (designA-style 4-element archives DO have an X-point; supply VESSEL=<stem|path>.)
INCOMPATIBLE_RE='(^|/)(star_flake|star_flake_pre)(/|$)'

submitted=0
for JSON in "$@"; do
    if [[ ! -f "$JSON" ]]; then
        echo "  [skip] not a file: $JSON" >&2; continue
    fi
    if [[ "$JSON" =~ $INCOMPATIBLE_RE ]]; then
        echo "  [skip] incompatible config (no X-point/SDF): $JSON" >&2; continue
    fi
    CONFIG_TAG=$(basename "$(dirname "$JSON")")
    TAG="${CONFIG_TAG}"
    [[ -n "${VLABEL}" ]] && TAG="${TAG}_${VLABEL}"             # external vessel -> e.g. orginal_designA_scaled_extended
    [[ "${INDEX}" != "0" ]] && TAG="${TAG}_eq${INDEX}"          # avoid collisions for multi-config archives
    RUN_DIR="${REPO}/runs/manifolds/${TAG}"
    mkdir -p "$RUN_DIR"
    JSON_COPY="${RUN_DIR}/${TAG}.json"
    cp -f "$JSON" "$JSON_COPY"           # provenance + makes --out default to RUN_DIR

    EXPORTS="ALL,JSON_COPY=${JSON_COPY},PARABOLIC_TOL=${PARABOLIC_TOL}"
    EXPORTS+=",INDEX=${INDEX},VESSEL=${VESSEL},VESSEL_UNITS=${VESSEL_UNITS}"
    for v in "${FORWARD[@]}"; do
        EXPORTS+=",${v}=${!v}"
    done

    JID=$(sbatch --parsable \
        --job-name="man_src_${TAG}" \
        --ntasks="${NTASKS}" --time="${TIME}" \
        --output="${RUN_DIR}/slurm_%j.out" \
        --error="${RUN_DIR}/slurm_%j.err" \
        --export="${EXPORTS}" \
        "${SBATCH_FILE}")
    echo "Submitted job ${JID}  config=${TAG}  vessel=${VESSEL}  -> ${RUN_DIR}/"
    submitted=$((submitted + 1))
done

echo "Submitted ${submitted} job(s).  Monitor: squeue -u \$USER"
