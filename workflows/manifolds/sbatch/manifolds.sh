#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# manifolds.sh — submit Andrew's manifold engine (mk_manifolds + plot_manifolds)
# for one or more designs, one MPI job per config, SLURM logs + outputs in
# runs/manifolds/<config>/.
#
# Usage (from repo root) — one or more JSON paths or a glob:
#   bash workflows/manifolds/sbatch/manifolds.sh \
#       /data/common/raffael.wendlinger/data/pf_star_flake/design_tmp.json
#   bash workflows/manifolds/sbatch/manifolds.sh \
#       /data/common/raffael.wendlinger/data/archive_may13/all_in_one_array/scripts/original_runs/output/*/design_opt_final.json
#
# Env overrides: NTASKS=32  PARABOLIC_TOL=0.1  TIME=12:00:00
#   MANIFOLD_TARGET_LEN, MANIFOLD_BUDGET, MANIFOLD_MAX_GENERATIONS, MANIFOLD_TMAX_FL
#   (forwarded to mk_manifolds via --export). NPHI is fixed at 9 (3x3 plot grid).
# ══════════════════════════════════════════════════════════════════════════════
set -euo pipefail
cd /data/common/raffael.wendlinger/simflare

if [[ $# -lt 1 ]]; then
    echo "ERROR: pass one or more design JSON paths (or a glob)." >&2
    echo "  e.g. bash $0 /data/.../pf_star_flake/design_tmp.json" >&2
    exit 1
fi

REPO="/data/common/raffael.wendlinger/simflare"
SBATCH_FILE="workflows/manifolds/sbatch/manifolds.sbatch"
NTASKS="${NTASKS:-16}"
TIME="${TIME:-12:00:00}"
PARABOLIC_TOL="${PARABOLIC_TOL:-0.1}"
# Optional tuning knobs forwarded to mk_manifolds (only if set in the environment).
FORWARD=(PARABOLIC_TOL)
for v in MANIFOLD_TARGET_LEN MANIFOLD_BUDGET MANIFOLD_MAX_GENERATIONS MANIFOLD_TMAX_FL; do
    [[ -n "${!v:-}" ]] && FORWARD+=("$v")
done

# Configs that do NOT match the [boozer_surfaces, iota_Gs, axes, xpoints, sdf]
# layout (no X-point / SDF) — skip them.
INCOMPATIBLE_RE='(^|/)(star_flake|star_flake_pre|orginal_designA_scaled)(/|$)'

submitted=0
for JSON in "$@"; do
    if [[ ! -f "$JSON" ]]; then
        echo "  [skip] not a file: $JSON" >&2; continue
    fi
    if [[ "$JSON" =~ $INCOMPATIBLE_RE ]]; then
        echo "  [skip] incompatible config (no X-point/SDF): $JSON" >&2; continue
    fi
    CONFIG_TAG=$(basename "$(dirname "$JSON")")
    RUN_DIR="${REPO}/runs/manifolds/${CONFIG_TAG}"
    mkdir -p "$RUN_DIR"
    JSON_COPY="${RUN_DIR}/${CONFIG_TAG}.json"
    cp -f "$JSON" "$JSON_COPY"           # provenance + makes mk_manifolds OUT_DIR = RUN_DIR

    # Build the --export list: SLURM defaults + JSON_COPY + any tuning knobs.
    EXPORTS="ALL,JSON_COPY=${JSON_COPY},PARABOLIC_TOL=${PARABOLIC_TOL}"
    for v in "${FORWARD[@]}"; do
        [[ "$v" == PARABOLIC_TOL ]] && continue
        EXPORTS+=",${v}=${!v}"
    done

    JID=$(sbatch --parsable \
        --job-name="man_${CONFIG_TAG}" \
        --ntasks="${NTASKS}" --time="${TIME}" \
        --output="${RUN_DIR}/slurm_%j.out" \
        --error="${RUN_DIR}/slurm_%j.err" \
        --export="${EXPORTS}" \
        "${SBATCH_FILE}")
    echo "Submitted job ${JID}  config=${CONFIG_TAG}  -> ${RUN_DIR}/"
    submitted=$((submitted + 1))
done

echo "Submitted ${submitted} job(s).  Monitor: squeue -u \$USER"
