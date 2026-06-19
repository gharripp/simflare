#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# design_to_blender.sh — END-TO-END: start from a plain design JSON in data/ and
# produce a Blender-ready JSON (design + embedded full-torus manifold surfaces).
#
# Per config it submits up to FOUR SLURM jobs, with the two HEAVY traces running
# in PARALLEL:
#   1.  manifold tracer       (heavy, MPI)   -> runs/manifolds/<config>/        [no dep]
#   1b. flux-surface tracer   (heavy, MPI)   -> runs/manifolds/<config>/flux/   [no dep, ∥ 1]
#   2.  manifold injector     (light)        -> runs/blender/<config>/          [afterok 1]
#   3.  flux injector         (light)        -> adds flux_surfaces key          [afterok 1b + 2]
# The injectors only ADD sibling JSON keys, so the final
# runs/blender/<config>/<config>_with_manifolds.json carries the optimization
# surface + manifolds + flux surfaces.  Set FLUX=0 to skip 1b and 3.
#
# Usage (from repo root) — one or more design JSON paths or a glob:
#   bash workflows/blender/sbatch/design_to_blender.sh \
#       /data/common/raffael.wendlinger/data/pf_star_flake/design_tmp.json
#   bash workflows/blender/sbatch/design_to_blender.sh \
#       /data/common/raffael.wendlinger/data/*/design*.json
#
# TRACER env (forwarded to job 1, same as workflows/manifolds/sbatch/manifolds_src.sh):
#   NTASKS=16  TIME=12:00:00  PARABOLIC_TOL=0.1  INDEX=0
#   VESSEL=auto|json|none|<stem>|/path/wall.kisslinger   VESSEL_UNITS=cm|m
#     (designA-style archives have no vessel SDF — pass VESSEL=<stem|path> for the wall)
#   MANIFOLD_TARGET_LEN/BUDGET/MAX_GENERATIONS/TMAX_FL/NSEEDS/NSEEDS_HYPER
# SURFACE env (forwarded to job 2):
#   M=200  SMOOTH_PHI=1.0  TRUNCATE_MODE=common|per_plane  CLIP_VESSEL=1  NFP=  OBJ=1
#   SURF_TIME=00:20:00  SURF_MEM=8G
#
# Configs with no X-point at all (star_flake / star_flake_pre, 2-element archives)
# are skipped — there is nothing to trace.
# ══════════════════════════════════════════════════════════════════════════════
set -euo pipefail
cd /data/common/raffael.wendlinger/simflare

if [[ $# -lt 1 ]]; then
    echo "ERROR: pass one or more design JSON paths (or a glob)." >&2
    echo "  e.g. bash $0 /data/common/raffael.wendlinger/data/pf_star_flake/design_tmp.json" >&2
    exit 1
fi

REPO="/data/common/raffael.wendlinger/simflare"
TRACER_SBATCH="workflows/manifolds/sbatch/manifolds_src.sbatch"
SURFACE_SBATCH="workflows/blender/sbatch/manifold_surfaces.sbatch"

# ── tracer (job 1) settings ───────────────────────────────────────────────────
NTASKS="${NTASKS:-16}"
TIME="${TIME:-12:00:00}"
PARABOLIC_TOL="${PARABOLIC_TOL:-0.1}"
VESSEL="${VESSEL:-auto}"
VESSEL_UNITS="${VESSEL_UNITS:-cm}"
INDEX="${INDEX:-0}"
case "${VESSEL}" in
    auto|json|none) VLABEL="" ;;
    *) VLABEL=$(basename "${VESSEL}"); VLABEL="${VLABEL%.kisslinger}"; VLABEL="${VLABEL%_vessel}" ;;
esac
TRACER_FWD=()
for v in MANIFOLD_TARGET_LEN MANIFOLD_BUDGET MANIFOLD_MAX_GENERATIONS MANIFOLD_TMAX_FL \
         MANIFOLD_NSEEDS MANIFOLD_NSEEDS_HYPER; do
    [[ -n "${!v:-}" ]] && TRACER_FWD+=("$v")
done

# ── surface (job 2) settings ──────────────────────────────────────────────────
SURF_TIME="${SURF_TIME:-00:20:00}"
SURF_MEM="${SURF_MEM:-8G}"
SURFACE_FWD=()
for v in M SMOOTH_PHI PHI_UPSAMPLE TRUNCATE_MODE CLIP_VESSEL NFP OBJ; do
    [[ -n "${!v:-}" ]] && SURFACE_FWD+=("$v")
done

# ── flux-surface settings (trace runs PARALLEL to the manifold trace) ─────────
# Set FLUX=0 to skip the high-res Poincaré flux-surface trace + inject.
FLUX="${FLUX:-1}"
FLUX_TRACE_SBATCH="workflows/blender/sbatch/flux_trace.sbatch"
FLUX_INJECT_SBATCH="workflows/blender/sbatch/flux_inject.sbatch"
FLUX_NTASKS="${FLUX_NTASKS:-16}"
FLUX_TIME="${FLUX_TIME:-06:00:00}"
FLUX_INJECT_TIME="${FLUX_INJECT_TIME:-00:20:00}"
FLUX_INJECT_MEM="${FLUX_INJECT_MEM:-8G}"
# superset forwarded to both flux jobs (each reads only the knobs it uses)
FLUX_FWD=()
for v in N_SURF N_PHI FRAC_LO FRAC_HI FS_TMAX FS_M FS_SMOOTH_PHI FS_OBJ NFP; do
    [[ -n "${!v:-}" ]] && FLUX_FWD+=("$v")
done

# Configs with NO X-point at all (2-element archives) — nothing to trace, skip.
INCOMPATIBLE_RE='(^|/)(star_flake|star_flake_pre)(/|$)'

submitted=0
for JSON in "$@"; do
    if [[ ! -f "$JSON" ]]; then
        echo "  [skip] not a file: $JSON" >&2; continue
    fi
    if [[ "$JSON" =~ $INCOMPATIBLE_RE ]]; then
        echo "  [skip] incompatible config (no X-point): $JSON" >&2; continue
    fi

    CONFIG_TAG=$(basename "$(dirname "$JSON")")
    TAG="${CONFIG_TAG}"
    [[ -n "${VLABEL}" ]] && TAG="${TAG}_${VLABEL}"
    [[ "${INDEX}" != "0" ]] && TAG="${TAG}_eq${INDEX}"

    RUN_DIR="${REPO}/runs/manifolds/${TAG}"
    OUT_DIR="${REPO}/runs/blender/${TAG}"
    mkdir -p "$RUN_DIR" "$OUT_DIR"
    JSON_COPY="${RUN_DIR}/${TAG}.json"
    cp -f "$JSON" "$JSON_COPY"           # provenance; tracer --out resolves here

    # ── job 1: pyoculus manifold tracer (MPI) ────────────────────────────────
    T_EXPORTS="ALL,JSON_COPY=${JSON_COPY},PARABOLIC_TOL=${PARABOLIC_TOL}"
    T_EXPORTS+=",INDEX=${INDEX},VESSEL=${VESSEL},VESSEL_UNITS=${VESSEL_UNITS}"
    for v in "${TRACER_FWD[@]}"; do T_EXPORTS+=",${v}=${!v}"; done

    JID1=$(sbatch --parsable \
        --job-name="man_src_${TAG}" \
        --ntasks="${NTASKS}" --time="${TIME}" \
        --output="${RUN_DIR}/slurm_%j.out" \
        --error="${RUN_DIR}/slurm_%j.err" \
        --export="${T_EXPORTS}" \
        "${TRACER_SBATCH}")

    # ── job 1b: flux-surface trace (MPI) — NO dependency, runs PARALLEL to job 1 ──
    JID_FT=""
    if [[ "${FLUX}" != "0" ]]; then
        FT_EXPORTS="ALL,JSON=${JSON_COPY},RUN_DIR=${RUN_DIR},INDEX=${INDEX}"
        for v in "${FLUX_FWD[@]}"; do FT_EXPORTS+=",${v}=${!v}"; done
        JID_FT=$(sbatch --parsable \
            --job-name="flux_trace_${TAG}" \
            --ntasks="${FLUX_NTASKS}" --time="${FLUX_TIME}" \
            --output="${OUT_DIR}/slurm_%j.out" \
            --error="${OUT_DIR}/slurm_%j.err" \
            --export="${FT_EXPORTS}" \
            "${FLUX_TRACE_SBATCH}")
    fi

    # ── job 2: manifold-surface injector (light, afterok job 1) ──────────────
    S_EXPORTS="ALL,JSON=${JSON_COPY},RUN_DIR=${RUN_DIR},OUT_DIR=${OUT_DIR},TAG=${TAG}"
    for v in "${SURFACE_FWD[@]}"; do S_EXPORTS+=",${v}=${!v}"; done

    JID2=$(sbatch --parsable \
        --job-name="manifold_surf_${TAG}" \
        --time="${SURF_TIME}" --mem="${SURF_MEM}" \
        --dependency="afterok:${JID1}" \
        --output="${OUT_DIR}/slurm_%j.out" \
        --error="${OUT_DIR}/slurm_%j.err" \
        --export="${S_EXPORTS}" \
        "${SURFACE_SBATCH}")

    echo "Submitted ${TAG}: manifold trace=${JID1} -> inject=${JID2}"

    # ── job 3: flux-surface injector (light, afterok flux trace AND manifold inject) ──
    if [[ "${FLUX}" != "0" ]]; then
        FI_EXPORTS="ALL,RUN_DIR=${RUN_DIR},OUT_DIR=${OUT_DIR},TAG=${TAG}"
        for v in "${FLUX_FWD[@]}"; do FI_EXPORTS+=",${v}=${!v}"; done
        JID_FI=$(sbatch --parsable \
            --job-name="flux_inject_${TAG}" \
            --time="${FLUX_INJECT_TIME}" --mem="${FLUX_INJECT_MEM}" \
            --dependency="afterok:${JID_FT}:${JID2}" \
            --output="${OUT_DIR}/slurm_%j.out" \
            --error="${OUT_DIR}/slurm_%j.err" \
            --export="${FI_EXPORTS}" \
            "${FLUX_INJECT_SBATCH}")
        echo "    flux trace=${JID_FT} (∥ manifold) -> flux inject=${JID_FI} (afterok flux trace + manifold inject)"
    fi
    echo "    final JSON -> ${OUT_DIR}/${TAG}_with_manifolds.json"
    submitted=$((submitted + 1))
done

echo "Submitted ${submitted} config(s) (2 jobs each).  Monitor: squeue -u \$USER"
