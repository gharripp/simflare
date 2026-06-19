#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# manifold_surfaces.sh — embed full-torus manifold surfaces into design JSONs for
# the Blender render app, one (light, serial) job per config, with the augmented
# JSON + OBJ QC meshes + SLURM logs in runs/blender/<config>/.
#
# Input: one or more JSON paths (or a glob) that live INSIDE a manifold run dir
# (the copy the pyoculus tracer drops in runs/manifolds/<config>/<config>.json).
# The run dir = dirname(JSON) and must contain a poincare/ subfolder.
#
# Usage (from repo root):
#   bash workflows/blender/sbatch/manifold_surfaces.sh runs/manifolds/*/*.json
#   bash workflows/blender/sbatch/manifold_surfaces.sh \
#       runs/manifolds/orginal_designA_scaled/orginal_designA_scaled.json
#
# Env overrides:
#   M=200            points along each leg (poloidal resolution)
#   SMOOTH_PHI=1.0   toroidal Gaussian smoothing sigma (planes); 0 disables
#   TRUNCATE_MODE=common|per_plane
#   CLIP_VESSEL=1    set 0 to keep full ribbons (no wall truncation)
#   NFP=             override field periods (default: inferred from run dir)
#   OBJ=1            also dump per-leg OBJ meshes for QC (set 0 to skip)
#   TIME=00:20:00  MEM=8G  PARTITION=compute
# ══════════════════════════════════════════════════════════════════════════════
set -euo pipefail
cd /data/common/raffael.wendlinger/simflare

if [[ $# -lt 1 ]]; then
    echo "ERROR: pass one or more design JSON paths (or a glob)." >&2
    echo "  e.g. bash $0 runs/manifolds/*/*.json" >&2
    exit 1
fi

REPO="/data/common/raffael.wendlinger/simflare"
SBATCH_FILE="workflows/blender/sbatch/manifold_surfaces.sbatch"
TIME="${TIME:-00:20:00}"
MEM="${MEM:-8G}"
PARTITION="${PARTITION:-compute}"

# Optional tuning knobs forwarded to the driver (only those set in the environment).
FORWARD=()
for v in M SMOOTH_PHI PHI_UPSAMPLE TRUNCATE_MODE CLIP_VESSEL NFP OBJ; do
    [[ -n "${!v:-}" ]] && FORWARD+=("$v")
done

submitted=0
for JSON in "$@"; do
    if [[ ! -f "$JSON" ]]; then
        echo "  [skip] not a file: $JSON" >&2; continue
    fi
    if [[ "$JSON" == *_with_manifolds.json ]]; then
        echo "  [skip] looks like an output JSON: $JSON" >&2; continue
    fi
    RUN_DIR=$(cd "$(dirname "$JSON")" && pwd)
    if [[ ! -d "${RUN_DIR}/poincare" ]]; then
        echo "  [skip] no poincare/ in run dir (not a manifold run): ${RUN_DIR}" >&2; continue
    fi
    TAG=$(basename "$RUN_DIR")
    OUT_DIR="${REPO}/runs/blender/${TAG}"
    mkdir -p "$OUT_DIR"

    EXPORTS="ALL,JSON=${JSON},RUN_DIR=${RUN_DIR},OUT_DIR=${OUT_DIR},TAG=${TAG}"
    for v in "${FORWARD[@]}"; do
        EXPORTS+=",${v}=${!v}"
    done

    JID=$(sbatch --parsable \
        --job-name="manifold_surf_${TAG}" \
        --time="${TIME}" --mem="${MEM}" --partition="${PARTITION}" \
        --output="${OUT_DIR}/slurm_%j.out" \
        --error="${OUT_DIR}/slurm_%j.err" \
        --export="${EXPORTS}" \
        "${SBATCH_FILE}")
    echo "Submitted job ${JID}  config=${TAG}  -> ${OUT_DIR}/"
    submitted=$((submitted + 1))
done

echo "Submitted ${submitted} job(s).  Monitor: squeue -u \$USER"
