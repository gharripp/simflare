#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# manifold_surfaces — build full-torus manifold surfaces from a manifold run dir
# and inject them into the design JSON as a sibling "manifold_surfaces" key for
# the Blender render app.  Light, serial (no MPI, no field tracing).
#
# Submit via the launcher (one job per config, logs in runs/blender/<config>/):
#   bash workflows/blender/sbatch/manifold_surfaces.sh <json> [<json> ...]
#
# The launcher exports JSON / RUN_DIR / OUT_DIR / TAG (+ optional tuning knobs)
# and passes --output/--error pointing into the run's output dir.
# ══════════════════════════════════════════════════════════════════════════════
#SBATCH --job-name=manifold_surfaces
#SBATCH --output=/data/common/raffael.wendlinger/simflare/runs/blender/slurm_%j.out
#SBATCH --error=/data/common/raffael.wendlinger/simflare/runs/blender/slurm_%j.err
#SBATCH --chdir=/data/common/raffael.wendlinger/simflare
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:20:00

ENV_PATH="/data/common/raffael.wendlinger/envs/simflare"
JSON="${JSON:?JSON must be set (base design archive)}"
RUN_DIR="${RUN_DIR:?RUN_DIR must be set (manifold run dir with poincare/)}"
OUT_DIR="${OUT_DIR:?OUT_DIR must be set (runs/blender/<config>)}"
TAG="${TAG:-$(basename "$RUN_DIR")}"

source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_PATH}"
export MPLBACKEND=Agg

echo "=== manifold_surfaces === $(date)  host $(hostname)"
echo "    json: ${JSON}"
echo "    run_dir: ${RUN_DIR}   out_dir: ${OUT_DIR}"

OUT_JSON="${OUT_DIR}/${TAG}_with_manifolds.json"

# Assemble optional flags from the forwarded env knobs.
ARGS=(--run-dir "${RUN_DIR}" --json "${JSON}" --out "${OUT_JSON}")
ARGS+=(--M "${M:-200}" --smooth-phi "${SMOOTH_PHI:-1.0}")
ARGS+=(--phi-upsample "${PHI_UPSAMPLE:-1}")
ARGS+=(--truncate-mode "${TRUNCATE_MODE:-common}")
[[ -n "${NFP:-}" ]] && ARGS+=(--nfp "${NFP}")
[[ "${CLIP_VESSEL:-1}" == "0" ]] && ARGS+=(--no-clip-vessel)
[[ "${OBJ:-1}" != "0" ]] && ARGS+=(--obj-dir "${OUT_DIR}/obj")

python workflows/blender/manifold_surfaces_to_json.py "${ARGS[@]}"
status=$?

echo "Job finished with exit code $status"
exit $status
