#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# flux_inject — build closed flux surfaces from the flux/ trace and ADD a sibling
# "flux_surfaces" key to the JSON.  Light, serial (no MPI, no field tracing).
#
# Submitted by design_to_blender.sh with --dependency=afterok:<flux_trace>:<manifold_inject>,
# so the flux/ data exists AND it augments the manifold-injected JSON (both keys
# end up in one file).
#
# Required env: RUN_DIR (holds flux/), OUT_DIR, TAG.
# Optional env: NFP, FS_M, FS_SMOOTH_PHI, FS_OBJ, IN_JSON (default: the
#               manifold-augmented file if present, else nothing — error).
# ══════════════════════════════════════════════════════════════════════════════
#SBATCH --job-name=flux_inject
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
RUN_DIR="${RUN_DIR:?RUN_DIR must be set (holds flux/)}"
OUT_DIR="${OUT_DIR:?OUT_DIR must be set}"
TAG="${TAG:-$(basename "$RUN_DIR")}"

source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_PATH}"
export MPLBACKEND=Agg

# Augment the manifold-injected JSON (so manifold + flux keys live together).
MAN_JSON="${OUT_DIR}/${TAG}_with_manifolds.json"
IN_JSON="${IN_JSON:-$MAN_JSON}"

echo "=== flux_inject === $(date)  host $(hostname)"
echo "    run_dir: ${RUN_DIR}   augmenting: ${IN_JSON}"

ARGS=(--run-dir "${RUN_DIR}" --json "${IN_JSON}" --out "${IN_JSON}"
      --M "${FS_M:-180}" --smooth-phi "${FS_SMOOTH_PHI:-1.0}")
[[ -n "${NFP:-}" ]] && ARGS+=(--nfp "${NFP}")
[[ "${FS_OBJ:-1}" != "0" ]] && ARGS+=(--obj-dir "${OUT_DIR}/obj")

python workflows/blender/flux_surfaces_to_json.py "${ARGS[@]}"
status=$?

echo "Job finished with exit code $status"
exit $status
