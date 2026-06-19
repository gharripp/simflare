#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# manifolds_src — src-based X-point manifold engine (manifolds_src.py +
# plot_manifolds_src.py), the refactor of Andrew's vendored mk_manifolds/plot.
# Same math; outputs grouped into subfolders (meta/ poincare/ cross_sections/
# fixed_points/) under the run dir.
#
# Submit via the launcher (one job per config, logs in the run folder):
#   bash workflows/manifolds/sbatch/manifolds_src.sh <json> [<json> ...]
#
# The launcher copies each design JSON into runs/manifolds/<config>/ and exports
# JSON_COPY before sbatch'ing this script (so --out resolves to that run dir).
# ══════════════════════════════════════════════════════════════════════════════
#SBATCH --job-name=manifolds_src
#SBATCH --output=/data/common/raffael.wendlinger/simflare/runs/manifolds/slurm_%j.out
#SBATCH --error=/data/common/raffael.wendlinger/simflare/runs/manifolds/slurm_%j.err
#SBATCH --chdir=/data/common/raffael.wendlinger/simflare
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=12:00:00

ENV_PATH="/data/common/raffael.wendlinger/envs/simflare"
JSON_COPY="${JSON_COPY:?JSON_COPY must be set (path to the design JSON inside the run dir)}"
PARABOLIC_TOL="${PARABOLIC_TOL:-0.1}"
RUN_DIR="$(dirname "${JSON_COPY}")"

source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_PATH}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg

echo "=== manifolds_src === $(date)  host $(hostname)"
echo "    json: ${JSON_COPY}   run_dir: ${RUN_DIR}   ntasks=${SLURM_NTASKS}"

# Heavy tracing under MPI (rank 0 writes); tuning via MANIFOLD_* env knobs.
mpirun -n "${SLURM_NTASKS}" python workflows/manifolds/manifolds_src.py \
    "${JSON_COPY}" --parabolic-tol "${PARABOLIC_TOL}" --out "${RUN_DIR}" \
    --index "${INDEX:-0}" --vessel "${VESSEL:-auto}" --vessel-units "${VESSEL_UNITS:-cm}"
status=$?
if [[ $status -ne 0 ]]; then
    echo "manifolds_src.py failed with exit code $status"; exit $status
fi

# Plot is single-process (NOT under mpirun).
python workflows/manifolds/plot_manifolds_src.py "${RUN_DIR}"
status=$?

echo "Job finished with exit code $status"
exit $status
