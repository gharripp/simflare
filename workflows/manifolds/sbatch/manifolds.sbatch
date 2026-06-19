#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# manifolds — Andrew's rigorous X-point manifold engine (mk_manifolds + plot).
# Classifies the X-point from the on-axis monodromy / 2nd-order return map
# (snowflake / hyperbolic / parabolic), grows each leg by arclength-targeted
# re-seeding, and renders the 3x3 grid with zoom insets.
#
# Submit via the launcher (one job per config, logs in the run folder):
#   bash workflows/manifolds/sbatch/manifolds.sh <json> [<json> ...]
#
# The launcher copies each design JSON into runs/manifolds/<config>/ and exports
# JSON_COPY (so mk_manifolds' OUT_DIR resolves to that run dir) before sbatch'ing
# this script. Direct submit: JSON_COPY=/abs/path/<config>.json sbatch this.
# ══════════════════════════════════════════════════════════════════════════════
#SBATCH --job-name=manifolds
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

source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_PATH}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg

echo "=== manifolds === $(date)  host $(hostname)"
echo "    json: ${JSON_COPY}   ntasks=${SLURM_NTASKS}"

# Heavy field-line tracing: MPI distributes the seeds across ranks (compute_fieldlines
# uses comm_world; rank 0 writes the data files). Tuning knobs are env-overridable
# (MANIFOLD_TARGET_LEN, MANIFOLD_BUDGET, MANIFOLD_MAX_GENERATIONS, MANIFOLD_TMAX_FL).
mpirun -n "${SLURM_NTASKS}" python workflows/manifolds/mk_manifolds.py \
    "${JSON_COPY}" --parabolic-tol "${PARABOLIC_TOL}"
status=$?
if [[ $status -ne 0 ]]; then
    echo "mk_manifolds failed with exit code $status"; exit $status
fi

# Plotting is single-process (must NOT run under mpirun — it would render N copies).
python workflows/manifolds/plot_manifolds.py "${JSON_COPY}"
status=$?

echo "Job finished with exit code $status"
exit $status
