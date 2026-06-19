#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# fa_manifolds — X-point invariant-manifold 3×3 for the flare_analysis bundle.
#
# Thin wrapper over the existing (unchanged) manifold engine:
#   workflows/manifolds/manifolds_src.py   (MPI compute, src/analysis/manifold_*)
#   workflows/manifolds/plot_manifolds_src.py
# but writing into the unified bundle run dir (OUTDIR/manifolds) instead of
# runs/manifolds/.  Independent of fa_setup — the engine is pyoculus/simsopt-based
# and does NOT use the mgrid.  Submit via flare_analysis.sh (sets env + --output,
# and may override --ntasks via MAN_NTASKS).
#
# Tuning: MANIFOLD_TARGET_LEN / BUDGET / MAX_GENERATIONS / TMAX_FL / NSEEDS /
# NSEEDS_HYPER (compute), MANIFOLD_DOT_SIZE / PLOT_LINES / LINE_WIDTH (plot),
# INDEX (bundled-archive selection), PARABOLIC_TOL.
# ══════════════════════════════════════════════════════════════════════════════
#SBATCH --job-name=fa_manifolds
#SBATCH --output=/data/common/raffael.wendlinger/simflare/runs/flare_analysis/fa_%j/slurm_manifolds_%j.out
#SBATCH --error=/data/common/raffael.wendlinger/simflare/runs/flare_analysis/fa_%j/slurm_manifolds_%j.err
#SBATCH --chdir=/data/common/raffael.wendlinger/simflare
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=12:00:00

USER_DATA="/data/common/raffael.wendlinger"
ENV_PATH="${USER_DATA}/envs/simflare"
JSON_PATH="${JSON:?JSON must be set}"
VESSEL="${VESSEL:-json}"
OUTDIR="${OUTDIR:?OUTDIR must be set}"
INDEX="${INDEX:-0}"
PARABOLIC_TOL="${PARABOLIC_TOL:-0.1}"
MAN_DIR="${OUTDIR}/manifolds"
mkdir -p "${MAN_DIR}"

source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_PATH}"
# MPI-over-seeds: keep BLAS/OpenMP single-threaded so ranks don't oversubscribe.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg

echo "=== fa_manifolds === $(date)  host $(hostname)  ntasks=${SLURM_NTASKS}"
echo "    json: ${JSON_PATH}   out: ${MAN_DIR}   vessel=${VESSEL}  index=${INDEX}"

# Heavy tracing under MPI (rank 0 writes the grouped subfolders).
mpirun -n "${SLURM_NTASKS}" python workflows/manifolds/manifolds_src.py \
    "${JSON_PATH}" --out "${MAN_DIR}" \
    --vessel "${VESSEL}" --index "${INDEX}" --parabolic-tol "${PARABOLIC_TOL}"
status=$?
if [[ $status -ne 0 ]]; then
    echo "manifolds_src.py failed with exit code $status"; exit $status
fi

# Plot is single-process (NOT under mpirun) → manifolds_3x3.png/pdf in MAN_DIR.
python workflows/manifolds/plot_manifolds_src.py "${MAN_DIR}"
status=$?
echo "Done $(date) exit=${status}"
exit ${status}
