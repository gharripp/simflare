#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# flux_trace — high-res Poincaré trace of nested flux surfaces (MPI, heavy).
#
# Trace ONLY: writes flux/ cross-sections under the run dir.  Submitted by
# design_to_blender.sh with NO dependency, so it runs in parallel with the
# manifold tracer; the light flux_inject job (afterok this + the manifold inject)
# turns the result into the "flux_surfaces" JSON key.
#
# Required env: JSON (design archive), RUN_DIR (flux/ is written under it).
# Optional env: INDEX, N_SURF, N_PHI, FRAC_LO, FRAC_HI, FS_TMAX.
# ══════════════════════════════════════════════════════════════════════════════
#SBATCH --job-name=flux_trace
#SBATCH --output=/data/common/raffael.wendlinger/simflare/runs/blender/slurm_%j.out
#SBATCH --error=/data/common/raffael.wendlinger/simflare/runs/blender/slurm_%j.err
#SBATCH --chdir=/data/common/raffael.wendlinger/simflare
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=06:00:00

ENV_PATH="/data/common/raffael.wendlinger/envs/simflare"
JSON="${JSON:?JSON must be set (design archive)}"
RUN_DIR="${RUN_DIR:?RUN_DIR must be set}"

source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_PATH}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg

echo "=== flux_trace === $(date)  host $(hostname)  ntasks=${SLURM_NTASKS}"
echo "    design: ${JSON}   run_dir: ${RUN_DIR}"

mpirun -n "${SLURM_NTASKS}" python workflows/blender/flux_surfaces_trace.py \
    "${JSON}" --out "${RUN_DIR}" --index "${INDEX:-0}" \
    --n-surf "${N_SURF:-6}" --n-phi "${N_PHI:-17}" \
    --frac-lo "${FRAC_LO:-0.5}" --frac-hi "${FRAC_HI:-0.95}" --tmax "${FS_TMAX:-2e4}"
status=$?

echo "Job finished with exit code $status"
exit $status
