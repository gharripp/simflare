#!/bin/bash
#SBATCH --job-name=sf_manifolds
#SBATCH --output=/data/common/raffael.wendligner/sf_manifolds_%j_%a.out
#SBATCH --error=/data/common/raffael.wendligner/sf_manifolds_%j_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --array=15,30,60,75

USER_DATA="/data/common/raffael.wendligner"
ENV_PATH="${USER_DATA}/envs/simflare"
SCRIPT="${USER_DATA}/cluster/run_manifolds.py"
OUTDIR="${USER_DATA}/simflare/output"

mkdir -p "${OUTDIR}"

echo "Job ${SLURM_JOB_ID} array task ${SLURM_ARRAY_TASK_ID} on $(hostname) at $(date)"

source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_PATH}"

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}

echo "Python: $(which python)"
echo "phi:    ${SLURM_ARRAY_TASK_ID}°"

python "${SCRIPT}" \
    --phi    ${SLURM_ARRAY_TASK_ID} \
    --json   "${USER_DATA}/star_flake.json" \
    --out    "${OUTDIR}" \
    --nsteps 50000

echo "Done at $(date)"
