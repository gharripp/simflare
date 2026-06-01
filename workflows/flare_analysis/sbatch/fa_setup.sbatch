#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# fa_setup — generate the shared mgrid (+ vessel file) for a flare_analysis run.
# All analysis jobs depend on this so they reuse one cached mgrid.
# Submit via flare_analysis.sh (sets FA_* and --output dynamically).
# ══════════════════════════════════════════════════════════════════════════════
#SBATCH --job-name=fa_setup
#SBATCH --output=/data/common/raffael.wendlinger/simflare/runs/flare_analysis/fa_%j/slurm_setup_%j.out
#SBATCH --error=/data/common/raffael.wendlinger/simflare/runs/flare_analysis/fa_%j/slurm_setup_%j.err
#SBATCH --chdir=/data/common/raffael.wendlinger/simflare
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=04:00:00

USER_DATA="/data/common/raffael.wendlinger"
ENV_PATH="${USER_DATA}/envs/simflare"
JSON_PATH="${FA_JSON:?FA_JSON must be set}"
VESSEL="${FA_VESSEL:-extended}"
NR="${FA_NR:-128}"; NZ="${FA_NZ:-128}"; NPHI="${FA_NPHI:-64}"
MGRID_DIR="${FA_MGRID_DIR:?FA_MGRID_DIR must be set}"

source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_PATH}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}

echo "=== fa_setup === $(date)  host $(hostname)"
echo "JSON=${JSON_PATH}  VESSEL=${VESSEL}  mgrid=${NR}x${NZ}x${NPHI}  dir=${MGRID_DIR}"

python workflows/flare_analysis/setup_mgrid.py \
    --json "${JSON_PATH}" --vessel "${VESSEL}" \
    --mgrid_dir "${MGRID_DIR}" --nr "${NR}" --nz "${NZ}" --nphi "${NPHI}"

status=$?
echo "Done $(date) exit=${status}"
exit ${status}
