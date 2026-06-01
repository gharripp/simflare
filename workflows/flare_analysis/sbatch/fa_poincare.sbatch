#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# fa_poincare — 3×3 Poincaré sections. Submit via flare_analysis.sh.
# ══════════════════════════════════════════════════════════════════════════════
#SBATCH --job-name=fa_poincare
#SBATCH --output=/data/common/raffael.wendlinger/simflare/runs/flare_analysis/fa_%j/slurm_poincare_%j.out
#SBATCH --error=/data/common/raffael.wendlinger/simflare/runs/flare_analysis/fa_%j/slurm_poincare_%j.err
#SBATCH --chdir=/data/common/raffael.wendlinger/simflare
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=08:00:00

USER_DATA="/data/common/raffael.wendlinger"
ENV_PATH="${USER_DATA}/envs/simflare"
JSON_PATH="${FA_JSON:?FA_JSON must be set}"
VESSEL="${FA_VESSEL:-extended}"
NR="${FA_NR:-128}"; NZ="${FA_NZ:-128}"; NPHI="${FA_NPHI:-64}"
OUTDIR="${FA_OUTDIR:?FA_OUTDIR must be set}"
MGRID_DIR="${FA_MGRID_DIR:-${OUTDIR}/mgrid}"
N_SECTIONS="${FA_N_SECTIONS:-9}"
N_RLINES="${FA_NRLINES:-40}"
NPOINTS="${FA_NPOINTS:-1500}"

source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_PATH}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MPLBACKEND=Agg

echo "=== fa_poincare === $(date)  host $(hostname)"
python workflows/flare_analysis/poincare_3x3.py \
    --json "${JSON_PATH}" --vessel "${VESSEL}" \
    --outdir "${OUTDIR}/poincare" --mgrid_dir "${MGRID_DIR}" \
    --nr "${NR}" --nz "${NZ}" --nphi "${NPHI}" \
    --n_sections "${N_SECTIONS}" --nR "${N_RLINES}" --npoints "${NPOINTS}"

status=$?
echo "Done $(date) exit=${status}"
exit ${status}
