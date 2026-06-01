#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# fa_diffusion — field-line diffusion (spread vs toroidal distance).
# Submit via flare_analysis.sh.
# ══════════════════════════════════════════════════════════════════════════════
#SBATCH --job-name=fa_diffusion
#SBATCH --output=/data/common/raffael.wendlinger/simflare/runs/flare_analysis/fa_%j/slurm_diffusion_%j.out
#SBATCH --error=/data/common/raffael.wendlinger/simflare/runs/flare_analysis/fa_%j/slurm_diffusion_%j.err
#SBATCH --chdir=/data/common/raffael.wendlinger/simflare
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=08:00:00

USER_DATA="/data/common/raffael.wendlinger"
ENV_PATH="${USER_DATA}/envs/simflare"
JSON_PATH="${FA_JSON:?FA_JSON must be set}"
VESSEL="${FA_VESSEL:-extended}"
NR="${FA_NR:-128}"; NZ="${FA_NZ:-128}"; NPHI="${FA_NPHI:-64}"
OUTDIR="${FA_OUTDIR:?FA_OUTDIR must be set}"
MGRID_DIR="${FA_MGRID_DIR:-${OUTDIR}/mgrid}"
N_TURNS="${FA_DIFF_TURNS:-50}"
N_SEEDS="${FA_DIFF_SEEDS:-4}"
EPS="${FA_DIFF_EPS:-1e-3}"

source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_PATH}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MPLBACKEND=Agg

echo "=== fa_diffusion === $(date)  host $(hostname)"
python workflows/flare_analysis/fieldline_diffusion.py \
    --json "${JSON_PATH}" --vessel "${VESSEL}" \
    --outdir "${OUTDIR}/diffusion" --mgrid_dir "${MGRID_DIR}" \
    --nr "${NR}" --nz "${NZ}" --nphi "${NPHI}" \
    --n_turns "${N_TURNS}" --n_seeds "${N_SEEDS}" --eps "${EPS}"

status=$?
echo "Done $(date) exit=${status}"
exit ${status}
