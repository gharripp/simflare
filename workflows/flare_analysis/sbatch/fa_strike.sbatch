#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# fa_strike — strike points + strike-point density (2D + 3D).
# Submit via flare_analysis.sh.
# ══════════════════════════════════════════════════════════════════════════════
#SBATCH --job-name=fa_strike
#SBATCH --output=/data/common/raffael.wendlinger/simflare/runs/flare_analysis/fa_%j/slurm_strike_%j.out
#SBATCH --error=/data/common/raffael.wendlinger/simflare/runs/flare_analysis/fa_%j/slurm_strike_%j.err
#SBATCH --chdir=/data/common/raffael.wendlinger/simflare
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=12:00:00

USER_DATA="/data/common/raffael.wendlinger"
ENV_PATH="${USER_DATA}/envs/simflare"
JSON_PATH="${JSON:?JSON must be set}"
VESSEL="${VESSEL:-extended}"
NR="${NR:-128}"; NZ="${NZ:-128}"; NPHI="${NPHI:-64}"
OUTDIR="${OUTDIR:?OUTDIR must be set}"
MGRID_DIR="${MGRID_DIR:-${OUTDIR}/mgrid}"
SP_NPHI="${SP_NPHI:-45}"
SP_NTHETA="${SP_NTHETA:-180}"
DIFFUSION="${SP_DIFFUSION:-1e-5}"
MAXLEN="${SP_MAXLEN:-100}"
CMAP="${CMAP:-plasma}"

source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_PATH}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MPLBACKEND=Agg

echo "=== fa_strike === $(date)  host $(hostname)"
python workflows/flare_analysis/strike_point_density.py \
    --json "${JSON_PATH}" --vessel "${VESSEL}" \
    --outdir "${OUTDIR}/strike_points" --mgrid_dir "${MGRID_DIR}" \
    --nr "${NR}" --nz "${NZ}" --nphi "${NPHI}" \
    --sp_nphi "${SP_NPHI}" --sp_ntheta "${SP_NTHETA}" \
    --diffusion "${DIFFUSION}" --maxlen "${MAXLEN}" --cmap "${CMAP}"

status=$?
echo "Done $(date) exit=${status}"
exit ${status}
