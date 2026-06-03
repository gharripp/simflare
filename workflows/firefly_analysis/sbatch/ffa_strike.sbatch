#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# ffa_strike — strike-point density (reuses the cached mmesh.nc / pfc.nc).
# Depends on ffa_mmesh.  Submit via firefly_analysis.sh.
# ══════════════════════════════════════════════════════════════════════════════
#SBATCH --job-name=ffa_strike
#SBATCH --output=/data/common/raffael.wendlinger/simflare/runs/firefly_analysis/ffa_%j/slurm_strike_%j.out
#SBATCH --error=/data/common/raffael.wendlinger/simflare/runs/firefly_analysis/ffa_%j/slurm_strike_%j.err
#SBATCH --chdir=/data/common/raffael.wendlinger/simflare
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00

USER_DATA="/data/common/raffael.wendlinger"
ENV_PATH="${USER_DATA}/envs/simflare"
JSON_PATH="${JSON:?JSON must be set}"
VESSEL="${VESSEL:-json}"
OUTDIR="${OUTDIR:?OUTDIR must be set}"
NR="${NR:-128}"; NZ="${NZ:-128}"; NPHI="${NPHI:-64}"
NT="${NT:-36}"; NP="${NP:-180}"; DR="${DR:-0.005}"

source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_PATH}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MPLBACKEND=Agg

echo "=== ffa_strike === $(date)  host $(hostname)"
python workflows/firefly_analysis/strike_point_density.py \
    --json "${JSON_PATH}" --vessel "${VESSEL}" --outdir "${OUTDIR}" \
    --nr "${NR}" --nz "${NZ}" --nphi "${NPHI}" \
    --nt "${NT}" --np-mesh "${NP}" --delta-r "${DR}" --nprocs 1

status=$?
echo "Done $(date) exit=${status}"
exit ${status}
