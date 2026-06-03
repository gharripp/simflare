#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# ffa_heat — heat-load proxy (reuses the cached mmesh.nc / pfc.nc).
# Depends on ffa_mmesh.  Submit via firefly_analysis.sh.
# ══════════════════════════════════════════════════════════════════════════════
#SBATCH --job-name=ffa_heat
#SBATCH --output=/data/common/raffael.wendlinger/simflare/runs/firefly_analysis/ffa_%j/slurm_heat_%j.out
#SBATCH --error=/data/common/raffael.wendlinger/simflare/runs/firefly_analysis/ffa_%j/slurm_heat_%j.err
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
N0="${N0:-1e19}"; T0="${T0:-10}"; CHI="${CHI:-1.0}"
NPART="${NPART:-100000}"

source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_PATH}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MPLBACKEND=Agg

echo "=== ffa_heat === $(date)  host $(hostname)"
python workflows/firefly_analysis/heat_load_proxy.py \
    --json "${JSON_PATH}" --vessel "${VESSEL}" --outdir "${OUTDIR}" \
    --nr "${NR}" --nz "${NZ}" --nphi "${NPHI}" \
    --nt "${NT}" --np-mesh "${NP}" --delta-r "${DR}" \
    --n0 "${N0}" --T0 "${T0}" --chi "${CHI}" --nparticles "${NPART}" --nprocs 1

status=$?
echo "Done $(date) exit=${status}"
exit ${status}
