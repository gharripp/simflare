#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# fa_trace — 3D field-line traces. Submit via flare_analysis.sh.
# ══════════════════════════════════════════════════════════════════════════════
#SBATCH --job-name=fa_trace
#SBATCH --output=/data/common/raffael.wendlinger/simflare/runs/flare_analysis/fa_%j/slurm_trace_%j.out
#SBATCH --error=/data/common/raffael.wendlinger/simflare/runs/flare_analysis/fa_%j/slurm_trace_%j.err
#SBATCH --chdir=/data/common/raffael.wendlinger/simflare
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=04:00:00

USER_DATA="/data/common/raffael.wendlinger"
ENV_PATH="${USER_DATA}/envs/simflare"
JSON_PATH="${FA_JSON:?FA_JSON must be set}"
VESSEL="${FA_VESSEL:-extended}"
NR="${FA_NR:-128}"; NZ="${FA_NZ:-128}"; NPHI="${FA_NPHI:-64}"
OUTDIR="${FA_OUTDIR:?FA_OUTDIR must be set}"
MGRID_DIR="${FA_MGRID_DIR:-${OUTDIR}/mgrid}"
N_TURNS="${FA_TRACE_TURNS:-10}"
N_LINES="${FA_TRACE_LINES:-4}"

source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_PATH}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MPLBACKEND=Agg

echo "=== fa_trace === $(date)  host $(hostname)"
python workflows/flare_analysis/fieldline_trace_3d.py \
    --json "${JSON_PATH}" --vessel "${VESSEL}" \
    --outdir "${OUTDIR}/fieldline_trace" --mgrid_dir "${MGRID_DIR}" \
    --nr "${NR}" --nz "${NZ}" --nphi "${NPHI}" \
    --n_turns "${N_TURNS}" --n_lines "${N_LINES}"

status=$?
echo "Done $(date) exit=${status}"
exit ${status}
