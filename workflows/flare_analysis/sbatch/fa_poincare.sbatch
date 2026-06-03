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
JSON_PATH="${JSON:?JSON must be set}"
VESSEL="${VESSEL:-extended}"
NR="${NR:-128}"; NZ="${NZ:-128}"; NPHI="${NPHI:-64}"
OUTDIR="${OUTDIR:?OUTDIR must be set}"
MGRID_DIR="${MGRID_DIR:-${OUTDIR}/mgrid}"
N_SECTIONS="${N_SECTIONS:-9}"
N_RLINES="${NRLINES:-40}"
NPOINTS="${NPOINTS:-1500}"
R_OUT_MULT="${R_OUT_MULT:-5}"        # push launches into the SOL (×span beyond LCFS)
R_OUT_FRAC="${R_OUT_FRAC:-0.9}"      # base outboard span as fraction of LCFS→wall gap
R_START_FRAC="${R_START_FRAC:-0}"    # inner launch boundary (0=axis; >0 packs lines at the edge)
EXTRA_ARGS="${POINCARE_ARGS:-}"      # any extra poincare_3x3.py flags, verbatim
[[ "${NO_SKIP:-0}" == "1" ]] && EXTRA_ARGS="${EXTRA_ARGS} --no_skip"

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
    --n_sections "${N_SECTIONS}" --nR "${N_RLINES}" --npoints "${NPOINTS}" \
    --r_out_mult "${R_OUT_MULT}" --r_out_frac "${R_OUT_FRAC}" \
    --r_start_frac "${R_START_FRAC}" ${EXTRA_ARGS}

status=$?
echo "Done $(date) exit=${status}"
exit ${status}
