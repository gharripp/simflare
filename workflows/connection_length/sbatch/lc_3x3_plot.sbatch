#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# lc_3x3_plot — assemble 3×3 grid PNG from pre-computed phi-slice data
#
# Chain via lc_3x3.sh (automatic) or manually:
#   sbatch --dependency=afterok:<COMPUTE_JOBID> \
#          workflows/connection_length/sbatch/lc_3x3_plot.sbatch
# ══════════════════════════════════════════════════════════════════════════════

# ── SLURM directives ──────────────────────────────────────────────────────────
#SBATCH --job-name=lc_3x3_plot
#SBATCH --output=/data/common/raffael.wendlinger/simflare/runs/connection_length/lc_3x3_%j/slurm_%j.out
#SBATCH --error=/data/common/raffael.wendlinger/simflare/runs/connection_length/lc_3x3_%j/slurm_%j.err
#SBATCH --chdir=/data/common/raffael.wendlinger/simflare
#SBATCH --partition=compute
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=02:00:00

# ── USER CONFIGURATION ────────────────────────────────────────────────────────
USER_DATA="/data/common/raffael.wendlinger"
ENV_PATH="${USER_DATA}/envs/simflare"
JSON_PATH="${LC_JSON:-${USER_DATA}/data/star_flake/star_flake.json}"
VESSEL="${LC_VESSEL:-even_bigger_torus}"
N_PHI="${LC_N_PHI:-9}"
NR="${LC_NR:-128}"
NZ="${LC_NZ:-128}"
NPHI="${LC_NPHI:-64}"
RES="${LC_RES:-256}"
MAXLEN="${LC_MAXLEN:-50}"
COMPUTE_JOB_ID="${LC_COMPUTE_JOB_ID:-}"     # set automatically by lc_3x3.sh
CONFIG_TAG=$(basename "$(dirname "${JSON_PATH}")")
OUTDIR="${LC_OUTDIR:-${USER_DATA}/simflare/runs/connection_length/lc_3x3_${CONFIG_TAG}_${COMPUTE_JOB_ID}}"

# ── environment ───────────────────────────────────────────────────────────────
source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_PATH}"

echo "=== lc_3x3_plot ==="
echo "Host:    $(hostname)"
echo "Date:    $(date)"
echo "JSON:    ${JSON_PATH}"
echo "Vessel:  ${VESSEL}"
echo "outdir:  ${OUTDIR}"
echo ""

# ── plot ──────────────────────────────────────────────────────────────────────
python workflows/connection_length/connection_length_grid_plot.py \
    --json   "${JSON_PATH}" \
    --n_phi  "${N_PHI}"     \
    --vessel "${VESSEL}"    \
    --maxlen "${MAXLEN}"    \
    --res    "${RES}"       \
    --nr     "${NR}"        \
    --nz     "${NZ}"        \
    --nphi   "${NPHI}"      \
    --outdir "${OUTDIR}"

status=$?
echo ""
echo "Done at $(date)  exit=${status}"
exit ${status}
