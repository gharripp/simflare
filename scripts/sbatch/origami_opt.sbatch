#!/bin/bash
# ──────────────────────────────────────────────────────────────────────────────
# Origami vessel optimisation — full pipeline
#
# Stages:
#   1. 01_torus_fit.py    co-optimise coils + free TorusSDF (r, R)
#   2. 02_origami_sdf.py  initialise VariableOrigamiTorusSDF and export VTK
#   3. 03_origami_opt.py  co-optimise coils + origami vessel (variable N-gon)
#   4. heat_flux.py       compute heat load proxy; saves heat_load_proxy_*.nc
#   5. plot_heat_flux.py  produce publication figures from saved .nc data
#
# Run from the simflare repo root:
#   sbatch scripts/sbatch/origami_opt.sbatch
#
# If stages 1 or 3 approach the wall-time limit, run them as separate jobs:
#   sbatch scripts/sbatch/origami_opt_stage1.sbatch
#   sbatch --dependency=afterok:<jobid> scripts/sbatch/origami_opt_stage3.sbatch
# ──────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=origami_opt
# Logs go in a self-contained per-run dir (this pipeline has no single config output
# dir — it writes to _origami_opt/output_* and output/heat_flux/<tag>).
#SBATCH --output=/data/common/raffael.wendlinger/simflare/runs/origami_opt/%j/origami_opt_%j.out
#SBATCH --error=/data/common/raffael.wendlinger/simflare/runs/origami_opt/%j/origami_opt_%j.err
#SBATCH --chdir=/data/common/raffael.wendlinger/simflare
#SBATCH --partition=compute
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=72:00:00

set -euo pipefail

USER_DATA="/data/common/raffael.wendlinger"
ENV_PATH="${USER_DATA}/envs/simflare"
ORIGAMI_DIR="${USER_DATA}/simflare/star_lite_design/_origami_opt"
RUN_DIR="${USER_DATA}/simflare/runs/origami_opt/${SLURM_JOB_ID}"

echo "================================================================"
echo "Origami vessel optimisation pipeline"
echo "Job ID  : ${SLURM_JOB_ID}"
echo "Host    : $(hostname)"
echo "Started : $(date)"
echo "================================================================"
echo ""

set +u
source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_PATH}"
set -u

echo "Python  : $(which python) $(python --version 2>&1)"
echo "CPUs    : ${SLURM_CPUS_PER_TASK}"
echo ""

# Let JAX and scipy use all allocated CPUs
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=${SLURM_CPUS_PER_TASK}"

# ── Stage 1: torus fit ────────────────────────────────────────────────────────
echo "── Stage 1: torus fit ──────────────────────────────────────────"
echo "Started : $(date)"
cd "${ORIGAMI_DIR}"
python 01_torus_fit.py
echo "Stage 1 done at $(date)"
echo ""

# Verify Stage 1 produced output before continuing
if [ ! -f "${ORIGAMI_DIR}/output_torus/design_opt_final.json" ]; then
    echo "ERROR: Stage 1 did not produce design_opt_final.json — aborting."
    exit 1
fi

# ── Stage 2: export origami SDF ──────────────────────────────────────────────
echo "── Stage 2: origami SDF export ─────────────────────────────────"
echo "Started : $(date)"
python 02_origami_sdf.py
echo "Stage 2 done at $(date)"
echo ""

# ── Stage 3: origami optimisation ────────────────────────────────────────────
echo "── Stage 3: origami vessel optimisation ────────────────────────"
echo "Started : $(date)"
python 03_origami_opt.py
echo "Stage 3 done at $(date)"
echo ""

if [ ! -f "${ORIGAMI_DIR}/output_origami/design_opt_final.json" ]; then
    echo "ERROR: Stage 3 did not produce design_opt_final.json — aborting."
    exit 1
fi

# ── Stage 4: heat flux calculation ───────────────────────────────────────────
echo "── Stage 4: heat flux calculation ──────────────────────────────"
echo "Started : $(date)"
# Return to repo root so heat_flux.py resolves output/ correctly
cd "${USER_DATA}/simflare"

DESIGN_JSON="${ORIGAMI_DIR}/output_origami/design_opt_final.json"

python workflows/heat_flux/firefly_heat_flux.py \
    --json        "${DESIGN_JSON}" \
    --vessel      json \
    --n0          1e19 \
    --T0          10 \
    --chi         1.0 \
    --nparticles  50000 \
    --nr          128 \
    --nz          128 \
    --nphi        64 \
    --nt          36 \
    --np-mesh     180 \
    --delta-r     0.001 \
    --sol-inner   0.001 \
    --sol-outer   0.003 \
    --phi-ref     0.0 \
    --dphi        0.5 \
    --dl          0.01

echo "Stage 4 done at $(date)"
echo ""

# ── Stage 5: plotting ─────────────────────────────────────────────────────────
echo "── Stage 5: heat flux plotting ─────────────────────────────────"
echo "Started : $(date)"

# Determine the output directory heat_flux.py used (mirrors its config_tag logic)
CONFIG_TAG=$(basename "$(dirname "${DESIGN_JSON}")")
HFLUX_OUT_DIR="${USER_DATA}/simflare/output/heat_flux/${CONFIG_TAG}"

python "${ORIGAMI_DIR}/plot_heat_flux.py" \
    --hflux-dir "${HFLUX_OUT_DIR}" \
    --json      "${DESIGN_JSON}"

echo "Stage 5 done at $(date)"
echo ""

# ── Summary ───────────────────────────────────────────────────────────────────
echo "================================================================"
echo "Pipeline complete at $(date)"
echo "Optimised design  : ${DESIGN_JSON}"
echo "Heat flux output  : ${HFLUX_OUT_DIR}"
echo "Log               : ${RUN_DIR}/origami_opt_${SLURM_JOB_ID}.out"
echo "================================================================"
