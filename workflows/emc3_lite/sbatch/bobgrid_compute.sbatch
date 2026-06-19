#!/bin/bash
#SBATCH --job-name=emc3l_bobgrid
#SBATCH --chdir=/data/common/raffael.wendlinger/simflare
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
# Driven by env vars exported from bobgrid.sh (JSON, VESSEL_ARG, RUN_DIR, NR/NZ/NF,
# STAGE, PROBE_RMIN/RMAX, EXTRA). The launcher overrides --job-name/--output so the
# config tag appears in both; submit it via `bash bobgrid.sh`, not directly.

# NB: no `set -u` — conda's gcc-toolchain (de)activation scripts reference unbound
# vars and would abort the job during `conda activate`.
set -eo pipefail

ENV_PATH="/data/common/raffael.wendlinger/envs/emsimflare"   # EMC3-Lite env
source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_PATH}"

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1

JSON="${JSON:?JSON must be set (launch via bobgrid.sh)}"
VESSEL_ARG="${VESSEL_ARG:-json}"
RUN_DIR="${RUN_DIR:?RUN_DIR must be set (launch via bobgrid.sh)}"
NR="${NR:-128}"; NZ="${NZ:-128}"; NF="${NF:-64}"
STAGE="${STAGE:-all}"
PROBE_RMIN="${PROBE_RMIN:-45}"; PROBE_RMAX="${PROBE_RMAX:-62}"
EXTRA="${EXTRA:-}"

CONFIG_NAME="$(basename "${JSON%.*}")"      # .gou stem written by the prep
GOU="${RUN_DIR}/VAC_FIELDS/${CONFIG_NAME}.gou"
VESSEL_K="${RUN_DIR}/WALL_DIV/vessel.kisslinger"

echo "=== bobgrid $(basename "${RUN_DIR}") : stage=${STAGE} ==="
echo "    host=$(hostname)  jobid=${SLURM_JOB_ID:-none}  $(date)"

# ── Step 1: generate the .gou field + vessel from the JSON (prepare-only) ────────
# Reuses the EMC3-Lite field/vessel preparation (load design -> condition B ->
# write Gourdon .gou -> vessel.kisslinger). --no-run stops before basemesh/MESH.
echo ">>> [1/2] field + vessel prep from JSON (NR=${NR} NZ=${NZ} NF=${NF})"
python workflows/emc3_lite/emc3_lite_designA_test.py \
    --json "${JSON}" --vessel "${VESSEL_ARG}" --run-dir "${RUN_DIR}" \
    --no-run --nr "${NR}" --nz "${NZ}" --nf "${NF}"

[[ -f "${GOU}" ]]      || { echo "ERROR: prep did not produce ${GOU}" >&2; exit 1; }
[[ -f "${VESSEL_K}" ]] || { echo "ERROR: prep did not produce ${VESSEL_K}" >&2; exit 1; }

# ── Step 2: external bobgrid pipeline on the generated field + vessel ────────────
echo ">>> [2/2] bobgrid pipeline (stage=${STAGE})"
python workflows/emc3_lite/emc3_lite_bobgrid.py \
    --json "${JSON}" --gou "${GOU}" --vessel "${VESSEL_K}" --run-dir "${RUN_DIR}" \
    --stage "${STAGE}" --probe-rmin "${PROBE_RMIN}" --probe-rmax "${PROBE_RMAX}" ${EXTRA}

status=$?
echo "Done $(date) exit=${status}"
exit ${status}
