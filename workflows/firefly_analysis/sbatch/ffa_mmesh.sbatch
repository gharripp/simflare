#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# ffa_mmesh — build the shared FIREFLY mesh (mmesh.nc + pfc.nc) and the 3×3 plot.
# This is the expensive shared step (flux-tube field-line tracing); all other
# firefly_analysis jobs depend on it and reuse the cached mmesh.nc / pfc.nc.
# Unstructured mmesh generation is SERIAL-ONLY in this FLARE build, so this runs as
# one task with many CPU threads (OMP).  Submit via firefly_analysis.sh.
# ══════════════════════════════════════════════════════════════════════════════
#SBATCH --job-name=ffa_mmesh
#SBATCH --output=/data/common/raffael.wendlinger/simflare/runs/firefly_analysis/ffa_%j/slurm_mmesh_%j.out
#SBATCH --error=/data/common/raffael.wendlinger/simflare/runs/firefly_analysis/ffa_%j/slurm_mmesh_%j.err
#SBATCH --chdir=/data/common/raffael.wendlinger/simflare
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=06:00:00

USER_DATA="/data/common/raffael.wendlinger"
ENV_PATH="${USER_DATA}/envs/simflare"
JSON_PATH="${JSON:?JSON must be set}"
VESSEL="${VESSEL:-json}"
OUTDIR="${OUTDIR:?OUTDIR must be set}"
NR="${NR:-128}"; NZ="${NZ:-128}"; NPHI="${NPHI:-64}"
NT="${NT:-90}"; NP="${NP:-180}"; DR="${DR:-0.005}"
PHI_REF="${PHI_REF:-0.0}"
INNER_FRAC="${INNER_FRAC:-0.90}"; INNER_GAP_FRAC="${INNER_GAP_FRAC:-0.03}"
POINCARE_SEEDS="${POINCARE_SEEDS:-16}"; POINCARE_TRANS="${POINCARE_TRANS:-50}"

source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_PATH}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MPLBACKEND=Agg

echo "=== ffa_mmesh === $(date)  host $(hostname)"
echo "JSON=${JSON_PATH}  VESSEL=${VESSEL}  mgrid=${NR}x${NZ}x${NPHI}  mesh: nt=${NT} np=${NP} dr=${DR}"
echo "inner boundary: Poincaré probe (phi_ref=${PHI_REF}, if=${INNER_FRAC}, igf=${INNER_GAP_FRAC})  seeds=${POINCARE_SEEDS} trans=${POINCARE_TRANS}  (serial mgen)"

python workflows/firefly_analysis/mmesh_3x3.py \
    --json "${JSON_PATH}" --vessel "${VESSEL}" --outdir "${OUTDIR}" \
    --nr "${NR}" --nz "${NZ}" --nphi "${NPHI}" \
    --nt "${NT}" --np-mesh "${NP}" --delta-r "${DR}" \
    --phi-ref "${PHI_REF}" \
    --inner-frac "${INNER_FRAC}" --inner-gap-frac "${INNER_GAP_FRAC}" \
    --n-poincare-seeds "${POINCARE_SEEDS}" --n-poincare-trans "${POINCARE_TRANS}"

status=$?
echo "Done $(date) exit=${status}"
exit ${status}
