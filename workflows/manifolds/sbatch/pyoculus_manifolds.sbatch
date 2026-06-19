#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# pyoculus_manifolds (LEGACY/simple) — flux surfaces + X-point manifold legs over
# the half period (3x3), grown with pyoculus Manifold.compute (eigenvector legs).
# Kept for comparison against the newer mk_manifolds/plot_manifolds engine; for
# real manifold structure use workflows/manifolds/sbatch/manifolds.sh instead.
#
# Recommended entry point is the launcher (puts SLURM logs in the run folder):
#   JSON=/data/.../pf_star_flake/design_tmp.json VESSEL=json \
#       bash workflows/manifolds/sbatch/pyoculus_manifolds.sh
#
# Direct submit also works (logs land at runs/manifolds/slurm_%j.* instead):
#   JSON=... VESSEL=json sbatch workflows/manifolds/sbatch/pyoculus_manifolds.sbatch
# ══════════════════════════════════════════════════════════════════════════════
#SBATCH --job-name=pyoculus_legs
#SBATCH --output=/data/common/raffael.wendlinger/simflare/runs/manifolds/slurm_%j.out
#SBATCH --error=/data/common/raffael.wendlinger/simflare/runs/manifolds/slurm_%j.err
#SBATCH --chdir=/data/common/raffael.wendlinger/simflare
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=08:00:00

USER_DATA="/data/common/raffael.wendlinger"
ENV_PATH="${USER_DATA}/envs/simflare"
JSON_PATH="${JSON:?JSON must be set (path to a design JSON with X-points)}"
VESSEL="${VESSEL:-extended}"
N_PHI="${N_PHI:-9}"
N_SURF="${N_SURF:-40}"
R_EXTEND="${R_EXTEND:-2.0}"
EPS="${MAN_EPS:-1e-3}"
NINT="${MAN_NINT:-12}"
NEPS="${MAN_NEPS:-200}"

CONFIG_TAG=$(basename "$(dirname "${JSON_PATH}")")
OUT="${USER_DATA}/simflare/runs/manifolds/${CONFIG_TAG}"
mkdir -p "${OUT}"

source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_PATH}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MPLBACKEND=Agg

echo "=== pyoculus_manifolds === $(date)  host $(hostname)  config ${CONFIG_TAG}"
echo "    out: ${OUT}"
python workflows/manifolds/pyoculus_manifolds.py \
    --json "${JSON_PATH}" --vessel "${VESSEL}" --outdir "${OUT}" \
    --n_phi "${N_PHI}" --n_surf "${N_SURF}" --r_extend "${R_EXTEND}" \
    --tmax "${TMAX:-2e4}" --eps "${EPS}" --nint "${NINT}" --neps "${NEPS}"

status=$?
echo "Job finished with exit code $status"
exit $status
