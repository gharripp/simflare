#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# pyoculus manifolds — flux surfaces + X-point manifold legs over the half period
# (3x3).  Pure simsopt + pyoculus (no mgrid/FLARE).  Only JSON is required; the
# run dir derives from the design folder name -> runs/pyoculus/<config>/.
#
# Recommended entry point is the launcher (puts SLURM logs in the run folder):
#   JSON=/data/.../pf_star_flake/design_tmp.json VESSEL=json \
#       bash workflows/pyoculus/sbatch/manifolds.sh
#
# Direct submit also works (logs land at runs/pyoculus/slurm_%j.* instead):
#   JSON=... VESSEL=json sbatch workflows/pyoculus/sbatch/manifolds.sbatch
# ══════════════════════════════════════════════════════════════════════════════
#SBATCH --job-name=pyoculus_manifolds
#SBATCH --output=/data/common/raffael.wendlinger/simflare/runs/pyoculus/slurm_%j.out
#SBATCH --error=/data/common/raffael.wendlinger/simflare/runs/pyoculus/slurm_%j.err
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
NINT="${MAN_NINT:-10}"
NEPS="${MAN_NEPS:-80}"

CONFIG_TAG=$(basename "$(dirname "${JSON_PATH}")")
OUT="${USER_DATA}/simflare/runs/pyoculus/${CONFIG_TAG}"
mkdir -p "${OUT}"

source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_PATH}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MPLBACKEND=Agg

echo "=== pyoculus_manifolds === $(date)  host $(hostname)  config ${CONFIG_TAG}"
echo "    out: ${OUT}"
python workflows/pyoculus/manifolds_3x3.py \
    --json "${JSON_PATH}" --vessel "${VESSEL}" --outdir "${OUT}" \
    --n_phi "${N_PHI}" --n_surf "${N_SURF}" --r_extend "${R_EXTEND}" \
    --tmax "${TMAX:-2e4}" --eps "${EPS}" --nint "${NINT}" --neps "${NEPS}"

status=$?
echo "Job finished with exit code $status"
exit $status
