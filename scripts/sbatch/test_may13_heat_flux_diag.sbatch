#!/bin/bash
#SBATCH --job-name=may13_hf_diag
#SBATCH --output=/data/common/georg.harrer/simflare/output/logs/may13_hf_diag_%j.out
#SBATCH --error=/data/common/georg.harrer/simflare/output/logs/may13_hf_diag_%j.err
#SBATCH --chdir=/data/common/georg.harrer/simflare
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00

set -eo pipefail

source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate /data/common/raffael.wendlinger/envs/simflare

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MPLBACKEND=Agg

JSON=${JSON:-/data/common/georg.harrer/simflare_test_data/may13_single_hfdiag/design_opt_final.json}
NPARTICLES=${NPARTICLES:-5000}
NR=${NR:-64}
NZ=${NZ:-64}
NPHI=${NPHI:-32}
NT=${NT:-180}
NP_MESH=${NP_MESH:-90}
DELTA_R=${DELTA_R:-0.001}
SOL_INNER=${SOL_INNER:-0.001}
SOL_OUTER=${SOL_OUTER:-0.003}
PHI_REF=${PHI_REF:-0.0}
DPHI=${DPHI:-1.0}
DL=${DL:-0.02}

echo "Host: $(hostname)"
echo "Date: $(date)"
echo "Python: $(which python)"
echo "JSON: ${JSON}"

python scripts/heat_flux_diagnostic.py \
    --json "${JSON}" \
    --vessel json \
    --n0 1e19 \
    --T0 10 \
    --chi 1.0 \
    --nparticles "${NPARTICLES}" \
    --nr "${NR}" \
    --nz "${NZ}" \
    --nphi "${NPHI}" \
    --nt "${NT}" \
    --np-mesh "${NP_MESH}" \
    --delta-r "${DELTA_R}" \
    --sol-inner "${SOL_INNER}" \
    --sol-outer "${SOL_OUTER}" \
    --phi-ref "${PHI_REF}" \
    --dphi "${DPHI}" \
    --dl "${DL}" \
    --rinc 0.0
