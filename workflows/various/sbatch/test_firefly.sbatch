#!/bin/bash
#SBATCH --job-name=test_firefly
# Logs co-located with the run output (matches the --outdir below).
#SBATCH --output=/data/common/raffael.wendlinger/simflare/runs/heat_flux/orginal_designs/slurm_%j.out
#SBATCH --error=/data/common/raffael.wendlinger/simflare/runs/heat_flux/orginal_designs/slurm_%j.err
#SBATCH --chdir=/data/common/raffael.wendlinger/simflare
#SBATCH --partition=compute
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=02:00:00

echo "=== test_firefly ==="
echo "Host : $(hostname)"
echo "Date : $(date)"
echo ""

source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate /data/common/raffael.wendlinger/envs/simflare

export PYTHONUNBUFFERED=1

echo "Python: $(which python) $(python --version)"
echo ""

python workflows/heat_flux/test_firefly.py \
    --mmesh  runs/heat_flux/orginal_designs/mmesh.nc \
    --pfc    runs/heat_flux/orginal_designs/pfc.nc \
    --json   /data/common/raffael.wendlinger/data/orginal_designs/designA_after_scaled.json \
    --vessel extended \
    --nparticles 1000 \
    --outdir runs/heat_flux/orginal_designs

status=$?
echo ""
echo "Job finished with exit code $status"
exit $status
