#!/bin/bash
#SBATCH --job-name=heat_flux
#SBATCH --output=/data/common/raffael.wendlinger/simflare/output/logs/%j/heat_flux_%j.out
#SBATCH --error=/data/common/raffael.wendlinger/simflare/output/logs/%j/heat_flux_%j.err
#SBATCH --chdir=/data/common/raffael.wendlinger/simflare
#SBATCH --partition=compute
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=08:00:00

echo "=== heat_flux ==="
echo "Host : $(hostname)"
echo "Date : $(date)"
echo "Dir  : $(pwd)"
echo ""

source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate /data/common/raffael.wendlinger/envs/simflare

echo "Python: $(which python) $(python --version)"
echo ""

python scripts/heat_flux.py \
    --json /data/common/raffael.wendlinger/data/star_flake/star_flake.json \
    --vessel json \
    --n0 1e19 \
    --T0 10 \
    --chi 1.0 \
    --nparticles 10000 \
    --nr 128 \
    --nz 128 \
    --nphi 64 \
    --nt 36 \
    --np-mesh 180 \
    --delta-r 0.001 \
    --sol-inner 0.001 \
    --sol-outer 0.003 \
    --phi-ref 0.0 \
    --dphi 2.5 \
    --dl 0.01 \
    --vessel even_bigger_torus

status=$?
echo ""
echo "Job finished with exit code $status"
exit $status
