#!/bin/bash
#SBATCH --job-name=connlen_star_flake
#SBATCH --output=/data/common/raffael.wendlinger/simflare/output/logs/%j/connection_length_star_flake_%j.out
#SBATCH --error=/data/common/raffael.wendlinger/simflare/output/logs/%j/connection_length_star_flake_%j.err
#SBATCH --chdir=/data/common/raffael.wendlinger/simflare
#SBATCH --partition=compute
#SBATCH --ntasks=1
#SBATCH --time=24:00:00

echo "=== connection_length: star_flake (high-res) ==="
echo "Host : $(hostname)"
echo "Date : $(date)"
echo "Dir  : $(pwd)"
echo ""

source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate /data/common/raffael.wendlinger/envs/simflare

echo "Python: $(which python) $(python --version)"
echo ""

python scripts/connection_length.py \
    --json /data/common/raffael.wendlinger/data/star_flake_pre/star_flake.json \
    --res 2048 \
    --nr 512 \
    --nz 512 \
    --nphi 128 \
    --vessel even_bigger_torus

status=$?
echo ""
echo "Job finished with exit code $status"
exit $status
