#!/bin/bash
#SBATCH --job-name=connlen_star_flake
# Logs co-located with the run output. connection_length.py writes to
# output/connection_length/<config_tag>; config_tag = basename(dirname(JSON)) = star_flake_pre.
# Update the path below if the --json argument changes.
#SBATCH --output=/data/common/raffael.wendlinger/simflare/output/connection_length/star_flake_pre/slurm_%j.out
#SBATCH --error=/data/common/raffael.wendlinger/simflare/output/connection_length/star_flake_pre/slurm_%j.err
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

python workflows/connection_length/connection_length.py \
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
