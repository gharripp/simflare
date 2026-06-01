#!/bin/bash
#SBATCH --job-name=3x3_Lc_data
# Logs co-located with the run output. connection_length_grid.py writes per-config
# subdirs under output/connection_length_grid/; this job spans the whole dataset, so
# its logs go in a job-scoped subdir at that base.
#SBATCH --output=/data/common/raffael.wendlinger/simflare/output/connection_length_grid/grid_%j/slurm_%j.out
#SBATCH --error=/data/common/raffael.wendlinger/simflare/output/connection_length_grid/grid_%j/slurm_%j.err
#SBATCH --chdir=/data/common/raffael.wendlinger/simflare
#SBATCH --partition=compute
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=9
#SBATCH --time=96:00:00

echo "=== connection_length_grid: multiprocessing 9-worker phi-slice grid ==="
echo "Host  : $(hostname)"
echo "Date  : $(date)"
echo "Dir   : $(pwd)"
echo "CPUs  : $SLURM_CPUS_PER_TASK"
echo ""

source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate /data/common/raffael.wendlinger/envs/simflare

echo "Python: $(which python) $(python --version)"
echo ""

python workflows/connection_length/connection_length_grid.py \
    --dataset /data/common/raffael.wendlinger/data/archive_may13/all_in_one_array/output \
    --vessel extended \
    --res 512 \
    --nr 256 \
    --nz 256 \
    --nphi 128 \
    --maxlen 100 \
    --no_skip

status=$?
echo ""
echo "Job finished with exit code $status"
exit $status
