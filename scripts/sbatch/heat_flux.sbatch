#!/bin/bash
#SBATCH --job-name=heat_flux
# Logs co-located with the run output. heat_flux.py writes to runs/heat_flux/<config_tag>;
# config_tag = basename(dirname(JSON)) = jellyfish. Update the path if --json changes.
#SBATCH --output=/data/common/raffael.wendlinger/simflare/runs/heat_flux/jellyfish/slurm_%j.out
#SBATCH --error=/data/common/raffael.wendlinger/simflare/runs/heat_flux/jellyfish/slurm_%j.err
#SBATCH --chdir=/data/common/raffael.wendlinger/simflare
#SBATCH --partition=compute
# FLARE's mmesh generator uses MPI (not OpenMP): ntasks controls the speedup.
# heat_flux.py detects SLURM_NTASKS and launches srun for the mmesh step.
# The rest of the pipeline (mgrid, set_pfc, heat_load_proxy, plots) is serial.
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --time=24:00:00

echo "=== heat_flux ==="
echo "Host : $(hostname)"
echo "Date : $(date)"
echo "Dir  : $(pwd)"
echo ""

source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate /data/common/raffael.wendlinger/envs/simflare

export PYTHONUNBUFFERED=1
# FLARE mmesh generator: MPI parallelism via SLURM_NTASKS (heat_flux.py calls srun internally)
# heat_load_proxy: single-threaded Fortran Monte Carlo — no OpenMP speedup available
echo "Python: $(which python) $(python --version)"
echo "SLURM_NTASKS: ${SLURM_NTASKS}  (MPI ranks for mmesh generation)"
echo ""

# Per Heinke Frerichs: nt controls bisection depth (nt=36 → 2.5° min interval).
# np-mesh=60 and delta-r=0.005 give a coarser mesh (~80-150K tubes) suitable for
# heat load proxy calculations without excessive memory or run time.

python workflows/heat_flux/firefly_heat_flux.py \
    --json /data/common/raffael.wendlinger/data/jellyfish/singular.json \
    --vessel json \
    --n0 1e19 \
    --T0 10 \
    --chi 1.0 \
    --nparticles 50000 \
    --nr 128 \
    --nz 128 \
    --nphi 64 \
    --nt 36 \
    --np-mesh 60 \
    --delta-r 0.005 \
    --sol-inner 0.001 \
    --sol-outer 0.003 \
    --phi-ref 0.0 \
    --rinc 0.0 \
    --dphi 0.5 \
    --dl 0.01

status=$?
echo ""
echo "Job finished with exit code $status"
exit $status
