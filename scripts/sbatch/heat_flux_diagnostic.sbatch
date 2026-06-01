#!/bin/bash
#SBATCH --job-name=heat_flux_diag
# Logs co-located with the run output. heat_flux_diagnostic.py writes to runs/heat_flux/<config_tag>;
# config_tag = basename(dirname(JSON)) = orginal_designs. Update the path if --json changes.
#SBATCH --output=/data/common/raffael.wendlinger/simflare/runs/heat_flux/orginal_designs/slurm_%j.out
#SBATCH --error=/data/common/raffael.wendlinger/simflare/runs/heat_flux/orginal_designs/slurm_%j.err
#SBATCH --chdir=/data/common/raffael.wendlinger/simflare
#SBATCH --partition=compute
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=08:00:00

echo "=== heat_flux_diagnostic ==="
echo "Host : $(hostname)"
echo "Date : $(date)"
echo "Dir  : $(pwd)"
echo ""

source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate /data/common/raffael.wendlinger/envs/simflare

# Force Python to flush print() immediately (so messages appear in .out even if FLARE crashes)
export PYTHONUNBUFFERED=1

echo "Python: $(which python) $(python --version)"
echo ""

# Per Heinke Frerichs: x-like cells in shear/chaos regions are expected and handled
# by toroidal bisection.  The failure mode is "no further bisection possible", which
# means the minimum bisection interval (= 90deg / nt) is still too coarse.
# Fix: increase --nt so the minimum interval reaches ~0.5 deg (Heinke: "has always
# worked well for me").  With nt=36 the minimum is 2.5 deg; nt=180 gives 0.5 deg.
# Secondary knobs if it still fails: vary --np-mesh (lower = fewer poloidal cells
# that can go non-convex) and --delta-r (thinner layers).

python workflows/heat_flux/heat_flux_diagnostic.py \
    --json /data/common/raffael.wendlinger/data/orginal_designs/designA_after_scaled.json \
    --vessel extended \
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
    --dphi 0.5 \
    --dl 0.01 \
    --rinc 0.0

status=$?
echo ""
echo "Job finished with exit code $status"
exit $status
