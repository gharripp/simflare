#!/usr/bin/env bash
set -euo pipefail

# End-to-end free-boundary HINT workflow for a simsopt design on Pirate.
#
#   simsopt JSON --simsopt_to_mgrid.py--> mgrid.nc
#   mgrid.nc     --MKVAC--> vac.nc
#   wout.nc      --MKFLX--> flx.nc
#   vessel.dat   --MKLIM--> limiter.nc
#   vac+flx+lim  --HINT (mpirun)--> eq.nc
#
# The preprocessing tools (MKVAC/MKFLX/MKLIM) are serial; HINT is MPI. This
# script runs the serial steps inline and is meant to be invoked from the
# Slurm batch job (batchjob_designA.pirate), which provides the MPI allocation
# for the final HINT step.

REPO="${REPO:-/data/common/raffael.wendlinger/simflare}"
BIN="${BIN:-${REPO}/ext/hint/bin}"
WF="${WF:-${REPO}/workflows/hint}"
RUN="${RUN:-${WF}/run_designA}"
ENV_PATH="${ENV_PATH:-/data/common/raffael.wendlinger/envs/simflare}"
CONDA_INIT="${CONDA_INIT:-/data/common/software/install/miniconda3/etc/profile.d/conda.sh}"

# conda's activate.d hooks reference unbound vars (e.g. SYS_SYSROOT); relax -u.
set +u; source "${CONDA_INIT}"; conda activate "${ENV_PATH}"; set -u

cd "${RUN}"
echo "Run dir: ${PWD}"

echo "=== [1/4] MKVAC (mgrid -> vac) ==="
"${BIN}/mkvac.exe" < mkvac.inp
echo "=== [2/4] MKFLX (wout -> flx) ==="
"${BIN}/mkflx.exe" < mkflx.inp
echo "=== [3/4] MKLIM (vessel -> limiter) ==="
"${BIN}/mklim.exe" < mklim.inp

echo "=== preprocessing outputs ==="
ls -la vac_*.nc flx_*.nc limiter_*.nc

echo "=== [4/4] HINT ==="
NP="${SLURM_NTASKS:-4}"
mpirun -np "${NP}" "${BIN}/hint.exe" < hint.inp
echo "=== HINT done ==="
ls -la eq_*.nc
