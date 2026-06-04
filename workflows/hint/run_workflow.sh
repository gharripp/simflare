#!/usr/bin/env bash
set -euo pipefail

# Fully self-contained simsopt-JSON -> free-boundary HINT equilibrium on Pirate.
#
#   JSON --VMEC helper--> wout (fixed-boundary, vacuum) + mgrid (coil field)
#   JSON --simsopt_to_vessel.py--> vessel.dat
#   mgrid    --MKVAC--> vac.nc
#   wout     --MKFLX--> flx.nc          (maps VMEC s onto HINT's R/Z box)
#   vessel   --MKLIM--> limiter.nc
#   vac+flx+lim --HINT (mpirun)--> eq.nc
#
# HINT performs the free-boundary relaxation itself; VMEC only supplies the seed
# flux-surface geometry, so a FIXED-boundary vacuum VMEC is the correct input.
#
# Usage (from the Slurm batch job, which provides the MPI allocation for HINT):
#   JSON=/path/design.json TAG=mycase RUN=/path/run bash run_workflow.sh
#
# Env knobs (with designA-class defaults):
#   GRID box: RMINB RMAXB ZMINB ZMAXB ; resolution MTOR NR NZ NTOR
#   physics : BETA BT0 RSTART ZSTART NSTEP NSTEPB DT_B ; KPROCS
#   VMEC    : VMEC_NPHI/NR/NZ (mgrid res), BETA_PERCENT, IMIN

# simflare layout (Hampton). Unlike Georg's setup, HINT's MKx/hint tools and the
# VMEC python package both live in the SAME conda env (simflare), so ENV_BUILD
# and ENV_VMEC are identical and no mid-workflow env switch is needed.
REPO="${REPO:-/data/common/raffael.wendlinger/simflare}"
HOME_BASE="${HOME_BASE:-/data/common/raffael.wendlinger}"
BIN="${BIN:-${REPO}/ext/hint/bin}"
WF="${WF:-${REPO}/workflows/hint}"
RUN="${RUN:?set RUN to the run directory}"
JSON="${JSON:?set JSON to the simsopt design JSON}"
TAG="${TAG:-case}"

ENV_BUILD="${ENV_BUILD:-${HOME_BASE}/envs/simflare}"           # HINT tools + MKx
ENV_VMEC="${ENV_VMEC:-${HOME_BASE}/envs/simflare}"             # simsopt + vmec
CONDA_INIT="${CONDA_INIT:-/data/common/software/install/miniconda3/etc/profile.d/conda.sh}"
# VMEC helper; accepts both 4-tuple and newer 5-tuple (PeriodicFieldLine axis) JSONs.
VMEC_HELPER="${VMEC_HELPER:-${WF}/run_vmec_from_json.py}"
# star_lite_design is importable from simflare/ext (it's on the env .pth too).
STAR_LITE_PYPATH="${STAR_LITE_PYPATH:-${REPO}/ext}"
# Vessel source: "json" extracts the SDF embedded in the design JSON; otherwise a
# path to a Kisslinger boundary file (R/Z in cm, e.g. data/boundries/*.kisslinger).
VESSEL_FILE="${VESSEL_FILE:-json}"

# grid box (must lie inside the VMEC mgrid box, which is surface +-40%)
MTOR="${MTOR:-2}"; NR="${NR:-128}"; NZ="${NZ:-128}"; NTOR="${NTOR:-64}"
RMINB="${RMINB:-0.30}"; RMAXB="${RMAXB:-0.72}"; ZMINB="${ZMINB:--0.17}"; ZMAXB="${ZMAXB:-0.17}"
# physics
BETA="${BETA:-0.0001}"; BT0="${BT0:-0.0875}"; RSTART="${RSTART:-0.475}"; ZSTART="${ZSTART:-0.0}"
NSTEP="${NSTEP:-20}"; NSTEPB="${NSTEPB:-50}"; DT_B="${DT_B:-0.00002}"; KPROCS="${KPROCS:-4}"
# vmec / mgrid
VMEC_NPHI="${VMEC_NPHI:-128}"; VMEC_NR="${VMEC_NR:-128}"; VMEC_NZ="${VMEC_NZ:-128}"
BETA_PERCENT="${BETA_PERCENT:-0.0}"; IMIN="${IMIN:-0.0}"

# conda's activate.d hooks reference unbound vars (e.g. SYS_SYSROOT); relax -u
# around all conda activations, then restore.
set +u; source "${CONDA_INIT}"; set -u
mkdir -p "${RUN}"; cd "${RUN}"
echo "Run dir: ${PWD}  | JSON: ${JSON}  | tag: ${TAG}"

# --- [1] VMEC (fixed-boundary, vacuum) + mgrid, from the JSON coils/surface ----
echo "=== [1/6] VMEC + mgrid (simsopt) ==="
set +u; conda activate "${ENV_VMEC}"; set -u
export PYTHONPATH="${STAR_LITE_PYPATH}:${PYTHONPATH:-}"
python "${VMEC_HELPER}" "${JSON}" --outdir . --tag "${TAG}" \
  --beta-percent "${BETA_PERCENT}" --imin "${IMIN}" \
  --run-fixed --write-mgrid --nphi "${VMEC_NPHI}" --nr "${VMEC_NR}" --nz "${VMEC_NZ}"

WOUT=$(ls -t wout_${TAG}*.nc 2>/dev/null | head -1)
MGRID="mgrid.${TAG}.nc"
[ -f "${WOUT}" ]  || { echo "ERROR: no wout produced"; exit 1; }
[ -f "${MGRID}" ] || { echo "ERROR: no mgrid produced"; exit 1; }
echo "wout=${WOUT}  mgrid=${MGRID}"

# --- [2] vessel .dat (from the JSON SDF, or a Kisslinger boundary file) ---------
if [ "${VESSEL_FILE}" = "json" ]; then
  echo "=== [2/6] vessel from JSON SDF ==="
  python "${WF}/simsopt_to_vessel.py" "${JSON}" "vessel_${TAG}.dat" \
    --nfp "${MTOR}" --desc-path "${STAR_LITE_PYPATH}"
else
  echo "=== [2/6] vessel from Kisslinger file: ${VESSEL_FILE} ==="
  [ -f "${VESSEL_FILE}" ] || { echo "ERROR: vessel file not found: ${VESSEL_FILE}"; exit 1; }
  python "${WF}/simsopt_to_vessel.py" "${JSON}" "vessel_${TAG}.dat" \
    --nfp "${MTOR}" --kisslinger "${VESSEL_FILE}" --desc-path "${STAR_LITE_PYPATH}"
fi

# --- [3] HINT namelists --------------------------------------------------------
echo "=== [3/6] write HINT inputs ==="
python "${WF}/make_hint_inputs.py" --dir . --tag "${TAG}" \
  --mtor "${MTOR}" --nr "${NR}" --nz "${NZ}" --ntor "${NTOR}" \
  --rminb "${RMINB}" --rmaxb "${RMAXB}" --zminb "${ZMINB}" --zmaxb "${ZMAXB}" \
  --mgrid-file "${MGRID}" --wout-file "${WOUT}" --vessel-file "vessel_${TAG}.dat" \
  --beta "${BETA}" --bt0 "${BT0}" --rstart "${RSTART}" --zstart "${ZSTART}" \
  --nstep "${NSTEP}" --nstepb "${NSTEPB}" --dt-b "${DT_B}" --kprocs "${KPROCS}"

# --- [4-6] MKVAC / MKFLX / MKLIM (serial) then HINT (MPI) -----------------------
set +u; conda activate "${ENV_BUILD}"; set -u
echo "=== [4/6] MKVAC ==="; "${BIN}/mkvac.exe" < mkvac.inp
echo "=== [5/6] MKFLX ==="; "${BIN}/mkflx.exe" < mkflx.inp
echo "=== [5/6] MKLIM ==="; "${BIN}/mklim.exe" < mklim.inp
ls -la vac_${TAG}.nc flx_${TAG}.nc limiter_${TAG}.nc

echo "=== [6/6] HINT ==="
NP="${SLURM_NTASKS:-${KPROCS}}"
mpirun -np "${NP}" "${BIN}/hint.exe" < hint.inp
echo "=== done ==="; ls -la eq_${TAG}.nc
