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
#   eq.nc    --hint_3x3.py--> hint_3x3_<P|B>.png   (3x3 cross-section plots)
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
#   vessel  : VESSEL_FILE ("json" = JSON SDF, or a .kisslinger path)
#   domain  : BOX ("vessel" = fit grid+mgrid to the vessel walls [default];
#             "manual" = use RMINB/RMAXB/ZMINB/ZMAXB + LCFS±40% mgrid)
#   plots   : PLOT (1/0), QUANTITIES ("P B …"), N_PHI, POINCARE (1/0)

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

set +u; conda activate "${ENV_VMEC}"; set -u
export PYTHONPATH="${STAR_LITE_PYPATH}:${PYTHONPATH:-}"

# --- [1] vessel .dat (built first so its bbox can size the simulation domain) ---
if [ "${VESSEL_FILE}" = "json" ]; then
  echo "=== [1/7] vessel from JSON SDF ==="
  python "${WF}/simsopt_to_vessel.py" "${JSON}" "vessel_${TAG}.dat" \
    --nfp "${MTOR}" --desc-path "${STAR_LITE_PYPATH}" --bounds-out "vessel_${TAG}.bounds"
else
  echo "=== [1/7] vessel from Kisslinger file: ${VESSEL_FILE} ==="
  [ -f "${VESSEL_FILE}" ] || { echo "ERROR: vessel file not found: ${VESSEL_FILE}"; exit 1; }
  python "${WF}/simsopt_to_vessel.py" "${JSON}" "vessel_${TAG}.dat" \
    --nfp "${MTOR}" --kisslinger "${VESSEL_FILE}" --desc-path "${STAR_LITE_PYPATH}" \
    --bounds-out "vessel_${TAG}.bounds"
fi

# --- domain box: fit to the vessel walls (default) or use manual RMINB/... ------
# BOX=vessel  : HINT grid box = vessel bbox + PAD_BOX; mgrid = box + PAD_MGRID, so
#               the equilibrium is computed over the whole vessel interior and the
#               vac field (mgrid) covers it. BOX=manual keeps the RMINB/... knobs
#               and the LCFS±40% mgrid (designA-style small box).
BOX="${BOX:-vessel}"
MGRID_ARGS=""
if [ "${BOX}" = "vessel" ]; then
  BOUNDS=$(python - "vessel_${TAG}.bounds" <<'PY'
import sys
vrmin, vrmax, vzmin, vzmax = map(float, open(sys.argv[1]).read().split())
Rs, Zs = vrmax - vrmin, vzmax - vzmin
pad_box, pad_mg = 0.03, 0.08            # fractional pad of the bbox span
br0 = max(1e-3, vrmin - pad_box*Rs); br1 = vrmax + pad_box*Rs
bz0 = vzmin - pad_box*Zs;            bz1 = vzmax + pad_box*Zs
mr0 = max(1e-3, vrmin - pad_mg*Rs);  mr1 = vrmax + pad_mg*Rs
mz0 = vzmin - pad_mg*Zs;             mz1 = vzmax + pad_mg*Zs
print(f"{br0:.8e} {br1:.8e} {bz0:.8e} {bz1:.8e} {mr0:.8e} {mr1:.8e} {mz0:.8e} {mz1:.8e}")
PY
)
  read RMINB RMAXB ZMINB ZMAXB MGR_RMIN MGR_RMAX MGR_ZMIN MGR_ZMAX <<<"${BOUNDS}"
  [ -n "${ZMAXB:-}" ] || { echo "ERROR: could not derive vessel-fitted box"; exit 1; }
  # Use --flag=value: argparse won't accept a negative value in sci-notation
  # (e.g. -3.0e-01) as a separate token (its number regex misses the exponent).
  MGRID_ARGS="--rmin=${MGR_RMIN} --rmax=${MGR_RMAX} --zmin=${MGR_ZMIN} --zmax=${MGR_ZMAX}"
  echo "=== domain: fitted to vessel  HINT box R[${RMINB},${RMAXB}] Z[${ZMINB},${ZMAXB}]"
  echo "                              mgrid    R[${MGR_RMIN},${MGR_RMAX}] Z[${MGR_ZMIN},${MGR_ZMAX}]"
else
  echo "=== domain: manual box R[${RMINB},${RMAXB}] Z[${ZMINB},${ZMAXB}] (mgrid = LCFS±40%) ==="
fi

# --- [2] VMEC (fixed-boundary, vacuum) + mgrid, from the JSON coils/surface -----
echo "=== [2/7] VMEC + mgrid (simsopt) ==="
python "${VMEC_HELPER}" "${JSON}" --outdir . --tag "${TAG}" \
  --beta-percent "${BETA_PERCENT}" --imin "${IMIN}" \
  --run-fixed --write-mgrid --nphi "${VMEC_NPHI}" --nr "${VMEC_NR}" --nz "${VMEC_NZ}" \
  ${MGRID_ARGS}

WOUT=$(ls -t wout_${TAG}*.nc 2>/dev/null | head -1)
MGRID="mgrid.${TAG}.nc"
[ -f "${WOUT}" ]  || { echo "ERROR: no wout produced"; exit 1; }
[ -f "${MGRID}" ] || { echo "ERROR: no mgrid produced"; exit 1; }
echo "wout=${WOUT}  mgrid=${MGRID}"

# --- [3] HINT namelists --------------------------------------------------------
echo "=== [3/7] write HINT inputs ==="
# --flag=value for the box/start args: ZMINB (and possibly ZSTART) are negative
# and may be in sci-notation, which argparse won't take as a separate token.
python "${WF}/make_hint_inputs.py" --dir . --tag "${TAG}" \
  --mtor "${MTOR}" --nr "${NR}" --nz "${NZ}" --ntor "${NTOR}" \
  --rminb="${RMINB}" --rmaxb="${RMAXB}" --zminb="${ZMINB}" --zmaxb="${ZMAXB}" \
  --mgrid-file "${MGRID}" --wout-file "${WOUT}" --vessel-file "vessel_${TAG}.dat" \
  --beta="${BETA}" --bt0 "${BT0}" --rstart="${RSTART}" --zstart="${ZSTART}" \
  --nstep "${NSTEP}" --nstepb "${NSTEPB}" --dt-b="${DT_B}" --kprocs "${KPROCS}"

# --- [4-6] MKVAC / MKFLX / MKLIM (serial) then HINT (MPI) -----------------------
set +u; conda activate "${ENV_BUILD}"; set -u
echo "=== [4/7] MKVAC ==="; "${BIN}/mkvac.exe" < mkvac.inp
echo "=== [5/7] MKFLX ==="; "${BIN}/mkflx.exe" < mkflx.inp
echo "=== [5b/7] MKLIM ==="; "${BIN}/mklim.exe" < mklim.inp
ls -la vac_${TAG}.nc flx_${TAG}.nc limiter_${TAG}.nc

echo "=== [6/7] HINT ==="
NP="${SLURM_NTASKS:-${KPROCS}}"
mpirun -np "${NP}" "${BIN}/hint.exe" < hint.inp
echo "HINT done"; ls -la eq_${TAG}.nc

# --- [7] 3x3 cross-section plots of the equilibrium ----------------------------
# Always part of the pipeline. PLOT=0 skips; QUANTITIES ⊆ {P B B_R B_phi B_Z}.
# Plotting failures are non-fatal — the equilibrium eq_*.nc is the primary output.
if [ "${PLOT:-1}" != "0" ]; then
  echo "=== [7/7] 3x3 plots ==="
  export MPLBACKEND=Agg
  # field-quantity panels (P, |B|, …)
  for q in ${QUANTITIES:-P B}; do
    python "${WF}/hint_3x3.py" --run-dir "${RUN}" --quantity "${q}" --n-phi "${N_PHI:-9}" \
      || echo "WARNING: 3x3 plot for ${q} failed"
  done
  # Poincaré flux-surface panels (field-line tracing). POINCARE=0 to skip.
  if [ "${POINCARE:-1}" != "0" ]; then
    # --run-dir holds the copied design JSON → optimization-surface overlay is auto-found.
    python "${WF}/hint_poincare_3x3.py" --run-dir "${RUN}" --n-phi "${N_PHI:-9}" \
      --n-seeds-r "${PC_SEEDS_R:-60}" --n-seeds-outer "${PC_SEEDS_OUTER:-40}" \
      --n-turns "${PC_TURNS:-400}" --nproc "${PC_NPROC:-${SLURM_NTASKS:-4}}" \
      || echo "WARNING: Poincaré plot failed"
  fi
  ls -la "${RUN}"/hint_3x3_*.png "${RUN}"/hint_poincare_3x3.png 2>/dev/null || true
fi
echo "=== done ==="
