#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# ballooning.sh — submit the simsopt-JSON → local ideal ballooning stability scan
#                 for one design, as a single Slurm job.
#
# Pipeline (ballooning.sbatch, all into ONE run dir):
#   [1/2] VMEC   — fixed-boundary, finite-beta wout from the JSON (only if a wout
#                  isn't already cached in the run dir, or WOUT= is given)
#   [2/2] scan   — Boozer transform (booz_xform) + per-surface 1-D FEM ballooning
#                  eigenproblem → lambda_max(s)   (ext/ballooning, "Nikita-style")
#
# Engines: VMEC = ext/vmec2000 (vmec py pkg) via workflows/hint/run_vmec_from_json.py;
#          scan = ext/ballooning/run_vmec_ballooning_scan.py (needs booz_xform —
#          install once with: bash ext/ballooning/install_booz_xform.sh).
# Everything runs in the single `simflare` conda env.
#
# NOTE (convention deviation): the compute CLI lives in ext/ballooning/, not under
#   workflows/ballooning/, because the user asked for the raw vendored code to live
#   in ext/. The job puts ext/ballooning/ on PYTHONPATH so its imports resolve.
#
# Usage (from repo root) — JSON is REQUIRED, no default:
#   JSON=/data/common/raffael.wendlinger/data/pf_star_flake/pf_star_flake.json \
#       bash workflows/ballooning/sbatch/ballooning.sh
#
# Common overrides (env vars):
#   BETA_PERCENT=0.01    # VMEC pressure seed [%] → default plasma beta = 0.0001 (0.01%),
#                        # appropriate for STAR_LITE's low-field / low-density regime.
#                        # ballooning is pressure-driven, so this MUST be > 0 for a
#                        # meaningful scan (vacuum = stable). NOTE: STAR_LITE-specific —
#                        # set a reactor-appropriate (much higher, several %) value for
#                        # other devices.
#   IMIN=0.0             # VMEC toroidal-current seed [A] — sets the current profile,
#                        # INDEPENDENT of beta (default 0 = current-free equilibrium)
#   P0=<Pa>              # override the wout's pressure scale passed to the scan
#                        # (sets --p0; otherwise the scan uses the wout's presf[0])
#   WOUT=<path.nc>       # use this finite-pressure wout directly and SKIP VMEC
#   SMOKE=1              # quick low-res scan (mboz/nboz 12, nturn 2, ns 3,
#                        # nalpha 2, nalpha0 3) for a login-class smoke test
#   MBOZ=24 NBOZ=24      # Boozer resolution
#   NTURN=8              # field-line length [poloidal turns]
#   NS=11 S_MIN=0.05 S_MAX=0.95          # flux-surface scan
#   NALPHA=8 NALPHA0=7                    # field-line label sampling
#   TIME=12:00:00 MEM=64G CPUS=32        # Slurm walltime / memory / threads
#
# Run dir: runs/ballooning/<json_folder>, e.g. for the JSON above →
#   runs/ballooning/pf_star_flake
# ══════════════════════════════════════════════════════════════════════════════

set -euo pipefail
cd /data/common/raffael.wendlinger/simflare

REPO_ROOT="/data/common/raffael.wendlinger/simflare"
DATA_DIR="/data/common/raffael.wendlinger/data"

# ── required input ──────────────────────────────────────────────────────────────
if [[ -z "${JSON:-}" ]]; then
    echo "ERROR: JSON must be set (path to the design JSON)." >&2
    echo "  e.g. JSON=${DATA_DIR}/pf_star_flake/pf_star_flake.json bash $0" >&2
    exit 1
fi
if [[ ! -f "${JSON}" ]]; then
    echo "ERROR: JSON not found: ${JSON}" >&2
    exit 1
fi

# ── VMEC seed + scan knobs (defaults match Georg's production set) ───────────────
export JSON
export BETA_PERCENT="${BETA_PERCENT:-0.01}"  # plasma beta=0.0001 (0.01%); STAR_LITE low-field/low-density — raise for reactors
export IMIN="${IMIN:-0.0}"
export WOUT="${WOUT:-}"               # empty → build/reuse wout from JSON
export P0="${P0:-}"                   # empty → scan uses the wout's presf[0]

if [[ "${SMOKE:-0}" == "1" ]]; then
    export MBOZ="${MBOZ:-12}" NBOZ="${NBOZ:-12}" NTURN="${NTURN:-2}"
    export NS="${NS:-3}" S_MIN="${S_MIN:-0.2}" S_MAX="${S_MAX:-0.8}"
    export NALPHA="${NALPHA:-2}" NALPHA0="${NALPHA0:-3}"
else
    export MBOZ="${MBOZ:-24}" NBOZ="${NBOZ:-24}" NTURN="${NTURN:-8}"
    export NS="${NS:-11}" S_MIN="${S_MIN:-0.05}" S_MAX="${S_MAX:-0.95}"
    export NALPHA="${NALPHA:-8}" NALPHA0="${NALPHA0:-7}"
fi

# ── Slurm-level knobs ────────────────────────────────────────────────────────────
TIME="${TIME:-12:00:00}"
MEM="${MEM:-64G}"
CPUS="${CPUS:-32}"

# ── run dir: config tag auto-derived from the JSON's parent folder ───────────────
CONFIG_TAG="$(basename "$(dirname "${JSON}")")"
export CONFIG_TAG
RUN_REL="runs/ballooning/${CONFIG_TAG}"
RUN_DIR="${REPO_ROOT}/${RUN_REL}"
LOG_DIR="${RUN_DIR}/logs"
export RUN_DIR
mkdir -p "${LOG_DIR}"

# keep a copy of the design JSON at the run-folder root (provenance)
cp -f "${JSON}" "${RUN_DIR}/$(basename "${JSON}")"

echo "═══════════════════════════════════════════════════════════════"
echo " Ballooning stability scan launcher"
echo "═══════════════════════════════════════════════════════════════"
echo " Date    : $(date)"
echo " JSON    : ${JSON}"
echo " Config  : ${CONFIG_TAG}"
echo " Run dir : ${RUN_REL}"
echo " VMEC    : beta=${BETA_PERCENT}%  imin=${IMIN}  ${WOUT:+(WOUT override: ${WOUT})}"
echo " Scan    : mboz=${MBOZ} nboz=${NBOZ} nturn=${NTURN} ns=${NS} s=[${S_MIN},${S_MAX}]"
echo "           nalpha=${NALPHA} nalpha0=${NALPHA0} ${P0:+p0=${P0} Pa}${SMOKE:+ SMOKE}"
echo " Slurm    : time=${TIME} mem=${MEM} cpus=${CPUS}"
echo "═══════════════════════════════════════════════════════════════"
echo ""

# ── submit: one job running ballooning.sbatch (inherits this env via --export=ALL)
JID=$(sbatch --parsable \
    --job-name=balloon_${CONFIG_TAG} \
    --output="${LOG_DIR}/balloon_%j.out" \
    --error="${LOG_DIR}/balloon_%j.err" \
    --chdir="${REPO_ROOT}" \
    --partition=compute \
    --nodes=1 \
    --ntasks=1 \
    --cpus-per-task="${CPUS}" \
    --mem="${MEM}" \
    --time="${TIME}" \
    --export=ALL \
    workflows/ballooning/sbatch/ballooning.sbatch)
[ -z "${JID}" ] && { echo "ERROR: ballooning submit failed"; exit 1; }

echo "submitted ballooning job: ${JID}"
echo ""
echo "Run dir : ${RUN_REL}/"
echo "Logs    : ${LOG_DIR}/balloon_${JID}.out"
echo "Outputs : ${RUN_REL}/${CONFIG_TAG}_ballooning_profile.{csv,png,pdf}"
echo "          ${RUN_REL}/${CONFIG_TAG}_ballooning_scan.npz + ${CONFIG_TAG}_ballooning_summary.json"
echo "Monitor : squeue -u \$USER"
