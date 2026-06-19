#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# bobgrid.sh — LAUNCHER for the external ("Bob") field-aligned grid pipeline:
# generate the field + vessel from a design JSON, then probe → mesh → run (TARG +
# DEPO on the external grid). Replaces the internal basemesh path to cut DEPO
# mapping loss in strongly-shaped configs.
#
# Usage (from repo root) — JSON is REQUIRED:
#   JSON=/data/common/raffael.wendlinger/data/jellyfish/singular.json \
#       bash workflows/emc3_lite/sbatch/bobgrid.sh
#
# Optional env-var overrides (flare-style, same idiom as emc3_lite.sh):
#   VESSEL=json            # 'json' (extract wall from the design SDF, default),
#                          # a boundary stem (data/boundries/<stem>_vessel.kisslinger),
#                          # or an explicit .kisslinger path
#   NR=128 NZ=128 NF=64    # field-grid resolution (passed to the JSON→.gou prep)
#   STAGE=all              # probe | mesh | run | all
#   PROBE_RMIN=45 PROBE_RMAX=62   # seed-R scan window [cm] (narrow per design)
#   EXTRA="--nrad 81 --npol 600 --wall-scale 2.5 --nparticles 200000"
#
# Run dir (data + logs together): runs/emc3_lite/<config_tag>[_<vessel>]_bobgrid/
#   config_tag = basename(dirname(JSON));  logs/ holds the SLURM .out/.err
# ══════════════════════════════════════════════════════════════════════════════

set -euo pipefail
cd /data/common/raffael.wendlinger/simflare
REPO_ROOT="/data/common/raffael.wendlinger/simflare"
DATA_DIR="/data/common/raffael.wendlinger/data"

# ── required input ──────────────────────────────────────────────────────────────
if [[ -z "${JSON:-}" ]]; then
    echo "ERROR: JSON must be set (path to the design JSON)." >&2
    echo "  e.g. JSON=${DATA_DIR}/jellyfish/singular.json bash $0" >&2
    exit 1
fi
if [[ ! -f "${JSON}" ]]; then
    echo "ERROR: JSON not found: ${JSON}" >&2
    exit 1
fi

# ── vessel: 'json' (default), a boundary stem, or an explicit .kisslinger path ──
VESSEL="${VESSEL:-json}"
if [[ "${VESSEL}" == "json" ]]; then
    VESSEL_ARG="json"; VESSEL_TAG=""
elif [[ -f "${VESSEL}" ]]; then
    VESSEL_ARG="${VESSEL}"; _vt="$(basename "${VESSEL%.*}")"; VESSEL_TAG="_${_vt%_vessel}"
else
    VESSEL_ARG="${DATA_DIR}/boundries/${VESSEL}_vessel.kisslinger"; VESSEL_TAG="_${VESSEL}"
    if [[ ! -f "${VESSEL_ARG}" ]]; then
        echo "ERROR: vessel file not found: ${VESSEL_ARG}" >&2
        echo "  (set VESSEL to 'json', a boundary stem under ${DATA_DIR}/boundries/, or a .kisslinger path)" >&2
        exit 1
    fi
fi

# ── overridable parameters ──────────────────────────────────────────────────────
export NR="${NR:-128}" NZ="${NZ:-128}" NF="${NF:-64}"   # field-grid resolution
export STAGE="${STAGE:-all}"
export PROBE_RMIN="${PROBE_RMIN:-45}" PROBE_RMAX="${PROBE_RMAX:-62}"
export EXTRA="${EXTRA:-}"

# ── run dir: config tag from the JSON's parent folder (+ vessel tag) ─────────────
CONFIG_TAG="$(basename "$(dirname "${JSON}")")"
RUN_DIR="${REPO_ROOT}/runs/emc3_lite/${CONFIG_TAG}${VESSEL_TAG}_bobgrid"
LOG_DIR="${RUN_DIR}/logs"
mkdir -p "${LOG_DIR}"
cp -f "${JSON}" "${RUN_DIR}/$(basename "${JSON}")"      # provenance

export JSON VESSEL_ARG RUN_DIR

JOB_NAME="emc3l_${CONFIG_TAG}"
echo "═══════════════════════════════════════════════════════════════"
echo " EMC3-Lite bobgrid launcher"
echo "═══════════════════════════════════════════════════════════════"
echo " JSON    : ${JSON}"
echo " Config  : ${CONFIG_TAG}${VESSEL_TAG}"
echo " Vessel  : ${VESSEL_ARG}"
echo " Field   : ${NR}×${NZ}×${NF}   Stage: ${STAGE}   Probe R: [${PROBE_RMIN},${PROBE_RMAX}] cm"
echo " Run dir : ${RUN_DIR}/"
echo ""

JOB=$(sbatch --parsable \
    --job-name="${JOB_NAME}" \
    --output="${LOG_DIR}/slurm_%j.out" \
    --error="${LOG_DIR}/slurm_%j.err" \
    workflows/emc3_lite/sbatch/bobgrid_compute.sbatch)

echo "  Submitted ${JOB_NAME}  (job ${JOB})"
echo "  Monitor : squeue -u \$USER ; tail -f ${LOG_DIR}/slurm_${JOB}.out"
