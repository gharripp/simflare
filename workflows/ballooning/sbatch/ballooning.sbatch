#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# ballooning.sbatch — single job: (VMEC if necessary) → ballooning stability scan.
#
# Submitted by workflows/ballooning/sbatch/ballooning.sh, which exports all the
# env vars read below. The in-file #SBATCH directives are fallbacks for direct
# submission; the launcher overrides --output/--error/resources on the CLI.
# ══════════════════════════════════════════════════════════════════════════════
#SBATCH --job-name=ballooning
#SBATCH --output=/data/common/raffael.wendlinger/simflare/runs/ballooning/slurm_%j.out
#SBATCH --error=/data/common/raffael.wendlinger/simflare/runs/ballooning/slurm_%j.err
#SBATCH --chdir=/data/common/raffael.wendlinger/simflare
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=12:00:00

set -euo pipefail

REPO_ROOT="/data/common/raffael.wendlinger/simflare"
ENV_PATH="/data/common/raffael.wendlinger/envs/simflare"
CONDA_INIT="/data/common/software/install/miniconda3/etc/profile.d/conda.sh"

# ── inputs (exported by the launcher; defaults so direct submission still works) ─
JSON_PATH="${JSON:?JSON must be set}"
CONFIG_TAG="${CONFIG_TAG:-$(basename "$(dirname "${JSON_PATH}")")}"
RUN_DIR="${RUN_DIR:-${REPO_ROOT}/runs/ballooning/${CONFIG_TAG}}"
BETA_PERCENT="${BETA_PERCENT:-0.01}"; IMIN="${IMIN:-0.0}"   # beta=0.0001 (STAR_LITE low-field/low-density)
WOUT="${WOUT:-}"; P0="${P0:-}"
MBOZ="${MBOZ:-24}"; NBOZ="${NBOZ:-24}"; NTURN="${NTURN:-8}"
NS="${NS:-11}"; S_MIN="${S_MIN:-0.05}"; S_MAX="${S_MAX:-0.95}"
NALPHA="${NALPHA:-8}"; NALPHA0="${NALPHA0:-7}"

mkdir -p "${RUN_DIR}/logs"

# ── environment ──────────────────────────────────────────────────────────────────
source "${CONDA_INIT}"
set +u; conda activate "${ENV_PATH}"; set -u   # conda's gcc activate.d trips `set -u`
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1

echo "════════════════════════════════════════════════════════════════"
echo "=== ballooning === $(date)  host $(hostname)"
echo " JSON=${JSON_PATH}"
echo " config=${CONFIG_TAG}  run_dir=${RUN_DIR}"
echo " VMEC: beta=${BETA_PERCENT}% imin=${IMIN}   scan: mboz=${MBOZ} nboz=${NBOZ} nturn=${NTURN} ns=${NS} s=[${S_MIN},${S_MAX}] nalpha=${NALPHA} nalpha0=${NALPHA0}"
echo "════════════════════════════════════════════════════════════════"

# ── dependency guard: booz_xform (Boozer transform used by the scan) ─────────────
python - <<'PY'
import importlib.util, sys
if importlib.util.find_spec("booz_xform") is None:
    sys.exit("ERROR: booz_xform not installed in this env. "
             "Run: bash ext/ballooning/install_booz_xform.sh")
PY

# ── [1/2] VMEC (fixed-boundary, finite-beta) from the JSON — only if necessary ───
echo ""
echo "=== [1/2] VMEC wout (fixed-boundary, beta=${BETA_PERCENT}%) ==="
if [[ -n "${WOUT}" ]]; then
    [[ -f "${WOUT}" ]] || { echo "ERROR: WOUT not found: ${WOUT}" >&2; exit 1; }
    echo "using user-supplied wout: ${WOUT}"
else
    # VMEC writes wout_*.nc into the current directory → run from the run dir.
    cd "${RUN_DIR}"
    CACHED=$(ls -t wout_${CONFIG_TAG}*.nc 2>/dev/null | head -1 || true)
    if [[ -n "${CACHED}" ]]; then
        echo "using cached wout: ${RUN_DIR}/${CACHED}  (delete it to force a rebuild)"
        WOUT="${RUN_DIR}/${CACHED}"
    else
        echo "no cached wout — running VMEC from JSON"
        python "${REPO_ROOT}/workflows/hint/run_vmec_from_json.py" "${JSON_PATH}" \
            --outdir . --tag "${CONFIG_TAG}" \
            --beta-percent "${BETA_PERCENT}" --imin "${IMIN}" --run-fixed
        CACHED=$(ls -t wout_${CONFIG_TAG}*.nc 2>/dev/null | head -1 || true)
        [[ -n "${CACHED}" ]] || { echo "ERROR: VMEC produced no wout" >&2; exit 1; }
        WOUT="${RUN_DIR}/${CACHED}"
    fi
    cd "${REPO_ROOT}"
fi
echo "wout = ${WOUT}"

# ── [2/3] ballooning scan (ext/ballooning, needs ext/ballooning on PYTHONPATH) ───
echo ""
echo "=== [2/3] ballooning scan (Boozer transform + 1-D FEM eigenproblem) ==="
P0_ARG=()
[[ -n "${P0}" ]] && P0_ARG=(--p0 "${P0}")

PYTHONPATH="${REPO_ROOT}/ext/ballooning:${PYTHONPATH:-}" \
python "${REPO_ROOT}/ext/ballooning/run_vmec_ballooning_scan.py" \
    --wout "${WOUT}" \
    --outdir "${RUN_DIR}" \
    --label "${CONFIG_TAG}" \
    "${P0_ARG[@]}" \
    --mboz "${MBOZ}" --nboz "${NBOZ}" \
    --nturn "${NTURN}" \
    --ns "${NS}" --s-min "${S_MIN}" --s-max "${S_MAX}" \
    --nalpha "${NALPHA}" --nalpha0 "${NALPHA0}"
status=$?

# ── [3/3] profile plot with stable/unstable shading (non-fatal) ──────────────────
echo ""
echo "=== [3/3] profile plot (lambda>0 red / lambda<0 green) ==="
python "${REPO_ROOT}/workflows/ballooning/ballooning_plot.py" \
    --npz "${RUN_DIR}/${CONFIG_TAG}_ballooning_scan.npz" \
    --outdir "${RUN_DIR}" --label "${CONFIG_TAG}" \
    || echo "WARN: plot step failed (scan outputs are still valid)"

echo ""
echo "Done $(date) exit=${status}"
exit ${status}
