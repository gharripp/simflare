#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# pyoculus_manifolds.sh (LEGACY/simple) — submit the pyoculus eigenvector-leg job
# for one design, SLURM logs co-located in runs/manifolds/<config>/. Kept for
# comparison; for the rigorous engine use manifolds.sh (mk_manifolds/plot_manifolds).
#
# Usage (from repo root) — JSON is REQUIRED:
#   JSON=/data/common/raffael.wendlinger/data/pf_star_flake/design_tmp.json \
#       bash workflows/manifolds/sbatch/pyoculus_manifolds.sh
#
# Common overrides (env vars): VESSEL=json  N_PHI=9  N_SURF=12  R_EXTEND=1.6
#   MAN_EPS=1e-3  MAN_NINT=7  MAN_NEPS=30
# ══════════════════════════════════════════════════════════════════════════════
set -euo pipefail
cd /data/common/raffael.wendlinger/simflare

if [[ -z "${JSON:-}" || ! -f "${JSON}" ]]; then
    echo "ERROR: JSON must be set to an existing design JSON." >&2
    echo "  e.g. JSON=/data/.../pf_star_flake/design_tmp.json bash $0" >&2
    exit 1
fi

CONFIG_TAG=$(basename "$(dirname "${JSON}")")
RUN_DIR="/data/common/raffael.wendlinger/simflare/runs/manifolds/${CONFIG_TAG}"
mkdir -p "${RUN_DIR}"

export JSON VESSEL="${VESSEL:-extended}"
export N_PHI="${N_PHI:-9}" N_SURF="${N_SURF:-40}" R_EXTEND="${R_EXTEND:-2.0}" TMAX="${TMAX:-2e4}"
export MAN_EPS="${MAN_EPS:-1e-3}" MAN_NINT="${MAN_NINT:-12}" MAN_NEPS="${MAN_NEPS:-200}"

JID=$(sbatch --parsable \
    --output="${RUN_DIR}/slurm_%j.out" \
    --error="${RUN_DIR}/slurm_%j.err" \
    workflows/manifolds/sbatch/pyoculus_manifolds.sbatch)

echo "Submitted pyoculus_legs job ${JID}"
echo "  config:  ${CONFIG_TAG}"
echo "  run dir: ${RUN_DIR}/   (data, plots, and slurm_${JID}.{out,err})"
echo "Monitor: squeue -u \$USER"
