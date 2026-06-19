#!/bin/bash
# ════════════════════════════════════════════════════════════════════════════
# emc3_setup.sh — Shell launcher: submit the EMC3-EIRENE setup as a SLURM
#                 job (mgrid + guiding contours + structured mesh + all input
#                 files).  On success also renders mesh_3x3.pdf.
#
# Run with BASH (not sbatch) from the repo root:
#   bash workflows/emc3_eirene/sbatch/emc3_setup.sh \
#       --json /data/.../orginal_designA_scaled/designA_after_scaled.json \
#       --vessel /data/.../boundries/extended_vessel.kisslinger \
#       [other setup.py options forwarded verbatim]
#
# Overridable env vars (prefix the command):
#   NCPUS=128        — cpus-per-task / OMP threads  (default: 32)
#   MEM=128G         — SLURM memory limit           (default: 32G)
#   TIME=08:00:00   — wall-clock limit              (default: 02:00:00)
#
# Example with overrides:
#   NCPUS=16 MEM=16G bash workflows/emc3_eirene/sbatch/emc3_setup.sh \
#       --json ... --vessel ... --sol-outer-frac 1.8
# ════════════════════════════════════════════════════════════════════════════
set -euo pipefail
cd /data/common/raffael.wendlinger/simflare

REPO=/data/common/raffael.wendlinger/simflare
ENV=/data/common/raffael.wendlinger/envs/emsimflare
CONDA=/data/common/software/install/miniconda3/etc/profile.d/conda.sh

# ── overridable SLURM resource defaults ──────────────────────────────────
NCPUS="${NCPUS:-128}"
MEM="${MEM:-128G}"
TIME="${TIME:-08:00:00}"

# ── parse --json and --vessel from $@ to compute the run-dir name ────────
json_path=""
vessel_path=""
args=("$@")
i=0
while [[ $i -lt ${#args[@]} ]]; do
    case "${args[$i]}" in
        --json)   json_path="${args[$((i+1))]}"; i=$((i+2)) ;;
        --vessel) vessel_path="${args[$((i+1))]}"; i=$((i+2)) ;;
        *)        i=$((i+1)) ;;
    esac
done

if [[ -z "$json_path" ]]; then
    echo "ERROR: --json is required" >&2
    echo "Usage: bash workflows/emc3_eirene/sbatch/emc3_setup.sh --json <path> [--vessel <path>]" >&2
    exit 1
fi
if [[ ! -f "$json_path" ]]; then
    echo "ERROR: JSON not found: $json_path" >&2
    exit 1
fi

# ── derive run-dir name: <config>[_<vessel_tag>] — NO timestamp ──────────
config_tag=$(basename "$(dirname "$json_path")")

if [[ -n "$vessel_path" ]]; then
    vessel_stem=$(basename "${vessel_path%.*}")   # strip .kisslinger
    vessel_tag="${vessel_stem%_vessel}"            # strip trailing _vessel
    run_name="${config_tag}_${vessel_tag}"
else
    run_name="$config_tag"
fi

RUN_DIR="$REPO/runs/emc3_eirene/$run_name"
LOG_DIR="$RUN_DIR/logs"
mkdir -p "$LOG_DIR"

# copy JSON for provenance
cp -f "$json_path" "$RUN_DIR/$(basename "$json_path")"

echo "Submitting EMC3-EIRENE setup for: $run_name"
echo "  Run dir : $RUN_DIR"
echo "  Logs    : $LOG_DIR"
echo "  CPUs    : $NCPUS   MEM: $MEM   TIME: $TIME"

JOB_ID=$(sbatch --parsable \
    --job-name="emc3e_${config_tag:0:12}" \
    --output="$LOG_DIR/setup_%j.out" \
    --error="$LOG_DIR/setup_%j.err" \
    --chdir="$REPO" \
    --partition=compute \
    --nodes=1 \
    --ntasks=1 \
    --cpus-per-task="$NCPUS" \
    --mem="$MEM" \
    --time="$TIME" \
    --wrap="
source $CONDA
conda activate $ENV

export LD_LIBRARY_PATH=\"$ENV/lib64:\$LD_LIBRARY_PATH\"
export OMP_NUM_THREADS=\$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=\$SLURM_CPUS_PER_TASK
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1

echo \"=== emc3_setup === \$(date)  host \$(hostname)\"
echo \"JSON=$json_path  VESSEL=${vessel_path:-<from JSON>}  CPUs=\$SLURM_CPUS_PER_TASK\"

python workflows/emc3_eirene/setup.py $(printf '%q ' "$@")
status=\$?

if [ \$status -eq 0 ] && [ -f \"$RUN_DIR/geometry/grid3D.dat\" ]; then
    echo \"Rendering mesh_3x3.pdf ...\"
    python workflows/emc3_eirene/emc3_eirene_mesh_3x3.py \\
        --run-dir \"$RUN_DIR\" \\
        ${json_path:+--json \"$json_path\"} \\
        ${vessel_path:+--vessel \"$vessel_path\"} || echo \"plot step failed (non-fatal)\"
fi

if [ \$status -eq 0 ] && [ \"${SUBMIT_RUN:-0}\" = \"1\" ] && [ -f \"$RUN_DIR/run_emc3_eirene.sbatch\" ]; then
    echo \"SUBMIT_RUN=1: submitting emc3_eirene run job ...\"
    NTASKS=\"${NTASKS:-}\" MEM=\"${MEM:-}\" TIME=\"${TIME:-}\" \\
        bash workflows/emc3_eirene/sbatch/run_emc3_eirene.sh \\
        --run-dir \"$RUN_DIR\" || echo \"run submit failed (non-fatal)\"
fi

echo \"Done \$(date) exit=\$status\"
exit \$status
")

echo ""
echo "Submitted job ${JOB_ID}"
echo "  Logs    : $LOG_DIR/setup_${JOB_ID}.out"
echo "  Monitor : squeue -u \$USER"
