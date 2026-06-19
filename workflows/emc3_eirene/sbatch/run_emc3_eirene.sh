#!/bin/bash
# ════════════════════════════════════════════════════════════════════════════
# run_emc3_eirene.sh — Shell launcher: submit the EMC3-EIRENE simulation job
#                      for an already-prepared run directory.
#
# Run with BASH (not sbatch) from the repo root:
#   bash workflows/emc3_eirene/sbatch/run_emc3_eirene.sh \
#       --run-dir runs/emc3_eirene/orginal_designA_scaled_extended
#
# Overridable env vars (prefix the command):
#   NTASKS=16        — MPI tasks / --ntasks override  (default: from sbatch)
#   MEM=128G         — SLURM memory override           (default: from sbatch)
#   TIME=12:00:00    — wall-clock override             (default: from sbatch)
#
# Example with overrides:
#   NTASKS=16 MEM=128G bash workflows/emc3_eirene/sbatch/run_emc3_eirene.sh \
#       --run-dir runs/emc3_eirene/orginal_designA_scaled_extended
# ════════════════════════════════════════════════════════════════════════════
set -euo pipefail

# ── parse --run-dir ────────────────────────────────────────────────────────
run_dir=""
args=("$@")
i=0
while [[ $i -lt ${#args[@]} ]]; do
    case "${args[$i]}" in
        --run-dir) run_dir="${args[$((i+1))]}"; i=$((i+2)) ;;
        *)         i=$((i+1)) ;;
    esac
done

if [[ -z "$run_dir" ]]; then
    echo "ERROR: --run-dir is required" >&2
    echo "Usage: bash workflows/emc3_eirene/sbatch/run_emc3_eirene.sh --run-dir <path>" >&2
    exit 1
fi

# resolve to absolute path
run_dir=$(realpath "$run_dir")

SBATCH_SCRIPT="$run_dir/run_emc3_eirene.sbatch"
if [[ ! -f "$SBATCH_SCRIPT" ]]; then
    echo "ERROR: sbatch script not found: $SBATCH_SCRIPT" >&2
    echo "Run setup first: bash workflows/emc3_eirene/sbatch/emc3_setup.sh --json ..." >&2
    exit 1
fi

LOG_DIR="$run_dir/logs"
mkdir -p "$LOG_DIR"

# ── optional resource overrides (prefixed env vars win over baked-in values) ──
override_args=()
[[ -n "${NTASKS:-}" ]] && override_args+=(--ntasks "$NTASKS")
[[ -n "${MEM:-}"    ]] && override_args+=(--mem    "$MEM")
[[ -n "${TIME:-}"   ]] && override_args+=(--time   "$TIME")

echo "Submitting EMC3-EIRENE run for: $(basename "$run_dir")"
echo "  Run dir : $run_dir"
echo "  Logs    : $LOG_DIR"
[[ ${#override_args[@]} -gt 0 ]] && echo "  Overrides: ${override_args[*]}"

JOB_ID=$(sbatch --parsable \
    "${override_args[@]}" \
    "$SBATCH_SCRIPT")

echo ""
echo "Submitted job ${JOB_ID}"
echo "  Logs    : $LOG_DIR/run_${JOB_ID}.out"
echo "  Monitor : squeue -u \$USER"
