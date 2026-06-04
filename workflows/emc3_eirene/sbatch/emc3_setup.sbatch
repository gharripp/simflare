#!/bin/bash
# Shell launcher — submits the EMC3-EIRENE setup as a SLURM job.
#
# Usage:
#   bash workflows/emc3_eirene/sbatch/emc3_setup.sbatch \
#       --design-json /data/.../orginal_designA_scaled/designA_after_scaled.json \
#       --vessel /data/.../boundries/extended_vessel.kisslinger \
#       [other setup.py options]
#
# The run directory name is derived from the JSON config + vessel stem
# (e.g. orginal_designA_scaled_extended) and SLURM logs land inside it.

set -euo pipefail

REPO=/data/common/raffael.wendlinger/simflare
ENV=/data/common/raffael.wendlinger/envs/emsimflare
CONDA=/data/common/software/install/miniconda3/etc/profile.d/conda.sh

# ── parse --design-json and --vessel from $@ to compute the run dir name ──
json_path=""
vessel_path=""
args=("$@")
i=0
while [[ $i -lt ${#args[@]} ]]; do
    case "${args[$i]}" in
        --design-json) json_path="${args[$((i+1))]}"; i=$((i+2)) ;;
        --vessel)      vessel_path="${args[$((i+1))]}"; i=$((i+2)) ;;
        *)             i=$((i+1)) ;;
    esac
done

if [[ -z "$json_path" ]]; then
    echo "ERROR: --design-json is required" >&2
    exit 1
fi

# Run dir name: <config>[_<vessel_tag>] — NO timestamp.
#   config_tag = basename of the directory containing the JSON.
#   When --vessel is omitted (JSON-embedded vessel) the dir is just <config>
#   (e.g. orginal_designA_scaled); a special vessel appends its tag
#   (e.g. orginal_designA_scaled_extended). Keep it deterministic so re-runs
#   land in the same folder — do NOT add a date_time suffix here.
config_tag=$(basename "$(dirname "$json_path")")

# vessel_tag = stem without _vessel suffix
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

echo "Submitting EMC3-EIRENE setup for: $run_name"
echo "  Run dir: $RUN_DIR"
echo "  Logs:    $LOG_DIR"

sbatch \
    --job-name="emc3_setup_${config_tag:0:12}" \
    --output="$LOG_DIR/setup_%j.out" \
    --error="$LOG_DIR/setup_%j.err" \
    --chdir="$REPO" \
    --partition=compute \
    --ntasks=1 \
    --time=02:00:00 \
    --wrap="
source $CONDA
conda activate $ENV
export LD_LIBRARY_PATH=\"$ENV/lib64:\$LD_LIBRARY_PATH\"

python workflows/emc3_eirene/setup.py $(printf '%q ' "$@")
status=\$?

# On success, render the 3x3 magnetic-mesh cross-section plot (structured grid).
if [ \$status -eq 0 ] && [ -f \"$RUN_DIR/geometry/grid3D.dat\" ]; then
    echo \"Rendering mesh_3x3.pdf ...\"
    python workflows/emc3_eirene/emc3_eirene_mesh_3x3.py \\
        --run-dir \"$RUN_DIR\" \\
        ${json_path:+--json \"$json_path\"} \\
        ${vessel_path:+--vessel \"$vessel_path\"} || echo \"plot step failed (non-fatal)\"
fi

echo \"Setup finished with exit code \$status\"
exit \$status
"
