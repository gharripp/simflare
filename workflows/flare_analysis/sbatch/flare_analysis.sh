#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# flare_analysis.sh — submit the full FLARE analysis bundle for one design.
#
# Pipeline (all into ONE run dir):
#   0. fa_setup        generate the shared mgrid (+ vessel file) once
#   1. fa_poincare     3×3 Poincaré sections          (depends on setup)
#   2. fa_trace        3D field-line traces           (depends on setup)
#   3. fa_diffusion    field-line diffusion curves     (depends on setup)
#   4. fa_strike       strike points + density (2D/3D) (depends on setup)
#   5. fa_manifolds    X-point invariant-manifold 3×3  (MPI, independent of setup)
#   6. connection_length 3×3 Lc grid  (reuses workflows/connection_length, independent)
#
# Usage (from repo root) — JSON is REQUIRED, no default:
#   JSON=/data/common/raffael.wendlinger/data/star_flake/star_flake.json \
#       bash workflows/flare_analysis/sbatch/flare_analysis.sh
#
# Common overrides:
#   VESSEL=json           # extract vessel from the design SDF (else: extended)
#   NR=256 NZ=256      # mgrid resolution
#   STEPS="manifolds poincare"   # run only a subset (default: all six)
#   MAN_NTASKS=30 MANIFOLD_NSEEDS=30   # manifold MPI width / seed density
# ══════════════════════════════════════════════════════════════════════════════

set -euo pipefail
cd /data/common/raffael.wendlinger/simflare

if [[ -z "${JSON:-}" ]]; then
    echo "ERROR: JSON must be set (path to the design JSON)." >&2
    echo "  e.g. JSON=/data/.../star_flake/star_flake.json bash $0" >&2
    exit 1
fi
if [[ ! -f "${JSON}" ]]; then
    echo "ERROR: JSON not found: ${JSON}" >&2
    exit 1
fi

export VESSEL="${VESSEL:-json}"
export NR="${NR:-128}"
export NZ="${NZ:-128}"
export NPHI="${NPHI:-64}"
STEPS="${STEPS:-manifolds poincare trace diffusion strike lc}"

CONFIG_TAG=$(basename "$(dirname "${JSON}")")
# append the vessel name (e.g. "_origami") so variants don't collide; 'json'
# (the design's own SDF) stays blank as it's the default.
VESSEL_TAG=""
[[ "${VESSEL}" != "json" ]] && VESSEL_TAG="_${VESSEL}"
RUNS_BASE="/data/common/raffael.wendlinger/simflare/runs/flare_analysis"
RUN_DIR="${RUNS_BASE}/${CONFIG_TAG}${VESSEL_TAG}"   # design folder + vessel variant
LOG_DIR="${RUN_DIR}/logs"                     # all SLURM logs land here
export OUTDIR="${RUN_DIR}"
export MGRID_DIR="${RUN_DIR}/mgrid"
mkdir -p "${RUN_DIR}" "${MGRID_DIR}" "${LOG_DIR}"

# keep a copy of the design JSON at the run-folder root (provenance)
cp -f "${JSON}" "${RUN_DIR}/$(basename "${JSON}")"

SB="workflows/flare_analysis/sbatch"

echo "=== Submitting flare_analysis bundle ==="
echo "  JSON:    ${JSON}"
echo "  Config:  ${CONFIG_TAG}"
echo "  Vessel:  ${VESSEL}"
echo "  mgrid:   ${NR}x${NZ}x${NPHI}"
echo "  Steps:   ${STEPS}"
echo "  Run dir: ${RUN_DIR}"
echo ""

# ── 0. setup (mgrid) ─────────────────────────────────────────────────────────
SETUP_JOB=$(sbatch --parsable \
    --output="${LOG_DIR}/slurm_setup_%j.out" \
    --error="${LOG_DIR}/slurm_setup_%j.err" \
    "${SB}/fa_setup.sbatch")
echo "  [0] setup        job ${SETUP_JOB}"

# ── 1-4. analysis jobs (depend on setup) ─────────────────────────────────────
submit_dep() {   # $1 = step tag, $2 = sbatch file
    local tag="$1" file="$2"
    local jid
    jid=$(sbatch --parsable --dependency=afterok:${SETUP_JOB} \
        --output="${LOG_DIR}/slurm_${tag}_%j.out" \
        --error="${LOG_DIR}/slurm_${tag}_%j.err" \
        "${file}")
    echo "  [+] ${tag}    job ${jid}  (after ${SETUP_JOB})"
}

[[ " ${STEPS} " == *" poincare "*  ]] && submit_dep poincare  "${SB}/fa_poincare.sbatch"
[[ " ${STEPS} " == *" trace "*     ]] && submit_dep trace     "${SB}/fa_trace.sbatch"
[[ " ${STEPS} " == *" diffusion "* ]] && submit_dep diffusion "${SB}/fa_diffusion.sbatch"
[[ " ${STEPS} " == *" strike "*    ]] && submit_dep strike    "${SB}/fa_strike.sbatch"

# ── 5. X-point manifolds 3×3 (MPI; pyoculus-based, independent of setup) ──────
# Skip designs whose archive has no X-point (nothing to trace).
INCOMPATIBLE_RE='(^|/)(star_flake|star_flake_pre)(/|$)'
if [[ " ${STEPS} " == *" manifolds "* ]]; then
    if [[ "${JSON}" =~ ${INCOMPATIBLE_RE} ]]; then
        echo "  [skip] manifolds: design has no X-point (${CONFIG_TAG})"
    else
        mkdir -p "${RUN_DIR}/manifolds"
        MAN_JOB=$(sbatch --parsable \
            --ntasks="${MAN_NTASKS:-16}" \
            --output="${LOG_DIR}/slurm_manifolds_%j.out" \
            --error="${LOG_DIR}/slurm_manifolds_%j.err" \
            "${SB}/fa_manifolds.sbatch")
        echo "  [+] manifolds    job ${MAN_JOB}  (MPI, independent)"
    fi
fi

# ── 6. connection-length 3×3 (reuse existing pipeline; independent of setup) ──
if [[ " ${STEPS} " == *" lc "* ]]; then
    export LC_JSON="${JSON}"
    export LC_VESSEL="${VESSEL}"
    export LC_NR="${NR}" LC_NZ="${NZ}" LC_NPHI="${NPHI}"
    export LC_OUTDIR="${RUN_DIR}/connection_length"
    mkdir -p "${LC_OUTDIR}/phi_data" "${LC_OUTDIR}/logs"
    LC_COMPUTE=$(sbatch --parsable \
        --output="${LC_OUTDIR}/logs/slurm_%A_%a.out" \
        --error="${LC_OUTDIR}/logs/slurm_%A_%a.err" \
        workflows/connection_length/sbatch/lc_3x3_compute.sbatch)
    export LC_COMPUTE_JOB_ID="${LC_COMPUTE}"
    LC_PLOT=$(sbatch --parsable --dependency=afterok:${LC_COMPUTE} \
        --output="${LC_OUTDIR}/logs/slurm_plot_%j.out" \
        --error="${LC_OUTDIR}/logs/slurm_plot_%j.err" \
        workflows/connection_length/sbatch/lc_3x3_plot.sbatch)
    echo "  [6] lc compute   job ${LC_COMPUTE} (array)"
    echo "      lc plot      job ${LC_PLOT}     (after ${LC_COMPUTE})"
fi

echo ""
echo "Outputs will land in: ${RUN_DIR}/"
echo "  manifolds/manifolds_3x3.png"
echo "  poincare/poincare_3x3.png"
echo "  fieldline_trace/fieldline_trace_3d.png , fieldline_trace_rz.png"
echo "  diffusion/fieldline_diffusion.png"
echo "  strike_points/strike_points_2d.png , strike_point_density_3d.png"
echo "  connection_length/Lc_*.png"
echo "Monitor: squeue -u \$USER"
