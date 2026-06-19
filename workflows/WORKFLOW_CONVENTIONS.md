# Workflow conventions — `simflare/workflows/`

A reference for building new analysis pipelines so they match the existing ones
(`connection_length`, `emc3_lite`, `emc3_eirene`, `firefly_analysis`,
`flare_analysis`, `heat_flux`, `hint`, `manifolds`, `various`).

Read this before adding a workflow, then copy the closest existing one and adapt.

---

## 1. The big picture: a two-layer pattern

Every workflow is **a folder under `workflows/`** with two layers:

```
workflows/<name>/
├── <name>_*.py              # the actual compute / plot scripts (argparse CLIs)
├── sbatch/
│   ├── <name>.sh            # LAUNCHER  (driver you run by hand)
│   ├── <step>.sbatch        # one SLURM job per step
│   └── <step>.sbatch
└── (README.md)              # optional, for the more involved pipelines (see hint/)
```

- **Python scripts** know nothing about SLURM. They take `--json`, `--outdir`,
  resolution flags, etc. via `argparse`. Pure, re-runnable, testable by hand.
- **`.sbatch` files** are one SLURM job each: SLURM directives + a small
  "USER CONFIGURATION" block that reads **env vars with defaults**, activates the
  conda env, and calls exactly one python script.
- **`<name>.sh` launcher** is the human entry point. It reads env vars, derives
  the run directory, copies the JSON for provenance, and `sbatch`-submits the
  jobs (wiring up dependencies). **Run it from the repo root.**

> Newer workflows (`emc3_lite`) inline the job body with `sbatch --wrap="..."`
> instead of separate `.sbatch` files — both styles are fine. Use separate
> `.sbatch` files when a step is submitted on its own or reused (e.g.
> `connection_length` is reused by `flare_analysis`); use `--wrap` when the
> launcher fully owns every step.

---

## 2. Inputs are environment variables, not CLI flags

The launcher and `.sbatch` files are configured by **exported env vars**, so you
override anything inline on the submit line. Two idioms, pick per variable:

```bash
JSON_PATH="${JSON:?JSON must be set}"          # REQUIRED — fail loudly if unset
VESSEL="${VESSEL:-json}"                        # OPTIONAL — fall back to a default
NR="${NR:-128}"; NZ="${NZ:-128}"; NPHI="${NPHI:-64}"
```

Invocation always looks like:

```bash
# from the repo root, vars prefix the command
JSON=/data/common/raffael.wendlinger/data/star_flake/star_flake.json \
    bash workflows/flare_analysis/sbatch/flare_analysis.sh

# override extras the same way
JSON=.../design.json VESSEL=extended NR=256 NZ=256 STEPS="poincare strike" \
    bash workflows/flare_analysis/sbatch/flare_analysis.sh
```

### Naming the env vars
- **Plain names** (`JSON`, `VESSEL`, `NR`, `NZ`, `NPHI`, `STEPS`) for self-contained
  bundles — this is the **current preferred style** (`emc3_lite`, `firefly_analysis`,
  `flare_analysis`, `manifolds`).
- **Prefixed names** (`LC_*`, `HF_*`) for older array pipelines whose `.sbatch`
  files might be submitted standalone and must not collide with a parent's vars
  (`connection_length` → `LC_`, `heat_flux` → `HF_`). When a parent reuses such a
  child it sets the prefixed vars (see `flare_analysis` exporting `LC_*`).

### Required vs optional
- **`JSON` is the one required input** in almost every workflow — the design file.
  Validate it early and exit non-zero with a usage hint:
  ```bash
  if [[ -z "${JSON:-}" ]]; then echo "ERROR: JSON must be set..." >&2; exit 1; fi
  if [[ ! -f "${JSON}" ]]; then echo "ERROR: JSON not found: ${JSON}" >&2; exit 1; fi
  ```
- Everything else (resolution, vessel, step subset) has a sensible default so a
  bare `JSON=... bash ...sh` just works.

### Always `export` what child jobs need
The launcher must `export` any var the `.sbatch` jobs read, so they inherit it:
```bash
export JSON VESSEL="${VESSEL:-json}"
export NR="${NR:-128}" NZ="${NZ:-128}" NPHI="${NPHI:-64}"
export OUTDIR="${RUN_DIR}"
```

---

## 3. The `VESSEL` convention

`VESSEL` selects the wall/boundary. Three accepted forms, handled identically
across workflows:

| `VESSEL=` value | meaning | run-dir suffix |
|---|---|---|
| `json` (default in newer wf) | extract the vessel from the design SDF | **none** (it's the default) |
| a stem, e.g. `extended`, `origami` | `data/boundries/<stem>_vessel.kisslinger` | `_<stem>` |
| an explicit `.kisslinger` path | use that file | `_<basename minus _vessel>` |

The default (`json`) gets **no suffix** so it stays the canonical path; named
vessels append a tag so variants don't overwrite each other. See the resolution
block in `emc3_lite.sh` for the full three-way handling.

---

## 4. Run-directory convention

```
runs/<workflow>/<config_tag>[_<vessel_tag>]/
├── <design>.json            # copy of the input JSON  (provenance!)
├── logs/                     # all SLURM .out/.err
├── <step folders & outputs>  # connection_length/, strike_points/, OUTPUT/, ...
```

Rules:
- **`config_tag` = basename of the JSON's parent folder**, always derived as:
  ```bash
  CONFIG_TAG=$(basename "$(dirname "${JSON}")")
  ```
  So `.../star_flake/star_flake.json` → `star_flake`. Keep one design per folder.
- **No timestamps.** Re-running a config overwrites in place (stable, diffable
  paths). Variants are distinguished by `vessel_tag`, not by time.
- **One run dir per bundle** — all steps of a pipeline write into the same folder.
- **Copy the JSON into the run dir** for provenance:
  ```bash
  cp -f "${JSON}" "${RUN_DIR}/$(basename "${JSON}")"
  ```
- **Logs live in `<run_dir>/logs/`** (or co-located with array data). Set them
  dynamically on the submit line so the config name appears in the path; the
  `#SBATCH --output` in the file is only a fallback for direct submission.

---

## 5. SLURM directives (the `.sbatch` header)

Standard header — copy and adjust resources:

```bash
#!/bin/bash
#SBATCH --job-name=<short_step_name>
#SBATCH --output=/data/common/raffael.wendlinger/simflare/runs/<wf>/<...>_%j/slurm_%j.out
#SBATCH --error=/data/common/raffael.wendlinger/simflare/runs/<wf>/<...>_%j/slurm_%j.err
#SBATCH --chdir=/data/common/raffael.wendlinger/simflare      # so `python workflows/...` resolves
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32        # threaded serial step; match to OMP below
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-8               # ONLY for per-slice array steps
```

- `%j` = job ID, `%A` = array job ID, `%a` = array task ID. Use `%A`/`%a` for
  array logs, `%j` for single jobs.
- `--chdir` is always the repo root so the `python workflows/...` path works and
  outputs land under `runs/`.
- The launcher **overrides `--output`/`--error`** on the `sbatch` line so the
  config tag ends up in the path — the in-file directive is just a fallback.

---

## 6. Environment activation (identical in every job)

```bash
USER_DATA="/data/common/raffael.wendlinger"
ENV_PATH="${USER_DATA}/envs/simflare"        # or .../envs/emsimflare for EMC3 work

source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_PATH}"

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MPLBACKEND=Agg              # headless plotting
export PYTHONUNBUFFERED=1          # logs stream live (esp. for --wrap jobs)
```

- **Two conda envs:** `simflare` (FLARE / pyoculus / HINT / connection_length /
  heat_flux / flare_analysis / firefly_analysis) and `emsimflare`
  (EMC3-Lite, EMC3-EIRENE). Pick the one the underlying engine was built into.
- **Threads = `SLURM_CPUS_PER_TASK`.** Many of these steps (mmesh generation,
  mgrid) are **serial-only** and parallelize via OMP threads, so request many
  `--cpus-per-task` on **one** task rather than many tasks.

Echo a provenance banner before the python call (host, date, JSON, key params),
capture the exit code, and propagate it:

```bash
echo "=== <step> === $(date)  host $(hostname)"
echo "JSON=${JSON_PATH}  VESSEL=${VESSEL}  mgrid=${NR}x${NZ}x${NPHI}"
python workflows/<wf>/<script>.py --json "${JSON_PATH}" --outdir "${OUTDIR}" ...
status=$?
echo "Done $(date) exit=${status}"
exit ${status}
```

---

## 7. Multi-step pipelines: dependencies & step selection

For a bundle with a shared expensive setup followed by independent analyses:

1. **Submit the shared step first**, capturing its job ID with `--parsable`:
   ```bash
   SETUP_JOB=$(sbatch --parsable \
       --output="${LOG_DIR}/slurm_setup_%j.out" \
       --error="${LOG_DIR}/slurm_setup_%j.err" \
       "${SB}/fa_setup.sbatch")
   ```
2. **Chain dependents on it** with `--dependency=afterok:` (and
   `--kill-on-invalid-dep=yes` so they're cancelled, not parked, if setup fails):
   ```bash
   sbatch --parsable --dependency=afterok:${SETUP_JOB} --kill-on-invalid-dep=yes \
       --output="${LOG_DIR}/slurm_${tag}_%j.out" "${SB}/fa_${tag}.sbatch"
   ```
   A `submit_dep()` shell helper keeps this DRY (see `flare_analysis.sh`,
   `firefly_analysis.sh`).

3. **`STEPS` selects a subset.** Space-separated list, default = all; test with
   the padded-substring trick:
   ```bash
   STEPS="${STEPS:-poincare trace diffusion strike lc}"
   [[ " ${STEPS} " == *" poincare "* ]] && submit_dep poincare "${SB}/fa_poincare.sbatch"
   ```

### Array (per-φ-slice) pattern
For "9 φ slices in parallel then assemble" (`connection_length`, `heat_flux`):
- compute job is a `--array=0-8`; each task reads `SLURM_ARRAY_TASK_ID` and passes
  it as `--phi_idx`, writing to `${OUTDIR}/phi_data/`.
- a single plot job runs `--dependency=afterok:${COMPUTE_JOB}` and stitches the
  grid PNG. The launcher passes `--array` and the dynamic `%A`/`%a` log paths.

---

## 8. Launcher output (what a good `.sh` prints)

End the launcher with a human summary — submitted job IDs and their deps, the run
dir, expected outputs, and the monitor command:

```bash
echo "1) compute   : ${COMPUTE_JID}"
echo "2) Lc 3×3    : ${LC_JID}  (afterok:${COMPUTE_JID})"
echo ""
echo "Run dir : ${RUN_DIR}/"
echo "Logs    : ${LOG_DIR}/"
echo "Monitor : squeue -u \$USER"
```

---

## 9. Checklist for a new workflow

- [ ] `workflows/<name>/` with argparse python scripts (no SLURM knowledge).
- [ ] `sbatch/<name>.sh` launcher, run from repo root, `set -euo pipefail`,
      `cd /data/common/raffael.wendlinger/simflare` at the top.
- [ ] `JSON` required + validated; everything else `${VAR:-default}`.
- [ ] `CONFIG_TAG=$(basename "$(dirname "${JSON}")")`; run dir
      `runs/<name>/<config_tag>[_<vessel_tag>]`, no timestamp.
- [ ] `mkdir -p` run dir + `logs/`; `cp -f` the JSON in for provenance.
- [ ] `export` every var the jobs read.
- [ ] `.sbatch` (or `--wrap`) with `--chdir` = repo root, conda activate,
      OMP/OPENBLAS = `SLURM_CPUS_PER_TASK`, `MPLBACKEND=Agg`, banner, `exit $status`.
- [ ] Multi-step → `--parsable` + `afterok` + `--kill-on-invalid-dep=yes`;
      `STEPS` subset support.
- [ ] A box-drawn header comment block in launcher + `.sbatch` documenting Usage
      and every overridable env var.
- [ ] Final summary echo with job IDs, run dir, outputs, `squeue -u $USER`.

---

## 10. Worked minimal template

`workflows/myanalysis/sbatch/myanalysis.sh`:
```bash
#!/bin/bash
# ════════════════════════════════════════════════════════════════════════════
# myanalysis.sh — one-line description.
# Usage (from repo root):  JSON=/data/.../design.json bash workflows/myanalysis/sbatch/myanalysis.sh
# Overrides: VESSEL=extended  NR=256 NZ=256
# ════════════════════════════════════════════════════════════════════════════
set -euo pipefail
cd /data/common/raffael.wendlinger/simflare

[[ -z "${JSON:-}" || ! -f "${JSON:-}" ]] && { echo "ERROR: set JSON to a design file" >&2; exit 1; }

export JSON VESSEL="${VESSEL:-json}" NR="${NR:-128}" NZ="${NZ:-128}"

CONFIG_TAG=$(basename "$(dirname "${JSON}")")
VESSEL_TAG=""; [[ "${VESSEL}" != "json" ]] && VESSEL_TAG="_${VESSEL}"
RUN_DIR="/data/common/raffael.wendlinger/simflare/runs/myanalysis/${CONFIG_TAG}${VESSEL_TAG}"
LOG_DIR="${RUN_DIR}/logs"; export OUTDIR="${RUN_DIR}"
mkdir -p "${LOG_DIR}"
cp -f "${JSON}" "${RUN_DIR}/$(basename "${JSON}")"

JID=$(sbatch --parsable \
    --output="${LOG_DIR}/slurm_%j.out" --error="${LOG_DIR}/slurm_%j.err" \
    workflows/myanalysis/sbatch/myanalysis.sbatch)
echo "Submitted ${JID}  →  ${RUN_DIR}/"
echo "Monitor: squeue -u \$USER"
```

`workflows/myanalysis/sbatch/myanalysis.sbatch`:
```bash
#!/bin/bash
#SBATCH --job-name=myanalysis
#SBATCH --output=/data/common/raffael.wendlinger/simflare/runs/myanalysis/slurm_%j.out
#SBATCH --error=/data/common/raffael.wendlinger/simflare/runs/myanalysis/slurm_%j.err
#SBATCH --chdir=/data/common/raffael.wendlinger/simflare
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=04:00:00

ENV_PATH="/data/common/raffael.wendlinger/envs/simflare"
JSON_PATH="${JSON:?JSON must be set}"
VESSEL="${VESSEL:-json}"; NR="${NR:-128}"; NZ="${NZ:-128}"
OUTDIR="${OUTDIR:?OUTDIR must be set}"

source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate "${ENV_PATH}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MPLBACKEND=Agg PYTHONUNBUFFERED=1

echo "=== myanalysis === $(date) host $(hostname)  JSON=${JSON_PATH} VESSEL=${VESSEL}"
python workflows/myanalysis/myanalysis.py \
    --json "${JSON_PATH}" --vessel "${VESSEL}" --outdir "${OUTDIR}" --nr "${NR}" --nz "${NZ}"
status=$?
echo "Done $(date) exit=${status}"
exit ${status}
```
