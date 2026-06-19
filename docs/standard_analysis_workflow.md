# Standard analysis workflow

A single orchestrator that runs a curated bundle of analyses for one design and
assembles **one combined dashboard** (montage PNG/PDF + `index.html`) you can look
at, instead of hunting through each workflow's run dir separately.

- **Launcher**: [`workflows/standard_analysis/sbatch/standard_analysis.sh`](../workflows/standard_analysis/sbatch/standard_analysis.sh)
- **Dashboard**: [`workflows/standard_analysis/standard_analysis_dashboard.py`](../workflows/standard_analysis/standard_analysis_dashboard.py)

It does **not** re-implement any analysis — it submits the existing workflows and
then aggregates their key figures.

---

## What it runs

| Bundle (`STEPS`) | Sub-workflow | Dashboard panels |
|---|---|---|
| `ballooning` | `workflows/ballooning` | ballooning `λ_max(s)` stability profile (+ summary numbers) |
| `flare` | `workflows/flare_analysis` | Poincaré 3×3, X-point manifolds 3×3, connection length `L_c`, strike points, field-line trace |
| `firefly` | `workflows/firefly_analysis` | heat-load proxy (heat flux) |

Each sub-workflow writes to its **own** run dir (`runs/ballooning/<tag>`,
`runs/flare_analysis/<tag>[_vessel]`, `runs/firefly_analysis/<tag>`). The
orchestrator submits them, captures their SLURM job IDs, and submits one
lightweight **dashboard job** that depends (`afterany`) on all of them — so it
runs once everything has finished, regardless of individual success, and
composes whatever outputs exist.

---

## Pipeline

```
JSON ─┬─ ballooning.sh ───────────► runs/ballooning/<tag>/...
      ├─ flare_analysis.sh ───────► runs/flare_analysis/<tag>[_vessel]/...
      └─ firefly_analysis.sh ─────► runs/firefly_analysis/<tag>/...
                │ (capture all job IDs)
                ▼
        dashboard job  (afterany: all sub-jobs)
                │
                ▼
   standard_analysis_dashboard.py  → runs/standard_analysis/<tag>[_vessel]/
                                        standard_analysis_<tag>.png/.pdf + index.html
```

Panels are discovered by globbing the canonical run dirs, so a missing analysis
(not run, skipped — e.g. manifolds on a design with no X-point — or failed —
e.g. a VMEC non-convergence) degrades to a labelled "not available" placeholder
rather than erroring.

---

## Running

```bash
cd /data/common/raffael.wendlinger/simflare

# everything (ballooning + flare + firefly), default vessel + resolution
JSON=/data/common/raffael.wendlinger/data/star_flake/star_flake.json \
    bash workflows/standard_analysis/sbatch/standard_analysis.sh

# subset of bundles, named vessel, coarser mgrid
JSON=.../design.json STEPS="ballooning flare" VESSEL=extended NR=128 NZ=128 \
    bash workflows/standard_analysis/sbatch/standard_analysis.sh

squeue -u $USER
```

### Environment variables

| Var | Default | Meaning |
|---|---|---|
| `JSON` | *(required)* | design JSON; combined output → `runs/standard_analysis/<config_tag>[_vessel]/` |
| `STEPS` | `ballooning flare firefly` | which bundles to submit |
| `VESSEL` | `json` | vessel for the flare/firefly bundles (`json` = design SDF) |
| `NR` `NZ` `NPHI` | `128` `128` `64` | mgrid resolution for the flare/firefly bundles |
| `BETA_PERCENT` | `0.01` | ballooning VMEC pressure seed (β = 1e-4, star_lite default) |
| `FLARE_STEPS` | `poincare manifolds lc strike trace` | sub-steps of the `flare` bundle |
| `FIREFLY_STEPS` | `mmesh heat` | sub-steps of the `firefly` bundle |
| `DASH_ONLY` | `0` | `1` → skip submission, just (re)build the dashboard from existing outputs |

### Rebuild the dashboard only

After the sub-jobs finish (or to refresh the montage), rebuild without
resubmitting anything:

```bash
DASH_ONLY=1 JSON=.../design.json bash workflows/standard_analysis/sbatch/standard_analysis.sh
# or call the aggregator directly (no SLURM needed — pure read + plot):
python workflows/standard_analysis/standard_analysis_dashboard.py \
    --json .../design.json --vessel json
```

---

## Output (`runs/standard_analysis/<config_tag>[_vessel]/`)

```
standard_analysis_<tag>.png   # combined montage (3-wide grid of all panels)
standard_analysis_<tag>.pdf
index.html                    # clickable page linking each full-res source figure
logs/                         # dashboard job logs
```

The ballooning panel is accompanied by a small text summary
(`lambda_max_global`, count of unstable surfaces, β/resolution) pulled from the
ballooning run's `*_ballooning_summary.json`.

---

## Notes

- **Aggregation layer only.** Deleting `runs/standard_analysis/<tag>/` is safe —
  the source analyses live in their own run dirs and are untouched.
- **Vessel suffix** applies to the `flare_analysis` run dir (`<tag>_<vessel>`);
  `ballooning` and `firefly_analysis` use a plain `<tag>` dir. The dashboard
  tries both so it finds the figures either way.
- **Heat-flux panel**: `firefly_analysis` currently emits `heat_load_proxy.nc`
  (no standard PNG); the dashboard falls back to the `heat_flux` workflow's mesh
  plot if present. If you want the heat-load *on the vessel* rendered, that needs
  a small plot step added to `firefly_analysis` (future work).
