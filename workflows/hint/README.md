# HINT free-boundary workflow

End-to-end pipeline turning a simsopt design JSON into a free-boundary HINT
equilibrium. Ported from `/data/common/georg.harrer/HINT/workflow`, with paths
retargeted to the simflare repo/env. Lives under `workflows/` (high-level
pipelines) per the repo convention; the HINT/VMEC engines it drives are in
`ext/hint/` and `ext/vmec2000/`.

```
JSON --run_vmec_from_json.py--> wout (fixed-boundary vacuum) + mgrid (coil field)
JSON --simsopt_to_vessel.py---> vessel.dat
mgrid --MKVAC--> vac.nc
wout  --MKFLX--> flx.nc          (maps VMEC s onto HINT's R/Z box)
vessel--MKLIM--> limiter.nc
vac+flx+lim --HINT (mpirun)--> eq.nc
```

VMEC only supplies the seed flux-surface geometry; HINT does the free-boundary
relaxation, so a **fixed-boundary vacuum VMEC** is the correct input.

## Key difference from Georg's setup

Georg ran VMEC in a separate `vmec2000-simsopt` env and the HINT/MKx tools in
`m3dc1-scorec`. Here, **both are the `simflare` env** (VMEC was built into it, see
`ext/vmec2000/`), so `run_workflow.sh` uses one env throughout — `ENV_VMEC` and
`ENV_BUILD` both default to `/data/common/raffael.wendlinger/envs/simflare`.

## Scripts

| Script | Role |
|---|---|
| `run_workflow.sh`      | self-contained driver: JSON → eq.nc → plots (7 steps) |
| `run_vmec_from_json.py`| simsopt JSON → fixed/free VMEC input, `wout`, `mgrid` (accepts explicit mgrid box) |
| `simsopt_to_vessel.py` | JSON SDF **or** Kisslinger file → HINT vessel `.dat` (+ bbox sidecar) |
| `simsopt_to_mgrid.py`  | JSON coils → `mgrid.nc` (alt. path) |
| `make_hint_inputs.py`  | write the MKVAC/MKFLX/MKLIM/HINT `.inp` namelists |
| `run_designA.sh`       | run only the MKx + HINT steps in an existing run dir |
| `hint_3x3.py`          | 3×3 field-quantity plot of `eq_<tag>.nc` (P / \|B\|), φ 0→90° |
| `hint_poincare_3x3.py` | 3×3 Poincaré **flux-surface** plot (field-line trace of the eq B), φ 0→90° |

## Usage

**Submit via the launcher** `hint.sh` (same style as the other workflows — it
derives the run dir, copies the JSON for provenance, and submits one MPI Slurm
job that runs `run_workflow.sh`):

```bash
# from the repo root
JSON=/data/common/raffael.wendlinger/data/orginal_designA_scaled/designA_after_scaled.json \
    bash workflows/hint/hint.sh

# external vessel (like the other workflows): boundary stem under data/boundries/,
# an explicit .kisslinger path, or 'json' (default) to extract the design's SDF
JSON=.../designA_after_scaled.json VESSEL=origami bash workflows/hint/hint.sh

# with overrides (full list in the hint.sh / run_workflow.sh headers)
JSON=.../designA_after_scaled.json VESSEL=extended KPROCS=8 TIME=08:00:00 \
    bash workflows/hint/hint.sh
```

Run dir: `runs/hint/<json_folder><_vessel>/` (logs in `logs/`, equilibrium
`eq_<tag>.nc`). `KPROCS` sets both the HINT MPI rank count and the Slurm
`--ntasks`. `VESSEL` defaults to `json`; a non-default vessel adds a `_<vessel>`
run-dir suffix.

## Simulation domain

By default (`BOX=vessel`) the HINT grid box **and** the coil-field `mgrid` are
fitted to the vessel bounding box (the vessel is built first, in step [1/7], to
size them), so the equilibrium is computed over the whole vessel interior and you
see the edge/SOL — not just a small box clipping the limiter. `BOX=manual` keeps
the old behaviour (explicit `RMINB/RMAXB/ZMINB/ZMAXB` + LCFS±40% mgrid).

## 3×3 plots

`run_workflow.sh` runs plotting as its **final step [7/7]**, in the same job right
after HINT converges (no extra queue wait). All panels are tight/gapless and span
**φ = 0 → 90°** (half a field period = the unique range under nfp=2 stellarator
symmetry; generally `180/mtor`). Two kinds, both with the vessel overlaid:

- `hint_3x3_P.png`, `hint_3x3_B.png` — field quantities (`QUANTITIES="P B …"`).
- `hint_poincare_3x3.png` — **flux surfaces** via field-line tracing of the eq
  `B`-field (RK4 + trilinear interp), revealing islands and the stochastic edge.
  Each field line is coloured separately (tab20, like the manifold plots) so
  nested surfaces stand out; the **vessel** is a black line and the design's
  **optimization surface** (from the run's JSON) is overlaid red-dashed. Extra
  seeds are placed outboard (`PC_SEEDS_OUTER`) to resolve the edge surfaces.

Control: `PLOT=0` (skip all), `POINCARE=0` (skip just Poincaré), `N_PHI=9`,
`QUANTITIES=…`, and `PC_SEEDS_R`/`PC_SEEDS_OUTER`/`PC_TURNS`/`PC_NPROC` for the
Poincaré density. Plot failures are non-fatal (the equilibrium `eq_*.nc` is the
primary output).

Re-plot standalone:

```bash
python workflows/hint/hint_3x3.py          --run-dir runs/hint/<config> --quantity P
python workflows/hint/hint_poincare_3x3.py --run-dir runs/hint/<config> --n-turns 600
```

`run_workflow.sh` provides designA-class defaults; override via env vars (grid
box, resolution, physics, VMEC/mgrid resolution — see its header). To run it
directly (e.g. interactively in an existing allocation):

```bash
REPO=/data/common/raffael.wendlinger/simflare
JSON=/path/to/design.json TAG=mycase RUN=$REPO/runs/hint/mycase \
    bash $REPO/workflows/hint/run_workflow.sh
```

Prereqs: HINT tools built (`bash ext/hint/build.sh` → `ext/hint/bin/*.exe`) and
VMEC built (`bash ext/vmec2000/build.sh`). `star_lite_design` is importable from
`ext/` (on the env `.pth`); `STAR_LITE_PYPATH` defaults to `$REPO/ext`.

## Shared utils

The Python helpers are thin CLIs over `src/preprocessing`:
- `preprocessing.simsopt_io.load_design` — resolves `BoozerSurface`, `BiotSavart`,
  `nfp`, and vessel SDF for **both** archive layouts (used by all three helpers).
- `preprocessing.simsopt_io.magnetic_axis_xyz` — on-axis B0 (run_vmec_from_json).
- `preprocessing.hint_flux.hint_vessel_dat` — writes the HINT vessel `.dat`,
  reusing the cylindrical-φ slicers in `preprocessing.vessel` (SDF source) and
  `preprocessing.kisslinger.rzslice_symmetric` (boundary-file source).
  `simsopt_to_vessel.py` is just the CLI around it.

## Supported JSON layouts

Both layouts work (handled by `load_design`):
- **nested** (designA): `BoozerSurface` at `data[0][0]`, axis curves at `data[2]`.
- **flat / single-object** (star_flake): `BoozerSurface` at `data[0]`, axis curve
  at `data[1]`.

For the vessel, pass `VESSEL=<stem|path>` to use a Kisslinger boundary file —
required for designs whose JSON has no embedded SDF (e.g. `designA_after_scaled`,
`star_flake`). `VESSEL=json` (default) only works when the JSON embeds a vessel
SDF. The magnetic axis falls back to the surface centroid for the B0 estimate if
no axis curve is present (only matters at finite beta).
