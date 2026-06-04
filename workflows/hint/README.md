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
| `run_workflow.sh`      | self-contained driver: JSON → eq.nc (all 6 steps) |
| `run_vmec_from_json.py`| simsopt JSON → fixed/free VMEC input, `wout`, `mgrid` |
| `simsopt_to_vessel.py` | JSON SDF → HINT vessel `.dat` |
| `simsopt_to_mgrid.py`  | JSON coils → `mgrid.nc` (alt. path) |
| `make_hint_inputs.py`  | write the MKVAC/MKFLX/MKLIM/HINT `.inp` namelists |
| `run_designA.sh`       | run only the MKx + HINT steps in an existing run dir |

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
