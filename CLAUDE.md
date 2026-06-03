# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

@CLAUDE.local.md

## Local environment

Machine-specific details (cluster paths, conda activation, SLURM partition, `~/.flare` config) live in `CLAUDE.local.md` — gitignored, not committed. Create one when setting up on a new machine; see `CLAUDE.local.md` on the Hampton cluster for a template.

## Repository layout

```
simflare/
├── src/preprocessing/   simsopt_io, vessel, kisslinger, mgrid  ← shared utils
├── src/analysis/        connection_length, heat_flux wrappers
├── src/plotting/        figure helpers
├── src/run/             run directory management (RunContext, create_run_dir)
├── workflows/           high-level pipelines (runnable scripts + sbatch)
│   ├── connection_length/  connection_length*.py  + sbatch/
│   ├── heat_flux/          firefly_heat_flux.py, mmesh_*.py, …  + sbatch/
│   ├── emc3_lite/          emc3_lite_*.py  + sbatch/
│   ├── origami_opt/        origami vessel optimisation scripts
│   └── various/            one-off tools (w7x_hsx/starlite boundary, simsopt_to_step/stl, browse_pngs)
├── scripts/             legacy SLURM templates only (scripts/sbatch/); Python scripts migrated to workflows/
├── ext/                 external libraries (built into conda env)
│   ├── simsopt/  flare/  moose/  firefly/  star_lite_design/
└── runs/                per-run outputs (gitignored) — logs, NetCDF, PNGs
```

All three path roots are on `sys.path` via `simsopt_playground.pth`:
- repo root → top-level package imports
- `ext/` → `import star_lite_design`
- `src/` → `from preprocessing.simsopt_io import load_design`

Workflow scripts live two levels below the repo root (`workflows/<task>/`), so they
compute `REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))`.

## Architecture overview

### `ext/simsopt/` — stellarator optimisation framework
Python + C++ library (pybind11); installed editable into the conda env. Key abstractions: `Optimizable` base class with automatic derivative graph; `BiotSavart` for coil fields; `BoozerSurface` for flux-surface solving; `SurfaceXYZTensorFourier` / `SurfaceRZFourier`. Serialisation: `simsopt._core.load` / `save` persist entire optimizable graphs to JSON (`data[0][0]` is typically the `BoozerSurface`).

### `ext/star_lite_design/` — Star_Lite coil and plasma optimisation
Importable Python package (exposed via `.pth` file). Key utilities in `utils/`: `PeriodicFieldLine` (X-point tracking), `PillPipeSDF` / `VesselDistance` / `CurveVesselDistance` (JAX-based signed-distance vessel representations). Optimisation scripts (e.g. `all_in_one/boozer_VV.py`) build the full L-BFGS-B objective over quasisymmetry + iota + coil penalties + vessel distance. Target: `nfp=2`, stellarator-symmetric, `~0.5 m` major radius, `~0.0875 T` on-axis field, `≤60 kA` currents.

### `ext/flare/` + `ext/moose/` — field-line tracing and mesh tools
Fortran/C libraries built with CMake and installed into the conda env. `moose` provides `Dataset`, `R3grid`, `Polygon2d`, `Torosurf`. `flare` provides `model` (initialise equilibrium from mgrid NetCDF) and `tasks.fieldline_connection` (trace field lines). Typical pipeline: `BiotSavart.to_mgrid()` → `model.init(boundary, equi3d)` → `tasks.fieldline_connection(grid_file, max_len)`.

### `ext/firefly/` — heat-load proxy
C++/Python extension to FLARE providing `heat_load_proxy` — a Monte Carlo scrape-off-layer calculation for fast heat-flux estimates on plasma-facing components.

## Workflows

Runnable scripts live under `workflows/<task>/` and run from the repo root:

| Script | Purpose |
|---|---|
| `workflows/connection_length/connection_length.py` | Connection length $L_c$ at a single $\phi$ slice — generates mgrid on-the-fly, traces field lines, saves PNG |
| `workflows/connection_length/connection_length_grid.py` | Same but 3×3 grid of 9 $\phi$ slices for a dataset of configs |
| `workflows/heat_flux/firefly_heat_flux.py` | Heat flux on plasma-facing components via Firefly's heat-load proxy (formerly `scripts/heat_flux.py`). Mesh params are an inline `&MmeshParameters` namelist (no `mmesh.ctr`); see [docs/firefly_mesh_vs_eirene_mesh.md](docs/firefly_mesh_vs_eirene_mesh.md) |
| `workflows/heat_flux/mmesh_phi_slice.py`, `mmesh_3x3_plot.py`, `plot_mmesh.py` | Magnetic-mesh slicing / visualisation helpers for the heat-flux pipeline |
| `workflows/emc3_lite/emc3_lite_*.py` | EMC3-Lite mesh / $L_c$ / heat-flux drivers and plots |
| `workflows/various/starlite_plasma_boundary.py` | Extract / export Star_Lite plasma boundary |
| `workflows/various/w7x_hsx_plasma_boundary.py` | Same for W7-X / HSX reference configs |
| `workflows/various/simsopt_to_step.py` / `simsopt_to_stl.py` | Export coil geometry to STEP (CAD) / STL |
| `workflows/various/browse_pngs.py` | Simple PNG viewer for output inspection |

Shared helpers live in `src/` (e.g. `from preprocessing.vessel import vessel_kisslinger_from_json`,
which absorbed the former `scripts/vessel_utils.py`).

Key CLI flags for `connection_length.py`:
```bash
python workflows/connection_length/connection_length.py \
    --json <path/to/design_opt_final.json> \
    --vessel even_bigger_torus   # or: json, extended, origami, big_torus
    --res 256 --nr 128 --nz 128 --nphi 64   # mgrid resolution
    --phi 0.0                                # toroidal angle [rad]
    --maxlen 50                              # max field-line length [m]
```

## Running tests

Run from the repo root with the conda env active:
```bash
python -m pytest ext/star_lite_design/tests/
python -m unittest ext/star_lite_design/tests/utils/test_curve_vessel_distance.py
python -m pytest ext/simsopt/tests/core/
```

Quick import check: `python scripts/test_imports.py`

Quick src/ import check:
```bash
python -c "from preprocessing.simsopt_io import load_design; print('OK')"
python -c "from run.manager import create_run_dir; print('OK')"
```

## Key conventions

- Vessel files use Kisslinger format (R/Z in **cm**); scripts pass `units='cm'` when loading, convert to metres internally.
- Simsopt uses SI units throughout (metres, Tesla, Amperes).
- JAX is used for GPU-accelerated gradient computation in the vessel SDF utilities. An activation script in the conda env prepends pip CUDA lib dirs onto `LD_LIBRARY_PATH` so they win over any system CUDA.
- `BoozerSurface.run_code` / `solve_residual_equation_exactly_newton` converges the flux-surface Newton solve; a failed solve returns a large surrogate objective to trigger line-search backtracking.
- **New workflows** write outputs to `runs/<task>/<run_id>/` (timestamped, each run self-contained). Legacy scripts still write data to `output/<task>/<config_tag>/` (e.g. `connection_length`; note `heat_flux*` already write to `runs/heat_flux/<config_tag>/`).
- **SLURM logs co-locate with the run's output.** Every sbatch script routes `--output`/`--error` into the same folder it writes data to (run-dir root), not a shared `output/logs/`. Because `#SBATCH --output=` can't use a computed `$CONFIG_TAG` (only literal paths + `%j`/`%A`/`%a`), fixed-config scripts hard-code the run-dir path and multi-job launchers pass `--output=` to child `sbatch` calls (see `workflows/connection_length/sbatch/lc_3x3.sh`, `workflows/emc3_lite/emc3_lite.sh`). SLURM auto-creates the leading log dir on this cluster. The old shared `output/logs/` bucket is deprecated.
- Mgrid and `.dat` trace files are cached — re-runs skip regeneration automatically (both in `runs/` and `output/`).
- Submit new 3×3 Lc jobs via `bash workflows/connection_length/sbatch/lc_3x3.sh` (outputs to `runs/`). Legacy: `scripts/sbatch/Lc_3x3.sbatch` (outputs to `output/`).
