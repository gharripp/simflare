# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment

All work runs inside the `simflare` conda environment:
```bash
conda activate simflare
```

This activates `python`, `mpirun`, `flare`, and all Python packages (simsopt, moose, flare, star_lite_design).

## Running scripts

Scripts are run directly with python after activating the environment:
```bash
python scripts/connection_length.py --json path/to/design_opt_final.json
python scripts/connection_length_grid.py --json path/to/design_opt_final.json
python scripts/connection_length_grid.py --debug   # first config only
```

For MPI-parallel optimization scripts:
```bash
mpirun -n 4 python star_lite_design/all_in_one/boozer_VV.py
```

## Running tests

`star_lite_design` has its own `unittest`-based test suite. Tests must be run from the repo root and rely on design files in `star_lite_design/designs/`:
```bash
python -m pytest star_lite_design/tests/
# or a single test file:
python -m unittest star_lite_design/tests/utils/test_curve_vessel_distance.py
```

`simsopt`'s own tests live in `simsopt/tests/` and use pytest:
```bash
python -m pytest simsopt/tests/core/
python -m pytest simsopt/tests/field/test_biotsavart.py
```

## Architecture overview

This workspace integrates four independent projects:

### 1. `simsopt/` — stellarator optimisation framework (personal fork)
- Python + C++ library (pybind11). Installed editable (`pip install -e ./simsopt`).
- Key abstractions: `Optimizable` base class with automatic derivative graph; `BiotSavart` for coil fields; `BoozerSurface` for flux-surface solving; `SurfaceXYZTensorFourier` / `SurfaceRZFourier` for surface representations.
- Serialisation: `simsopt._core.load` / `save` persist entire optimizable graphs to JSON. The JSON format stores a flat or nested list where `data[0][0]` is typically the `BoozerSurface` and its `.biotsavart` / `.surface` attributes give the coils and plasma boundary.
- `simsoptpp` (C++ extension) provides low-level curve/field computations accessed from Python.

### 2. `star_lite_design/` — Star_Lite coil and plasma optimisation scripts
- Importable Python package (added to `sys.path` via a `.pth` file, not installed).
- **`utils/`** — differentiable custom objective terms extending simsopt's `Optimizable`:
  - `PeriodicFieldLine`: finds and tracks closed field lines (X-points) as optimizable objects.
  - `PillPipeSDF` / `VesselDistance` / `CurveVesselDistance`: signed-distance-field vessel representations (JAX-based, GPU-accelerated gradients).
  - `BoozerResidual`, `CurveBoozerSurfaceDistance`, `ModBOnFieldLine`, `CurrentBound`, `MagneticWell`, etc. — penalty/objective terms used in the optimisation scripts.
  - `stage_2.py` — reusable stage-II optimisation routines (normal-field minimisation, distance penalties).
- **Optimisation scripts** (e.g. `all_in_one/boozer_VV.py`, `original_optimization/boozerQA.py`) load a design JSON, construct the full objective (quasisymmetry + iota + coil penalties + X-point constraints + vessel distance), and drive L-BFGS-B via `scipy.optimize.minimize`.
- Designs are stored as simsopt JSON files in `star_lite_design/designs/` and `star_lite_design/convert/`.

### 3. `flare/` + `moose/` — field-line tracing and mesh tools
- Fortran/C libraries built with CMake and installed into the conda env. Accessed from Python via the `flare` and `moose` packages.
- `moose` provides `Dataset`, `R3grid`, `Polygon2d`, `Torosurf` (vessel surfaces in Kisslinger format), and `remove_nodes2d`.
- `flare` provides `model` (initialise magnetic equilibrium from an mgrid NetCDF file) and `tasks.fieldline_connection` (trace field lines to a wall and compute connection lengths).
- The typical FLARE pipeline: generate mgrid from simsopt `BiotSavart.to_mgrid()` → `model.init(boundary, equi3d)` → `tasks.fieldline_connection(grid_file, max_len)`.
- FLARE reads `~/.flare` to locate databases; the `simflare` entry points to `data/` in this repo.

### 4. `scripts/` — standalone analysis scripts
- `connection_length.py`: computes and plots field-line connection length $L_c$ at a single toroidal $\phi$ slice. Reads a simsopt JSON, generates an mgrid on-the-fly, initialises FLARE, traces field lines, and plots results with vessel and LCFS overlays.
- `connection_length_grid.py`: same logic but iterates over 9 $\phi$ slices and/or multiple config directories, producing a grid plot per config.
- `simsopt_to_step.py` / `simsopt_to_stl.py`: export coil geometry to CAD formats.
- `browse_pngs.py`: simple PNG viewer for inspecting output images.

## Data layout

- `data/` — FLARE database for this project (`simflare` entry in `~/.flare`). Vessel boundary files live in `data/boundries/` as `.kisslinger` files (R/Z in cm) or `.csv`.
- `output/` — optimisation and analysis outputs (VTK, JSON checkpoints, PNGs). Scripts write to `output/<task>/<config_tag>/`.

## Key conventions

- Vessel files use Kisslinger format (R/Z in **cm**) by default; scripts pass `units='cm'` when loading and convert to metres internally.
- Simsopt uses SI units throughout (metres, Tesla, Amperes).
- Star_Lite target: `nfp=2`, stellarator-symmetric, `~0.5 m` major radius, `~0.0875 T` on-axis field, `≤60 kA` coil currents.
- JAX is used for GPU-accelerated gradient computation in the vessel SDF utilities (`pillpipevessel.py`). Ensure the conda `LD_LIBRARY_PATH` activation script is in place if running on GPU (see README §2).
- `BoozerSurface.run_code` / `solve_residual_equation_exactly_newton` converges the flux-surface Newton solve before/during optimisation; a failed solve returns a large surrogate objective to trigger line-search backtracking.
