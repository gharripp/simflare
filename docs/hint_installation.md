# HINT Installation on Hampton HPC

This document covers building HINT3D (Yasuhiro Suzuki's 3-D MHD equilibrium code) and
its pre-/post-processors into the `simflare` conda environment. It lives at
`ext/hint/` and mirrors the `ext/emc3_lite/` pattern: a single `build.sh` that compiles
against the conda env, with the executables living under `ext/hint/bin/`.

---

## Provenance (important)

This is **not** a clean upstream clone. The upstream `yasuhiro-suzuki/HINT3D` GitHub
repo is **private** — access must be requested by email from Prof. Suzuki — so it
cannot be cloned from this account. The source was **vendored from Georg Harrer's
patched tree** at `/data/common/georg.harrer/HINT/src/`, which carries ~7 uncommitted
bug fixes that HINT needs to run without crashing or producing NaNs. The diagnosis of
each fix is in `ext/hint/SESSION_LOG.md`.

Updating from upstream later requires: obtain access → clone branch `current` →
re-apply the `SESSION_LOG.md` fixes.

---

## Environment: `simflare`

No EMC3-style extra packages are needed — HINT only needs the base `simflare` env,
which already provides the full toolchain:

| Need | Provided by `simflare` env |
|------|----------------------------|
| Fortran/MPI compiler | `mpif90` (OpenMPI) |
| HDF5 (MPI variant) | `libhdf5_fortran`, `libhdf5_hl_fortran`, `libhdf5`, `libhdf5_hl` + `hdf5.mod` |
| NetCDF | `libnetcdff`, `libnetcdf` + `netcdf.mod` |

Activate:
```bash
source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate /data/common/raffael.wendlinger/envs/simflare
```

---

## Build

```bash
# From anywhere in the repo:
bash ext/hint/build.sh
```

The script, for each of `HINT MKVAC MKFLX MKLIM HMAG`:
1. wipes and recreates `ext/hint/build/<TOOL>/`,
2. symlinks the vendored `src/<TOOL>/*.f90` (for HINT, also links
   `stepa_modules/fline_method_mod.f90` as `stepa_mod.f90`, per manual §4.2),
3. copies the parameterized Makefile `makefiles/<TOOL>.mk` (env path via `$(HINT_ENV)`),
4. runs `make clean && make`,
5. copies the `.exe` into `ext/hint/bin/`.

Override the env with `HINT_ENV=/path bash ext/hint/build.sh`.

**Output binaries** (rpath baked to the env, so they run without activation):
```
ext/hint/bin/hint.exe   mkvac.exe   mkflx.exe   mklim.exe   hmag.exe
```

### Per-tool compiler flags (from Georg's working build)

| Tool  | FC | FFLAGS |
|-------|----|--------|
| HINT  | mpif90 | `-O2 -cpp -DNETCDF -ffree-line-length-none` |
| MKVAC | mpif90 | `-cpp -DNETCDF -ffree-line-length-none -fconvert=big-endian` |
| MKFLX | mpif90 | `-cpp -DNETCDF -ffree-line-length-none -fbacktrace` |
| MKLIM | mpif90 | `-cpp -DNETCDF -ffree-line-length-none -fbacktrace` |
| HMAG  | mpif90 | `-cpp -DNETCDF -ffree-line-length-none -fallow-argument-mismatch -std=legacy` |

All link `-lhdf5_hl_fortran -lhdf5_fortran -lhdf5_hl -lhdf5 -lnetcdff -lnetcdf`.

- `MKVAC`'s `-fconvert=big-endian` reads the LHD Fortran-binary `mgrid` (harmless for NetCDF mgrids).
- `HMAG`'s `-std=legacy -fallow-argument-mismatch` accommodate legacy NumRecipes code
  in `libnr.f90`; the interface-mismatch **warnings** during HMAG's compile are expected.
- `GPRTS` (needs PLplot, not in the env) and `MAGVAL` (MIPS export) are vendored but not built.

---

## Quick test

```bash
# All libraries resolve to the simflare env?
ldd ext/hint/bin/hint.exe | grep -E 'hdf5|netcdf|gfortran|mpi'

# Launch sanity (starts MPI, reads namelist from stdin):
mpirun -n 1 ext/hint/bin/hint.exe </dev/null
# Expected: prints "HINT (3DMPI) --- 3D EQUILIBRIUM CALCULATION CODE, VERSION 3.0.0"
# then a Fortran "End of file" on unit 5 (no namelist supplied) — that is success.
```

---

## Running a case

HINT is an MPI code — **submit via SLURM, never run on the login node** (see
`CLAUDE.local.md`). The MPI rank count must equal `iprocs*jprocs*kprocs` in the input
namelist.

1. Build inputs with MKVAC / MKFLX / MKLIM (each takes a short namelist).
2. `mpirun -n <ranks> ext/hint/bin/hint.exe < case.input > out_hint`
3. Post-process with `hmag.exe` (Poincaré, axis, ι, β) reading the HINT `*.mag.h5`.

Worked examples: Georg's LHD pipeline at `/data/common/georg.harrer/HINT/run_LHD/`
and the star_lite design_A notes in `ext/hint/SESSION_LOG.md`. The full user guide is
`ext/hint/manual.txt` (and `HINT.pdf`).

### Regression test (optional)

Reuse Georg's LHD inputs (the `*.vac.h5`/`*.flx.h5`/`*.limiter.h5` are large — symlink,
don't copy) and run a couple of outer iterations under SLURM; confirm the
magnetic-axis search converges with no NaN, matching `SESSION_LOG.md`.

---

## Rebuild

If a vendored source file or a Makefile changes:
```bash
bash ext/hint/build.sh    # always does a clean per-tool rebuild
```

## Related documentation

- `ext/hint/README.md` — short usage + provenance
- `ext/hint/manual.txt`, `ext/hint/HINT.pdf` — upstream user guide
- `ext/hint/SESSION_LOG.md` — the bug fixes and design_A debugging history
- `docs/emc3_installation.md` — the sibling Fortran-code install this mirrors
