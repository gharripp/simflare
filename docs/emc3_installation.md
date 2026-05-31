# EMC3 Installation on Hampton HPC

This document covers building and installing both EMC3-Lite (standalone tracer) and
eelab/EMC3 (the EMC3-EIRENE Python toolkit) into the `emsimflare` conda environment.

---

## Environment: `emsimflare`

`emsimflare` is a clone of `simflare` with the additional packages needed for EMC3:

| Package | Purpose |
|---------|---------|
| `libtirpc` | XDR header + library needed by EMC3-Lite |
| `openmpi` / `mpifort` | MPI Fortran compiler used by EMC3/EIRENE |

**Create** (first time only — already done on Hampton HPC):
```bash
source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda create --clone /data/common/raffael.wendlinger/envs/simflare \
    -p /data/common/raffael.wendlinger/envs/emsimflare
conda activate /data/common/raffael.wendlinger/envs/emsimflare
conda install -c conda-forge libtirpc openmpi
```

**Activate**:
```bash
source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate /data/common/raffael.wendlinger/envs/emsimflare
```

---

## Part 1 — EMC3-Lite

EMC3-Lite is a standalone Fortran field-line tracing and Monte Carlo code that reads
XDR binary files. It lives at `ext/emc3_lite/` and is built with a single script.

### Source

Extracted from `software/emc3_lite_universal-bob_extra_features.tar.gz` into:
```
ext/emc3_lite/
├── Source/   # Fortran source files
├── XDR/      # XDR C library (libfxdr.a)
├── JOB/      # main program + makefile
└── build.sh  # build script (uses emsimflare env)
```

### Build

```bash
# From anywhere in the repo:
bash ext/emc3_lite/build.sh
```

The script:
1. Activates the `emsimflare` conda env's `gfortran` and libtirpc
2. Builds `XDR/libfxdr.a`
3. Builds `JOB/emc3_lite`

**Output binary**: `ext/emc3_lite/JOB/emc3_lite`

### Makefile patches applied

**Build mode**: The makefile ships in debug mode (`CP0 = $(FC) $(OPT)`) which includes
`-ffpe-trap=underflow` and `-finit-real=snan`.  These flags cause `SIGFPE`/`SIGSEGV`
for any compact-stellarator field (near-zero Bphi near coil wires triggers the
underflow trap before the Runge–Kutta OUTSIDE check can exit cleanly).  The makefile
has been switched to fast mode:
```makefile
# CP0    = $(FC) $(OPT)    # DEBUG  ← original, do not use for production
CP0    = $(FC) $(OP)       # FAST   ← current
```
See [`docs/emc3_lite_patches.md`](emc3_lite_patches.md) for the full diagnosis.

Two env-var hooks were added to the makefiles so the system-installed libtirpc is
not required:

- `XDR/makefile`: `TIRPC_INC ?= /usr/include/tirpc` (override at build time)
- `JOB/makefile`: `TIRPC_LDFLAGS ?=` and `SHLIB_UNDEF ?=`

The `build.sh` sets these from the conda env:
```bash
export TIRPC_INC="$CONDA_PREFIX_EMC3/include/tirpc"
export TIRPC_LDFLAGS="-L$CONDA_PREFIX_EMC3/lib -Wl,-rpath,$CONDA_PREFIX_EMC3/lib"
export SHLIB_UNDEF="-Wl,--allow-shlib-undefined"
```

The `--allow-shlib-undefined` flag is needed because the conda-forge cross-linker's
sysroot stubs lack versioned glibc symbols (`posix_spawn@GLIBC_2.15`, etc.).
These are present on the system's glibc 2.34 at runtime — the flag defers the check.

### Runtime deps

```
libgfortran.so.5  →  emsimflare env
libtirpc.so.3     →  emsimflare env (rpath baked in)
libc.so.6         →  system
```

### Quick test

```bash
ext/emc3_lite/JOB/emc3_lite
# Expected: prints "EMC3-LITE" then "END of file reached"
```

---

## Part 2 — eelab (EMC3 Python toolkit)

`eelab` is a CMake-based Python package that provides:
- `libEMC3.so` — 3-D edge plasma Monte Carlo library
- `eelab` Python package with an f2py interface to EMC3
- CLI tools: `eelab`, `mmesh`

It lives at `ext/eelab/` alongside:
- `ext/eelab/EMC3/` — EMC3 Fortran source (bundled in the eelab archive)
- `ext/eelab/EIRENE/` — cmake integration files for EIRENE (future use)
- `ext/eelab/eirene-master/` — EIRENE v1.2.0 source (future use)

### Patches applied to eelab

All CMake patches were made for offline/no-git-history builds:

| File | Patch |
|------|-------|
| `CMakeLists.txt` | git version fallback to `0.0.1`; EMC3 uses local `SOURCE_DIR`; `EIRENE` default changed to `OFF` |
| `EMC3/CMakeLists.txt` | git version fallback; `EIRENE` default `OFF` |
| `EMC3/src/CMakeLists.txt` | git describe fallback for version string |
| `src/python/CMakeLists.txt` | git describe fallback; autowrap path uses `${emc3_SOURCE_DIR}` instead of `_deps/emc3-src` |

### Build

```bash
ENV=/data/common/raffael.wendlinger/envs/emsimflare
export PATH="$ENV/bin:$PATH"

cmake -S ext/eelab -B ext/eelab/build \
    -DCMAKE_INSTALL_PREFIX="$ENV" \
    -DCMAKE_PREFIX_PATH="$ENV" \
    -DMOOSE=OFF -DFLARE=OFF -DFIREFLY=OFF -DGUI=OFF \
    -DCMAKE_Fortran_COMPILER="$ENV/bin/mpifort" \
    -DCMAKE_C_COMPILER="$ENV/bin/gcc"

make -C ext/eelab/build -j4
make -C ext/eelab/build install
```

**MOOSE/FLARE/FIREFLY=OFF**: already installed in `emsimflare` from
`ext/moose`, `ext/flare`, `ext/firefly`. Found via `CMAKE_PREFIX_PATH`.

**EIRENE=ON** (default): eelab cmake copies `software/eirene.zip` to the build dir,
extracts it, and checks out the 2017 version (`c7c92fac`) required by eelab's EIRENE
integration. The zip contains a full git repository — the `EIRENE_LOCAL_ZIP` cmake
variable points to our local copy to skip the login-protected network download.

### Installed files

```
emsimflare/
├── lib64/libEMC3.so            # EMC3 plasma transport library
├── lib64/libEIRENE.so          # EIRENE neutral gas library
├── lib64/cmake/EMC3/           # cmake package config
├── lib64/cmake/EIRENE/         # cmake package config
├── include/emc3/               # Fortran .mod files
├── include/eirene/             # Fortran .mod files
├── lib64/python3.10/site-packages/eelab/   # Python package + f2py.so
├── bin/eelab                   # CLI tool
├── bin/mmesh                   # mesh inspection CLI
└── bin/emc3_eirene             # coupled EMC3-EIRENE executable
```

A `.pth` file at `lib/python3.10/site-packages/emsimflare_lib64.pth` ensures Python
finds packages installed to `lib64/python3.10/site-packages/`.

### Quick test

```bash
python3 -c "import eelab; print(eelab.__version__)"
# Expected: 1.3.1-dirty
eelab --help
emc3_eirene 2>&1 | head -2
# Expected: "---------------EMC3/EIRENE---------------------"
```

---

## Rebuild procedure

If EMC3-Lite source or makefile is changed:
```bash
bash ext/emc3_lite/build.sh
```

If eelab source or cmake patches are changed:
```bash
rm -rf ext/eelab/build
# re-run cmake + make + make install (commands above)
```

---

## Related documentation

- [`docs/emc3_lite_patches.md`](emc3_lite_patches.md) — makefile build-mode patch and `.gou`
  format bugs discovered during the first designA test run
- [`docs/flare_mmesh_patches.md`](flare_mmesh_patches.md) — patches to `ext/flare/`
