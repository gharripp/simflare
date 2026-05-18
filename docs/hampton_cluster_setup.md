# Hampton University HPC — simflare Environment Setup

**Cluster wiki:** https://wiki.cas.hamptonu.edu/index.php?title=Main_Page

This document records everything learned during the initial environment setup session (May 2026) so future reinstalls are fast and painless.

---

## Cluster layout

| Path | What lives here |
|---|---|
| `/mnt/home/USER/` | NFS home (accessible from compute nodes via automount) |
| `/data/common/USER/` | Fast local storage — use this for conda envs, large builds, job output |
| `/data/common/software/install/miniconda3/` | Shared miniconda3 installation |

The simflare workspace lives at `/mnt/home/raffael.wendlinger/simflare/` and is accessible from compute nodes. The conda environment lives at `/data/common/raffael.wendlinger/envs/simflare/` (fast storage). This split is intentional and matches the convention used by other users on the cluster.

---

## One-time conda configuration

The shared miniconda is not user-writable, so direct named environments there. Add this to `~/.condarc`:

```yaml
pkgs_dirs:
    - /data/common/raffael.wendlinger/.conda/pkgs
envs_dirs:
    - /data/common/raffael.wendlinger/envs
```

With this in place, `conda create -n simflare ...` and `conda activate simflare` both work by name.

To source conda in a script or interactive session:
```bash
source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate simflare
```

The `~/.bashrc` auto-activates the simflare env when you SSH into `pirate`:
```bash
source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate /data/common/raffael.wendlinger/envs/simflare
```

---

## Step 1 — Create the conda environment

```bash
source /data/common/software/install/miniconda3/etc/profile.d/conda.sh

conda create -n simflare python=3.10 -c conda-forge -y

conda activate simflare

conda install -c conda-forge -y \
    gfortran \
    openmpi \
    mpi4py \
    netcdf-fortran \
    libnetcdf \
    hdf5 \
    lapack \
    numpy \
    scipy \
    matplotlib \
    sympy \
    f90nml \
    pyevtk \
    monty \
    "ruamel.yaml" \
    deprecated \
    cmake \
    git \
    make \
    pkg-config \
    compilers
```

> **Why `compilers`?** The plain `gfortran` conda package uses conda's own `ld` linker which loses the sysroot path and fails cmake's Fortran compiler check. The `compilers` package installs `gcc_linux-64` / `gfortran_linux-64` wrapper scripts that handle the sysroot correctly and expose `$FC`, `$CC`, `$CXX` env vars.

> **Conda solver speed:** The conda solver is extremely slow for large environments (can take 30–60+ minutes). If a `conda install` hangs, kill it and use `pip install` for Python-only packages instead.

---

## Step 2 — Install Python packages via pip

Prefer `pip` over `conda` for Python packages — it's orders of magnitude faster:

```bash
pip install simsopt netCDF4 pandas
```

> **simsopt note:** Use `pip install simsopt` (PyPI release). Installing from the personal fork (`pip install -e ./simsopt`) fails because GCC 14's `<ctime>` header requires `_GNU_SOURCE` to expose `timespec_get`, and the editable build does not pass that flag. If you need fork-specific patches, pass `CMAKE_ARGS="-DCMAKE_CXX_FLAGS=-D_GNU_SOURCE"` before the pip install:
> ```bash
> CMAKE_ARGS="-DCMAKE_CXX_FLAGS=-D_GNU_SOURCE" pip install -e ./simsopt
> ```

---

## Step 3 — Provide Boost headers for simsopt

simsopt's cmake looks for Boost ≥ 1.76 headers. If not found it tries to build Boost internally — which fails in the conda env because `cpp` is the preprocessor, not a C++ compiler. Fix: extract the headers directly:

```bash
wget "https://archives.boost.io/release/1.82.0/source/boost_1_82_0.tar.gz" -O /tmp/boost_1_82_0.tar.gz
tar -xzf /tmp/boost_1_82_0.tar.gz -C /tmp --strip-components=1 "boost_1_82_0/boost"
cp -r /tmp/boost $CONDA_PREFIX/include/
```

This is only needed when building the editable fork install; the PyPI `simsopt` ships its own headers.

---

## Step 4 — Build and install MOOSE

```bash
conda activate simflare

cd /mnt/home/raffael.wendlinger/simflare/moose
mkdir -p build && cd build

cmake .. \
    -DCMAKE_INSTALL_PREFIX=$CONDA_PREFIX \
    -DPython3_EXECUTABLE=$CONDA_PREFIX/bin/python \
    -DCMAKE_Fortran_COMPILER=$FC \
    -DCMAKE_C_COMPILER=$CC \
    -DCMAKE_CXX_COMPILER=$CXX

cmake --build . -j$(nproc)
cmake --install .

cd ../..
```

Verify:
```bash
ls $CONDA_PREFIX/lib/cmake/MOOSE/   # should contain moose-config.cmake
```

> **Must pass `$FC/$CC/$CXX`** (from the `compilers` package) explicitly to cmake. Do not use the bare `gfortran` binary — it triggers the GLIBC linker error.

---

## Step 5 — Build and install FLARE

FLARE discovers MOOSE automatically via the cmake config installed above.

```bash
cd /mnt/home/raffael.wendlinger/simflare/flare
mkdir -p build && cd build

cmake .. \
    -DCMAKE_INSTALL_PREFIX=$CONDA_PREFIX \
    -DPython3_EXECUTABLE=$CONDA_PREFIX/bin/python \
    -DCMAKE_Fortran_COMPILER=$FC \
    -DCMAKE_C_COMPILER=$CC \
    -DCMAKE_CXX_COMPILER=$CXX

cmake --build . -j$(nproc)
cmake --install .

cd ../..
```

Verify:
```bash
flare -h
```

---

## Step 6 — Build and install Firefly

```bash
cd /mnt/home/raffael.wendlinger/simflare/firefly
mkdir -p build && cd build

cmake .. \
    -DCMAKE_INSTALL_PREFIX=$CONDA_PREFIX \
    -DCMAKE_PREFIX_PATH=$CONDA_PREFIX \
    -DPython3_EXECUTABLE=$CONDA_PREFIX/bin/python \
    -DCMAKE_BUILD_TYPE=Release

cmake --build . -j$(nproc)
cmake --install .

cd ../..
```

Verify:
```bash
python -c "import firefly; print('firefly OK')"
```

> The `CMAKE_CXX_COMPILER` flag is unused by Firefly's cmake — that's expected, the warning is harmless.

---

## Step 7 — Add workspace to Python path

```bash
SITE_PKG=$(python -c "import site; print(site.getsitepackages()[0])")
echo "/mnt/home/raffael.wendlinger/simflare" > "$SITE_PKG/simsopt_playground.pth"
```

Verify:
```bash
python -c "import star_lite_design; print('star_lite_design OK')"
```

---

## Step 8 — Configure the FLARE database

`~/.flare` is read by FLARE at startup to locate model databases. The file already exists at `/mnt/home/raffael.wendlinger/.flare`. Ensure the `simflare` entry points to the correct data directory:

```ini
[database]
default: $HOME/DATABASE/flare
tutorial: $HOME/tutorial/flare/database
simflare: $HOME/data
```

---

## Verification

Run the smoke test from the repo root:

```bash
conda activate simflare
cd /mnt/home/raffael.wendlinger/simflare
python scripts/test_imports.py
```

Expected: `19/19 imports succeeded`

As of May 2026 the verified versions are:

| Package | Version |
|---|---|
| Python | 3.10.20 |
| numpy | 2.2.6 |
| scipy | 1.15.2 |
| matplotlib | 3.10.9 |
| pandas | 2.3.3 |
| simsopt | 1.10.6 |
| flare | 1.4.2 |
| moose | 1.4.5 |
| firefly | 1.0.2 |

---

## Known issues

| Issue | Cause | Fix |
|---|---|---|
| `cmake` Fortran compiler check fails with GLIBC linker errors | Bare `gfortran` uses conda's `ld` with broken sysroot | Install `compilers` package; pass `$FC/$CC/$CXX` to cmake |
| `pip install -e ./simsopt` fails with `timespec_get` not declared | GCC 14 `<ctime>` needs `_GNU_SOURCE` | Use `CMAKE_ARGS="-DCMAKE_CXX_FLAGS=-D_GNU_SOURCE"` or just `pip install simsopt` |
| Boost internal build fails (`cpp: fatal error: too many input files`) | conda `cpp` is the preprocessor, not a C++ compiler | Extract Boost headers manually (Step 3) or use `pip install simsopt` |
| `conda install` hangs for 30–60+ minutes | SAT solver struggles with large envs | Kill and use `pip install` instead |
