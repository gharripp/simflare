# SIMSOPT Playground

A stellarator design workspace combining [SIMSOPT](https://github.com/hiddenSymmetries/simsopt), [FLARE](https://gitlab.com/hfrerichs/flare), and [MOOSE](https://gitlab.com/hfrerichs/moose) in a single environment. The `star_lite_design` repository contains the coil and plasma optimization scripts for the Star_Lite configuration.

## Repository Structure

```
SIMSOPT_Playgrund/
├── flare/              # Field Line Analysis and Reconstruction Environment
├── firefly/            # Heat-load proxy extension for FLARE
├── moose/              # Multi-purpose Object Oriented Scientific Extension library
├── simsopt/            # Stellarator optimization framework (personal fork)
├── star_lite_design/   # Star_Lite coil/plasma design scripts
├── scripts/            # Utility scripts (geometry conversion, particle tracing, …)
├── data/               # FLARE database for this project (simflare database)
└── output/             # Optimization output files
```

## Prerequisites

### System tools (install via your OS package manager)

- `cmake >= 3.15`
- `gawk`
- `git`
- A C compiler (e.g. `gcc`)

On Ubuntu/Debian:
```bash
sudo apt install cmake gawk git gcc build-essential pkg-config
```

### Conda / Mamba

Install [Miniforge](https://github.com/conda-forge/miniforge) or Miniconda if not already available. All Python dependencies and Fortran/MPI toolchains are managed through conda.

---

## 1 — Clone this repository and its subprojects

Clone the main workspace:
```bash
git clone <this-repo-url> SIMSOPT_Playgrund
cd SIMSOPT_Playgrund
```

Clone the four subprojects into the workspace root:
```bash
# FLARE — field line tracer and magnetic mesh generator
git clone https://gitlab.com/hfrerichs/flare.git flare

# MOOSE — scientific library that FLARE depends on
git clone https://gitlab.com/hfrerichs/moose.git moose

# SIMSOPT — personal fork (adds Star_Lite-specific patches)
git clone https://github.com/RafWen98/simsopt.git simsopt

# Star_Lite design scripts
git clone https://github.com/RafWen98/star_lite_design_raffi.git star_lite_design

# Firefly — heat-load proxy extension for FLARE
git clone https://gitlab.com/hfrerichs/firefly.git firefly
```

---

## 2 — Create the `simflare` conda environment

Create a new conda environment with Python 3.10 and all required dependencies:

```bash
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
    numpy ">=2.0" \
    scipy \
    matplotlib \
    sympy \
    f90nml \
    pyevtk \
    monty \
    ruamel.yaml \
    deprecated
```

For GPU-accelerated JAX (requires an NVIDIA GPU with CUDA 12):
```bash
pip install "jax[cuda12]"
```

`jax[cuda12]` ships its own CUDA libraries as pip packages (`nvidia-cusparse-cu12`, `nvidia-nvjitlink-cu12`, etc.). If any CUDA libraries are also present in the conda env or on `LD_LIBRARY_PATH` (e.g. from a system CUDA toolkit install), the dynamic linker may pick up the wrong version and JAX will fail to initialise the GPU with a `cuSPARSE not found` error.

Fix: create a conda activation script that prepends the pip CUDA lib dirs so they always win:

```bash
mkdir -p $CONDA_PREFIX/etc/conda/activate.d $CONDA_PREFIX/etc/conda/deactivate.d

cat > $CONDA_PREFIX/etc/conda/activate.d/jax_cuda_libs.sh << 'EOF'
#!/bin/bash
_SP="${CONDA_PREFIX}/lib/python3.10/site-packages/nvidia"
export CUDA_LD_LIBRARY_PATH_BACKUP="${LD_LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="\
${_SP}/nvjitlink/lib:\
${_SP}/cusparse/lib:\
${_SP}/cublas/lib:\
${_SP}/cuda_runtime/lib:\
${_SP}/cudnn/lib:\
${CONDA_PREFIX}/lib:\
/usr/local/cuda-12.6/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
unset _SP
EOF

cat > $CONDA_PREFIX/etc/conda/deactivate.d/jax_cuda_libs.sh << 'EOF'
#!/bin/bash
export LD_LIBRARY_PATH="${CUDA_LD_LIBRARY_PATH_BACKUP:-}"
unset CUDA_LD_LIBRARY_PATH_BACKUP
EOF
```

Also remove any `LD_LIBRARY_PATH` line pointing to CUDA from `~/.bashrc` — the activation script handles it and the duplicate causes warnings on every `conda activate`.

Reactivate and verify:
```bash
conda activate simflare
python -c "import jax; print(jax.devices())"   # expect [CudaDevice(id=0)]
```

For CPU-only JAX:
```bash
pip install jax
```

---

## 3 — Build and install MOOSE

MOOSE is a Fortran/C library that FLARE depends on. It must be built and installed into the conda environment before FLARE.

```bash
conda activate simflare

cd moose
mkdir -p build && cd build

cmake .. \
    -DCMAKE_INSTALL_PREFIX=$CONDA_PREFIX \
    -DPython3_EXECUTABLE=$CONDA_PREFIX/bin/python \
    -DCMAKE_Fortran_COMPILER=$CONDA_PREFIX/bin/gfortran

cmake --build . -j$(nproc)
cmake --install .

cd ../..
```

Verify the installation:
```bash
ls $CONDA_PREFIX/lib/cmake/MOOSE/   # should contain moose-config.cmake
```

---

## 4 — Build and install FLARE

FLARE discovers MOOSE automatically via the CMake config installed in the previous step.

```bash
cd flare
mkdir -p build && cd build

cmake .. \
    -DCMAKE_INSTALL_PREFIX=$CONDA_PREFIX \
    -DPython3_EXECUTABLE=$CONDA_PREFIX/bin/python \
    -DCMAKE_Fortran_COMPILER=$CONDA_PREFIX/bin/gfortran

cmake --build . -j$(nproc)
cmake --install .

cd ../..
```

Verify:
```bash
flare -h   # should print the FLARE usage message
```

---

## 5 — Build and install Firefly

Firefly is a heat-load proxy extension that builds on top of FLARE and MOOSE. It must be built after both MOOSE and FLARE are installed.

```bash
cd firefly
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

> The libcurl version-info warnings printed by cmake are harmless and can be ignored.

Verify:
```bash
python -c "import firefly; print('firefly OK')"
```

---

## 6 — Install SIMSOPT (editable)

Install the local SIMSOPT fork in editable mode so that changes to the source are reflected immediately:

```bash
conda activate simflare
pip install -e ./simsopt
```

Verify:
```bash
python -c "import simsopt; print(simsopt.__version__)"
```

---

## 7 — Add the workspace to the Python path

This makes `star_lite_design` and the top-level `scripts/` importable as Python packages without any further installation:

```bash
SITE_PKG=$(python -c "import site; print(site.getsitepackages()[0])")
echo "$PWD" > "$SITE_PKG/simsopt_playground.pth"
```

Verify:
```bash
python -c "import star_lite_design; print('OK')"
```

---

## 8 — Configure the FLARE database

FLARE reads `~/.flare` at startup to locate its model databases. Create the file with the following content (adjust paths if your workspace is not at `~/SIMSOPT_Playgrund`):

```ini
[database]
default: $HOME/DATABASE/flare
tutorial: $HOME/tutorial/flare/database
simflare: $HOME/SIMSOPT_Playgrund/data
```

The `simflare` entry points to the `data/` directory in this repo, which is the database used by the Star_Lite design scripts.

> The `.flare` file in the repo root contains the same configuration and can be symlinked:
> ```bash
> ln -sf $PWD/.flare ~/.flare
> ```

---

## 9 — Verify the full setup

```bash
conda activate simflare

# MOOSE / FLARE
flare -h

# Firefly
python -c "import firefly; print('firefly OK')"

# SIMSOPT
python -c "import simsopt; print('simsopt', simsopt.__version__)"

# mpi4py
python -c "from mpi4py import MPI; print('mpi4py rank', MPI.COMM_WORLD.Get_rank())"

# star_lite_design
python -c "import star_lite_design; print('star_lite_design OK')"
```

---

## Quick-start (subsequent sessions)

Every new shell session only requires:
```bash
conda activate simflare
```

All tools (`flare`, `python`, `mpirun`, …) are then on `PATH`, and all Python packages are available.

---

## Dependency overview

| Component | Language | Build system | Depends on |
|---|---|---|---|
| MOOSE | Fortran / C | CMake | OpenMPI, LAPACK, netcdf-fortran |
| FLARE | Fortran / C / Python | CMake | MOOSE, Python + NumPy, mpi4py |
| Firefly | C++ / Python | CMake | FLARE, MOOSE |
| SIMSOPT | Python / C++ | scikit-build-core | NumPy, SciPy, JAX, pybind11 |
| star\_lite\_design | Python | — (editable via `.pth`) | SIMSOPT |
