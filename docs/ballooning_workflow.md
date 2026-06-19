# Ballooning stability workflow

Local ideal-MHD **ballooning stability** scans for simflare designs. Given a
design JSON, the workflow builds a VMEC equilibrium (if one isn't cached), runs a
Boozer transform, and solves a 1-D finite-element ballooning eigenproblem on each
flux surface, producing a `λ_max(s)` stability profile.

- **Compute code**: [`ext/ballooning/`](../ext/ballooning/) — vendored unchanged
  from Georg Harrer's `cluster/ballooning/` ("Nikita-style" local ideal
  ballooning). See [ext/ballooning/README.md](../ext/ballooning/README.md).
- **Workflow**: [`workflows/ballooning/sbatch/`](../workflows/ballooning/sbatch/)
  — launcher `ballooning.sh` + job `ballooning.sbatch`.

---

## Pipeline overview

```
simsopt JSON
    │
    ▼  workflows/hint/run_vmec_from_json.py  (only if no wout cached / WOUT unset)
VMEC (fixed-boundary, finite-β)   → wout_<tag>.fixed_*.nc   (carries presf)
    │
    ▼  booz_xform  (Boozer coordinate transform, mboz × nboz)
Boozer geometry per flux surface  (|B|², metric g^aa/g^pa/g^pp, curvature κ)
    │
    ▼  ext/ballooning  (1-D FEM generalized eigenproblem, balloon_pyfem.Grid1D)
λ_max(s) = −ω²  over ns surfaces × nalpha × nalpha0 field lines
    │
    ▼  matplotlib + CSV/NPZ/JSON
<tag>_ballooning_profile.{csv,png,pdf} + _scan.npz + _summary.json
```

The wout is **cached**: a re-run reuses an existing `wout_<tag>*.nc` in the run
dir (delete it to force a VMEC rebuild), mirroring the mgrid/`.dat` caching
convention used elsewhere in the repo.

---

## Prerequisite: install `booz_xform` (one-time)

The scan needs `booz_xform` (the Boozer-transform wrapper), which is **not** in
the base `simflare` env. **`pip install booz_xform` fails here** (its C++/cmake
build does not complete under the conda gcc-14 toolchain). Install the prebuilt
conda-forge binary instead — verified via `conda install --dry-run` to be
non-disruptive (it only bumps `ca-certificates`/`openssl`; `numpy`, `scipy`,
`libnetcdf`, `libstdcxx` are untouched, so the hand-built VMEC/FLARE/FIREFLY
Fortran libraries are safe):

```bash
bash ext/ballooning/install_booz_xform.sh
# equivalently:
conda install -p /data/common/raffael.wendlinger/envs/simflare -c conda-forge booz_xform
```

The job guards on this and exits with the install hint if `booz_xform` is missing.

---

## Running

From the repo root, `JSON` is the only required input:

```bash
# quick login-class smoke test (low resolution, finite beta)
JSON=/data/common/raffael.wendlinger/data/pf_star_flake/pf_star_flake.json \
    SMOKE=1 bash workflows/ballooning/sbatch/ballooning.sh

# production scan
JSON=/data/common/raffael.wendlinger/data/star_flake/star_flake.json \
    BETA_PERCENT=0.5 bash workflows/ballooning/sbatch/ballooning.sh

# reuse an existing finite-pressure wout (skips VMEC entirely)
JSON=.../design.json WOUT=/path/to/wout_finite_beta.nc \
    bash workflows/ballooning/sbatch/ballooning.sh

# override the pressure scale fed to the scan (sets the scan's --p0)
JSON=.../design.json P0=0.88 bash workflows/ballooning/sbatch/ballooning.sh

squeue -u $USER          # monitor
```

### Environment variables

| Var | Default | Meaning |
|---|---|---|
| `JSON` | *(required)* | simsopt design JSON; run dir = `runs/ballooning/<json_folder>` |
| `BETA_PERCENT` | `0.01` | VMEC pressure seed [%] = plasma β × 100, so the default is **β = 0.0001 (0.01%)**, matching STAR_LITE's low-field / low-density regime. **Must be > 0** — ballooning is pressure-driven; a vacuum equilibrium is trivially stable. **STAR_LITE-specific** — use a (much higher) reactor-appropriate value for other devices |
| `IMIN` | `0.0` | VMEC toroidal-**current** seed [A] — sets the current profile, independent of β (default `0` = current-free equilibrium); see *Equilibrium seed* below |
| `WOUT` | *(unset)* | use this finite-pressure wout directly and **skip VMEC** |
| `P0` | *(unset)* | override the pressure scale passed to the scan (`--p0`, Pa); otherwise the scan reads the wout's `presf[0]` |
| `SMOKE` | `0` | `1` → low-res scan (mboz/nboz 12, nturn 2, ns 3, nalpha 2, nalpha0 3) |
| `MBOZ`,`NBOZ` | `24`,`24` | Boozer resolution |
| `NTURN` | `8` | field-line length [poloidal turns] |
| `NS`,`S_MIN`,`S_MAX` | `11`,`0.05`,`0.95` | flux-surface scan |
| `NALPHA`,`NALPHA0` | `8`,`7` | field-line label sampling |
| `TIME`,`MEM`,`CPUS` | `12:00:00`,`64G`,`32` | Slurm walltime / memory / threads (scan's `eigh` uses OpenBLAS threads) |

---

## Equilibrium seed: pressure vs. current

The VMEC equilibrium is seeded by `workflows/hint/run_vmec_from_json.py` from two
**independent** knobs (see `run_vmec_from_json.py:76-117`):

- **Pressure profile** — *derived from plasma β*. With on-axis field `B₀`,
  `p0 = β·B₀²/μ₀` and a linear profile `p(s) = p0·(1 − s)` (`am = [p0, −p0]`).
  This is the ballooning drive, so `BETA_PERCENT` directly controls how unstable
  the equilibrium can be.
- **Current profile** — *a separate input, NOT derived from β*. Controlled by
  `IMIN` [A]: `ac = [0, 4·IMIN, −4·IMIN]` (a `power_series` `I'(s)`) with
  `curtor = 4·IMIN/6`. **The default `IMIN = 0` gives a current-free
  (pressure-only) equilibrium** — `curtor = 0`, flat current profile. Raise
  `IMIN` only if you want to seed net toroidal current (e.g. to study its effect
  on ballooning stability).

So β sets pressure, `IMIN` sets current; changing one does not touch the other.

## Interpreting λ

The scan solves the local ideal-ballooning eigenvalue problem and reports
**`λ = −ω²`** — the largest eigenvalue on each flux surface (`λ_max(s)`):

| λ | ω² | meaning |
|---|---|---|
| **λ < 0** | ω² > 0 | real frequency → oscillatory → **stable** |
| **λ = 0** | 0 | marginal |
| **λ > 0** | ω² < 0 | imaginary frequency → exponential growth → **ballooning-unstable** |

- A surface is flagged unstable when `λ_max(s) > 0`; `*_summary.json`'s
  `unstable_surfaces` lists them and `lambda_max_global` is the worst case over
  all surfaces. In the smoke run `lambda_max_global = −3.5e-4` (< 0) ⇒ stable.
- **More positive λ ⇒ more unstable** (larger growth rate, roughly `γ ≈ √λ` in
  the code's normalization); more negative ⇒ larger stability margin. Treat the
  magnitude as a *relative* indicator (internal normalization), not a calibrated
  physical growth rate, unless benchmarked.
- **Sign-convention caveat:** the upstream script flags `λ>0 = unstable` as
  *"pending benchmark verification"*, so treat the stable/unstable labelling as
  provisional until cross-checked against a known case (see *Caveats*).

## Outputs (`runs/ballooning/<config_tag>/`)

```
runs/ballooning/<config_tag>/
├── <config_tag>.json                       # copy of the input JSON (provenance)
├── wout_<config_tag>.fixed_*.nc            # VMEC equilibrium (+ VMEC byproducts)
├── <config_tag>_ballooning_profile.csv     # s, lambda_max, alpha/alpha0 of the max
├── <config_tag>_ballooning_profile.png/.pdf # lambda_max(s) plot — lambda>0 shaded
│                                            #   red (unstable) / lambda<0 green (stable);
│                                            #   regenerated by workflows/ballooning/ballooning_plot.py
├── <config_tag>_ballooning_scan.npz        # full s × alpha × alpha0 lambda array
├── <config_tag>_ballooning_summary.json    # lambda_max_global, unstable_surfaces, params
└── logs/                                    # SLURM .out/.err
```

`*_summary.json` lists `unstable_surfaces` (where λ > 0) and `lambda_max_global`.

---

## Caveats

- **Pressure is the drive.** Run at finite `BETA_PERCENT` (or supply a finite
  `P0` / a pressurized `WOUT`). At β = 0 the λ(s) profile is degenerate
  (≈ stable everywhere) regardless of geometry.
- **λ sign convention is unverified upstream.** The scan reports `λ = −ω²` and
  flags `λ > 0` as unstable, but its own note marks this *"pending benchmark
  verification"*. Treat the stable/unstable labelling as provisional until
  cross-checked against a known case (e.g. Georg's
  `cluster/.../device_well_scan_ballooning/login_smoke` outputs).
- **Fixed-boundary equilibrium.** VMEC uses the design's optimization surface as
  the boundary (no coil mgrid / free-boundary edge). Edge ballooning behaviour may
  differ from a free-boundary equilibrium; switch to a free-boundary `WOUT` if
  edge accuracy matters.

---

## Provenance

The compute code is vendored verbatim from
`/data/common/georg.harrer/cluster/ballooning/` (`run_vmec_ballooning_scan.py`,
`balloon_pyfem.py`, `balloon_basis.py`). The simflare workflow (launcher +
`.sbatch` + the VMEC-if-necessary wiring) is original; the VMEC step reuses
[workflows/hint/run_vmec_from_json.py](../workflows/hint/run_vmec_from_json.py).
