# EMC3-EIRENE workflow

Design decisions, investigation findings, and caveats behind
`workflows/emc3_eirene/setup.py`.  For the software installation (building
libEMC3.so, libEIRENE.so, eelab) see [emc3_installation.md](emc3_installation.md).
For the distinction between the Firefly mesh and the EMC3 mesh see
[firefly_mesh_vs_eirene_mesh.md](firefly_mesh_vs_eirene_mesh.md).

---

## TL;DR

| Question | Answer |
|---|---|
| Script | `workflows/emc3_eirene/setup.py` |
| Launcher | `bash workflows/emc3_eirene/sbatch/emc3_setup.sbatch --design-json ... --vessel ...` |
| Mesh generator | FLARE **structured** (`generic`) layout; FLARE writes `grid3D.dat` natively |
| LCFS source | Tier 1: homothetic scaling from simsopt reference surface (default); Tier 2: HINT `flx_*.nc` psi_N=1; Tier 3: `--lcfs-contour FILE` (Andrew's manifold code) |
| What's automated | mgrid, guiding contours, structured base mesh + flux tubes, all input files, sbatch script |
| Key physics caveat | **The simsopt JSON surface is NOT the LCFS** — it is the last surface for which the coils were optimised. The true LCFS lies further out, set by X-point manifolds. See [LCFS caveat](#the-simsopt-surface-is-not-the-lcfs) below. |
| Other caveats | `input.eir` surface indices are mesh-size dependent; single-zone SOL only |

---

## Pipeline overview

```
design.json
    │
    ├── 1. BiotSavart.to_mgrid()          →  mgrid.nc  (NetCDF, Bfield on R-Z-φ grid)
    │
    ├── 2. FLARE model.init()             →  loads mgrid + vessel boundary
    │
    ├── 3. FLARE mmesh unstructured       →  mmesh.nc   (flux-tube mesh)
    │      (tasks: inner_boundary +
    │       flux_tubes, no base_mesh)
    │
    ├── 4. Python conversion              →  geometry/grid3D.dat
    │       mmesh.nc → EMC3 ASCII                  geometry/BFIELD_STRENGTH
    │
    ├── 5. Write geometry files           →  geometry/input.geo
    │                                           geometry/input.n0g
    │                                           geometry/.geometry
    │                                           geometry/PLATES_MAG  (empty)
    │                                           geometry/ADD_SF_N0   (empty)
    │
    ├── 6. Write simulation input files   →  sim/input.par
    │                                           sim/input.num
    │                                           sim/input.ctr
    │                                           sim/input.eir
    │                                           sim/input.n0g  (copy)
    │
    └── 7. Write SLURM script             →  run_emc3_eirene.sbatch
               (with fort.N symlinks
                and output dirs)
```

---

## The simsopt surface is NOT the LCFS

**This is the single most important physics fact for the EMC3 mesh.**

The surface stored in the simsopt JSON (`data[0][0].surface`) is the *optimization
reference surface* — the outermost surface the coil geometry was optimised to enclose.
It is **not** the Last Closed Flux Surface (LCFS).  Nested, closed flux surfaces
exist *outside* of it, and the true LCFS lies further out still, determined by the
stable/unstable manifolds of the X-points (heteroclinic tangles).

**Consequence for the mesh:** the inner boundary of the EMC3 SOL mesh (the core
boundary, radial index ir=0) should be AT the true LCFS, not at the simsopt
reference surface.  Using the simsopt surface as the core boundary places the entire
mesh *inside the confined plasma* — the actual SOL (between the real LCFS and the
vessel wall) would be absent.

### Three-tier LCFS sources

The script supports three ways to supply the LCFS contour, in increasing accuracy:

| Tier | Flag | Source | Status |
|---|---|---|---|
| 1 (default) | `--contours lcfs_nested` | Homothetic scaling of simsopt reference surface to fractions 0.98–`--sol-outer-frac` | Working; approximate |
| 2 | `--contours hint [--hint-flx FILE]` | HINT psi_N=1 contour from `flx_*.nc` | Requires a completed HINT run |
| 3 | `--lcfs-contour FILE` | Direct R/Z contour file (Andrew's manifold tracing) | Planned |

**Tier 1 detail:** `--inner-frac 0.98` places the inner-boundary pair at 98–100%
of the simsopt reference surface (the innermost approximation of the LCFS), and
`--sol-outer-frac 1.5` (default) places the outermost guiding contour at 150% of
the reference surface, reaching into the SOL toward the vessel wall.  These are
approximate surfaces — homothetic copies of the LCFS shape, not real flux surfaces —
but they give FLARE's interpolating base-mesh generator enough structure to build a
SOL mesh that spans from ≈LCFS to ≈1.5× the LCFS size.

**Tier 2 detail:** `hint_lcfs_contour(flx_nc_path, phi_deg)` in
`src/preprocessing/hint_flux.py` extracts the psi_N=1 level set at the requested
toroidal angle from HINT's `norm_s` field.  This is the free-boundary equilibrium
LCFS — more accurate than homothetic scaling, especially for finite-β or
configurations where the optimized surface sits well inside the true LCFS.  Requires
a HINT run (see `workflows/hint/`).

**Tier 3 detail:** once Andrew's hyperbolic tracing code is available, pass the
output (an ordered R/Z text file, metres) to `--lcfs-contour FILE`.  This bypasses
both scaling and HINT entirely.

---

## Structured FLARE mesh pipeline

The script uses FLARE's **structured `generic` layout** with pre-supplied
inner-boundary and guiding-contour files (skipping FLARE's `inner_boundary` task,
which would run Poincaré tracing and fail on chaotic configurations).

```
design.json
    │
    ├── 1. BiotSavart.to_mgrid()            →  mgrid.nc
    │
    ├── 2. FLARE model.init()               →  loads mgrid + vessel boundary
    │
    ├── 3. LCFS contour (tier 1/2/3)        →  1st_inner_boundary0.dat
    │      + homothetic SOL contours               2nd_inner_boundary0.dat
    │                                              gc1.dat … gcN.dat
    │
    ├── 4. FLARE mmesh structured           →  geometry/grid3D.dat (FLARE-native)
    │      (base_mesh + flux_tubes +               geometry/bfield.dat
    │       n0_domain tasks)                       geometry/input.geo
    │                                              geometry/input.N0G
    │
    ├── 5. Write remaining geometry files   →  geometry/.geometry
    │                                           geometry/PLATES_MAG
    │                                           geometry/ADD_SF_N0
    │
    ├── 6. Write simulation input files     →  sim/input.par  sim/input.num
    │                                           sim/input.ctr  sim/input.eir
    │                                           sim/input.n0g
    │
    └── 7. Write SLURM script               →  run_emc3_eirene.sbatch
```

The structured generator's `n0_domain` task writes `grid3D.dat`, `bfield.dat`,
`input.geo`, and `input.N0G` directly — there is no Python-level mesh conversion.

---

## grid3D.dat format (for reference)

`grid3D.dat` is written by FLARE's `n0_domain` task (structured layout).  Its format,
confirmed against `ext/flare/src/fortran/mmesh/mmesh.f90` and the
`ext/eelab/std_example/geometry/GRID_3D_DATA` reference file:

```
<srf_radi> <srf_polo> <srf_toro>          ← one header line (node counts, not cell counts)
<phi_0>                                   ← toroidal angle of plane 0 [deg]
<R[ip=0..srf_polo-1, ir=0]>  ...          ← srf_polo × srf_radi R values [cm]
<Z[ip=0..srf_polo-1, ir=0]>  ...          ← Z values [cm]
<phi_1>
 ...                                      ← repeated for all srf_toro planes
```

`bfield.dat` (FLARE-native name; symlinked to `BFIELD_STRENGTH` for emc3_eirene) is
a companion file with no header: `srf_toro × srf_polo × srf_radi` |B| values in Tesla.

Node vs cell counts: `input.geo` stores *cell* counts (`zon_radi = srf_radi - 1`, etc.);
the EMC3 library internally adds 1 to get the node counts used in `grid3D.dat`.

**Units**: `mmesh.nc` stores R, Z in metres; `grid3D.dat` expects centimetres.
The conversion multiplies by 100.

---

## input.geo structure

`input.geo` is the EMC3 geometry layout file.  It specifies grid resolution and
surface boundary conditions.  Its format is described in the W7-X example at
`ext/eelab/std_example/geometry/input.geo`.

Key points for a simple single-zone stellarator SOL:

- **`* SYMMETRY <n>`** — negative `n` means stellarator symmetry.  For `nfp=2`
  with stellarator symmetry this is `-2`, meaning the simulation domain covers
  `360 / (2 × 2) = 90°`.
- **Grid resolution line** — the three numbers are the **surface (node) counts**
  `srf_radi srf_polo srf_toro`, not the cell counts.  The EMC3 library internally
  derives cell counts as `zon = srf - 1`.  This was confirmed by file-size analysis
  of `GRID_3D_DATA` vs `BFIELD_STRENGTH` in the W7-X example (2 × srf_toro ×
  srf_polo × srf_radi floats for R+Z ≈ 61 MB; srf_toro × srf_polo × srf_radi
  floats for B ≈ 48 MB).
- **Non-default surfaces** — the first and last poloidal indices are connected
  periodically (type 1); the first and last toroidal planes are the
  stellarator-symmetric half-period ends (types 3 and 2 respectively).
- **Non-transparent surfaces** — the innermost radial surface (ir=0) is the CORE
  BOUNDARY (type +1, outward); the outermost (ir=srf_radi-1) is the VACUUM
  BOUNDARY (type -1, inward).  These must exactly match the surface indices encoded
  in `input.n0g` and `input.eir`.
- **PLATES_MAG** — for a simple stellarator SOL without a physical divertor we write
  an empty placeholder (`0` surfaces).  Without explicit plate definitions, all
  plasma that leaves the vacuum boundary is absorbed there.

---

## input.eir caveats

`input.eir` is the EIRENE neutral-transport configuration file.  It is the most
complex input file and contains **absolute surface index numbers** that depend on the
mesh size (`srf_radi` in particular).

The setup script generates `input.eir` by adapting the W7-X standard example
(`ext/eelab/std_example/N3E13D.5/input.eir`) to the actual mesh.  The principal
adaptations are:

- Surface definitions in §3A reference the CORE (ir=0) and VACUUM (ir=srf_radi-1)
  radial indices.  These are automatically substituted.
- §4 atomic species cards reference the vacuum surface index (`srf_radi-1`) for
  reflection boundary conditions.  All such references are parameterised in the
  script.
- The output section (§11) sets the number of toroidal output planes to `srf_toro`.

**Important:** for a first run of a new design, always inspect `input.eir` manually
and cross-check the surface indices against `input.geo`.  Small errors here cause
EIRENE to abort with cryptic "surface out of range" messages.

---

## How emc3_eirene finds its input files

When `emc3_eirene` starts it reads from the **current working directory** using
fixed filenames and `fort.N` logical unit numbers:

| Fort unit | Filename symlink | Content |
|---|---|---|
| `fort.1` | `input.geo` | Geometry layout |
| `fort.2` | `input.par` | Plasma transport parameters |
| `fort.3` | `input.ctr` | Iteration control (plasma+neutral) |
| `fort.4` | `input.n0g` | Neutral gas zone definitions |
| `fort.50` | `input.eir` | EIRENE configuration |
| — | `GRID_3D_DATA` | 3-D magnetic grid (direct filename) |
| — | `BFIELD_STRENGTH` | Field strength on grid (direct filename) |
| — | `PLATES_MAG` | Plate surfaces in magnetic coordinates |

Output goes into subdirectories `EMC3_OUTPUT/` and `EIRENE_OUTPUT/` which must
exist before the run starts.

When using `eelab run <input.ctr>`, the eelab CLI creates all these symlinks
automatically by reading the `.simulation` and `.geometry` config files.  The
`run_emc3_eirene.sbatch` generated by the setup script replicates this by creating
the symlinks and directories explicitly, so `eelab run` is not required for
submission.

---

## Run directory naming

The run directory is `runs/emc3_eirene/<config>[_<vessel>]`:

- `<config>` = `basename(dirname(JSON_PATH))` — the directory that contains the
  JSON file.  E.g. for `data/orginal_designA_scaled/designA_after_scaled.json`
  this is `orginal_designA_scaled`.
- `<vessel>` = stem of the vessel kisslinger filename with `_vessel` stripped.
  E.g. `extended_vessel.kisslinger` → `extended`.
- If no `--vessel` is given, the JSON-embedded SDF is used and no vessel tag is
  added (just `<config>`).

The directory name is **deterministic** (no timestamp): re-running overwrites the
previous setup in the same directory.  Use `--run-dir` to override if you want to
keep multiple parameterisations.

**SLURM `--json` clash**: The setup script uses `--design-json` (not `--json`)
because SLURM has its own `--json` flag.  Passing `--json path` to `sbatch` causes
SLURM to consume the flag itself and pass only the path as a positional argument to
the script, stripping the filename silently.

---

## Known limitations and what needs expert iteration

### Single-zone simple SOL

The conversion and `input.geo` template assume a single zone with a simple radial
topology: one continuous SOL region from a core boundary to a vacuum boundary, fully
periodic in the poloidal direction.  No X-points, no divertor plates, no separate
inner/outer SOL zones.  For devices with a real divertor (e.g. W7-X island divertor),
the structured FLARE layout with explicit plate definitions is needed.

### SOL boundary placement

`p1` and `p2` (outer/inner SOL seed) are placed at the **outboard midplane** of the
LCFS plus `--sol-outer` / `--sol-inner` offsets.  This works for a bean-shaped cross
section where the outboard midplane is a low-shear region.  For designs where the
LCFS is not bean-shaped at φ=0°, or where the outboard midplane is not representative,
use `--phi-ref` to choose a better starting angle and adjust the offsets.

### Grid resolution parameters

Default values (`--nt 36`, `--np 180`, `--nrad 8`, `--delta-r 0.005`) are a starting
point.  For a first real simulation:

- Increase `--nt` to 72 or 144 to improve resolution in the toroidal direction
  (especially near stellarator-symmetry planes with X-point-like boundaries).
- Increase `--nrad` and decrease `--delta-r` to resolve a thinner SOL.
- Check that `mmesh.nc` was generated without warnings by inspecting the setup log.

### input.eir

The EIRENE configuration in `input.eir` is adapted from the W7-X example and
represents a hydrogen plasma with recycling from the vacuum boundary.  The atomic
physics data (AMJUEL cross-sections) is correct for typical edge temperatures (1–100
eV) but the surface properties (reflection coefficients, secondary emission) are
W7-X defaults.  For quantitative results, review §6 (reflection model) and §7
(recycling source) of `input.eir`.

### Mesh format validation

The `grid3D.dat` written by the conversion is not validated against the EMC3 library
before the run.  If the mesh is degenerate (collapsed cells near the wall, near
φ=0°/φ=90°) EMC3 will either abort in the geometry initialisation step or produce
unphysical results.  Always check the first few lines of `slurm_*.out` for EMC3's
geometry-check output (enabled by `T` at the end of `input.geo`).

---

## Structured mesh as a future improvement

To generate a proper structured EMC3 mesh automatically for a 3-D stellarator:

1. Run `flare equi3d_autoconf` to generate `.equi3d` (magnetic axis data).
2. Run FLARE task 1 (`inner_boundary`) to get Poincaré curves.
3. Generate the base mesh using `flare tasks rzgrid` from the Poincaré curves
   (this avoids the `assert_equi2d` crash in task 2 — but `rzgrid`'s output format
   compatibility with `construct_flux_tubes` needs to be verified).
4. Run FLARE tasks 3–5 (`flux_tubes`, `n0_domain`, `plates`) which write `grid3D.dat`,
   `BFIELD_STRENGTH`, `input.geo`, `input.n0g` directly.

Step 3 is the unverified link in this chain.  The `base_mesh` module (task 2) is the
cleanest but requires a 2-D equilibrium that we do not have.

---

## Reference

| Item | Location |
|---|---|
| Setup script | `workflows/emc3_eirene/setup.py` |
| Shell launcher | `workflows/emc3_eirene/sbatch/emc3_setup.sbatch` |
| W7-X std example | `ext/eelab/std_example/` |
| FLARE generator (layout branch) | `ext/flare/src/fortran/mmesh/generator.f90:975` |
| FLARE mmesh read/write | `ext/flare/src/fortran/mmesh/mmesh.f90:587–660` |
| FLARE base_mesh (structured) | `ext/flare/src/fortran/mmesh/legacy/base_mesh.f90` |
| eelab Geometry class | `envs/emsimflare/lib64/python3.10/site-packages/eelab/geometry.py` |
| eelab unstructured ↔ EMC3 conversion | `eelab/geometry.py: Mmesh.import_emc3` (line ~183) |
| eelab run symlink setup | `eelab/cli/run.py` |
| EMC3 installation | `docs/emc3_installation.md` |
| Firefly vs EMC3 mesh | `docs/firefly_mesh_vs_eirene_mesh.md` |
