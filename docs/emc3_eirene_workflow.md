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
| Mesh generator | FLARE unstructured layout (same as Firefly) — see [Why not the structured layout?](#why-not-the-structured-layout) |
| Grid format | mmesh.nc → converted to ASCII `grid3D.dat` + `BFIELD_STRENGTH` in Python |
| What's automated | mgrid, mmesh, grid conversion, all input files, sbatch script |
| What needs expert iteration | SOL boundary placement, grid resolution for a new design |
| Known caveats | `input.eir` surface indices are mesh-size dependent; single-zone SOL only; X-point unsupported |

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

## Why not the structured FLARE layout?

The natural approach for EMC3 would be to use FLARE's structured mesh generator
(`flare mgen`, default layout), which directly writes `grid3D.dat`, `BFIELD_STRENGTH`,
`input.geo`, and `input.n0g`.  This works well for 2-D (axisymmetric) equilibria and
for 3-D devices where a 2-D base mesh can be provided.

**The problem:** task 2 of the structured generator (`base_mesh`) calls
`assert_equi2d`, which **crashes for 3-D equilibria**.  For our simsopt-based
stellarators there is no 2-D equilibrium — only a 3-D mgrid field.  The base mesh
has to be provided manually (typically from a Poincaré-map visualisation and expert
choice of the SOL radial/poloidal extent).  This makes the structured path
non-automatable without additional tooling.

The **unstructured layout** (same one used by the Firefly heat-flux pipeline) works
for 3-D equilibria without a base mesh: task 1 traces Poincaré maps from the
user-supplied inner-boundary seed points, and task 3 auto-grows the SOL outward in
`delta_r` steps. The output is `mmesh.nc`, not `grid3D.dat`.

---

## The mmesh.nc → grid3D.dat conversion

`grid3D.dat` is the ASCII structured grid format read by the EMC3 Fortran library
(`libEMC3.so` via eelab's f2py interface).  Its format — found by reading
`ext/flare/src/fortran/mmesh/mmesh.f90` and cross-checking against the
`ext/eelab/std_example/geometry/GRID_3D_DATA` file — is:

```
<srf_radi> <srf_polo> <srf_toro>          ← one header line (node counts, not cell counts)
<phi_0>                                   ← toroidal angle of plane 0 [deg]
<R[ip=0..srf_polo-1, ir=0]>  ...          ← srf_polo × srf_radi R values [cm]
   ...                                    ← (wrapped however; read with list-directed I/O)
<Z[ip=0..srf_polo-1, ir=0]>  ...          ← Z values [cm]
<phi_1>
 ...                                      ← repeated for all srf_toro planes
```

`BFIELD_STRENGTH` is a companion file with no header: `srf_toro × srf_polo × srf_radi`
|B| values in Tesla, same (toroidal, poloidal, radial) order.

The **key insight** that makes the conversion possible: in the unstructured
`mmesh.nc` the field lines are indexed exactly as `iline = ir × srf_polo + ip` (see
`eelab/geometry.py`, `Mmesh.import_emc3` at line 230-238).  So for each (ir, ip) the
R-Z nodes at all toroidal planes sit at contiguous positions in `x[inode_offset[iline]:
inode_offset[iline]+srf_toro, :]`.  The conversion is therefore a straightforward
reshape, not a re-interpolation.

**Determining srf_polo**: `srf_polo = nt + 1` where `nt` is the `--nt` mmesh
parameter (poloidal points on the inner boundary).  `srf_radi = nlines // srf_polo`
where `nlines` is read from the NetCDF dimension.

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
