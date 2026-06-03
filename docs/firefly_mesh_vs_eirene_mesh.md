# Firefly mesh vs. EMC3-EIRENE mesh

How FLARE's two magnetic-mesh layouts differ, which one the Firefly heat-flux pipeline
uses, where its parameters are set, and why the "guiding contours / intermediate flux
surfaces" workflow from the FLARE EMC3 tutorial **does not apply** to Firefly.

For operational bugs/fixes of the heat-flux pipeline see
[heat_flux_pipeline.md](heat_flux_pipeline.md); for the FLARE source patches see
[flare_mmesh_patches.md](flare_mmesh_patches.md).

---

## TL;DR

| | **Firefly heat flux** | **EMC3-EIRENE** |
|---|---|---|
| FLARE mesh layout | `unstructured` | structured (`lsn`/`ddn`/`cdn`/`generic`) |
| Radial structure | **single inner boundary**, auto-grown outward | **fixed `nr()` layers** between contours |
| Guiding contours / intermediate flux surfaces | **not supported** | **yes** (`guiding_contour`, `nr(0..N)`) |
| Built by | `flare_mmesh.generator(...)` (unstructured path) | `flare mgen -t base_mesh` / `construct_flux_tubes` |
| Consumes the mesh | `firefly.tasks.heat_load_proxy` | EMC3-Lite / EMC3-EIRENE |

**Consequence:** the nested-flux-surface guiding-contour approach in the FLARE tutorial
PDF (slide 34, "Step 2: 2D base mesh (stellarators)") belongs to the **structured /
EMC3-EIRENE** mesh. Firefly **requires** the unstructured flux-tube mesh and cannot read
a structured one, so guiding contours are not a lever available to the Firefly pipeline.

---

## Where are the mesh parameters set? (there is no `mmesh.ctr`)

The FLARE tutorial configures the generator from an `mmesh.ctr` file with an
`[mmesh_parameters]` block. **This pipeline has no `mmesh.ctr` file.** Instead:

1. The equivalent `&MmeshParameters` Fortran namelist is built **inline as a Python
   string** in [`workflows/heat_flux/firefly_heat_flux.py`](../workflows/heat_flux/firefly_heat_flux.py)
   at **lines 389-404**.
2. It is written to **`runs/heat_flux/<config_tag>/mmesh_params.namelist`** (lines 410-412)
   so the MPI generator (`workflows/heat_flux/mmesh_generate_mpi.py`) can read it on all
   ranks, then passed to `flare_mmesh.generator(...)` (serial) or via the namelist file
   (MPI).
3. The actual values come from **CLI flags** in
   [`workflows/various/sbatch/heat_flux.sbatch`](../workflows/various/sbatch/heat_flux.sbatch)
   (lines 36-54).

### Parameter reference (current jellyfish / `singular` values)

| Namelist key | CLI flag | jellyfish value | Meaning |
|---|---|---|---|
| `layout` | — (fixed) | `"unstructured"` | Selects the unstructured flux-tube generator (required by Firefly) |
| `symmetry` | from `surf.nfp` | `2` | Toroidal field periods |
| `stellarator_symmetry` | from `surf.stellsym` | `.true.` | ⇒ simulation domain is the **half period `[0°, 90°]`** |
| `pcoordinates` | — (fixed) | `"cylindrical"` | `p1`/`p2` given as `(R, Z, φ)` |
| `p1`, `p2` | `--sol-outer`, `--sol-inner`, `--phi-ref` | `R_out+0.003 / +0.001`, `Z_out`, `0.0°` | Two reference points → inner boundary seed (outboard midplane of LCFS) |
| `nt` | `--nt` | `36` | Toroidal resolution & **bisection depth**: domain `[0,90°]` in `nt` steps; min interval = `180/nt` = **5°** |
| `np` | `--np-mesh` | `60` | Poloidal field-line density (flux tubes around the inner boundary) |
| `delta_r` | `--delta-r` | `0.005` | Radial thickness of each SOL layer [m] |
| `rinc` | `--rinc` | `0.0` | Radial growth rate per layer (0 = constant width) |
| `divmax`, `divavg` | **hardcoded** | `0.9`, `0.9` | Max allowed flux-conservation error (single tube / layer avg) |
| `it_base` | **not exposed** | default `nt/2` ⇒ `45°` | Toroidal plane the base mesh starts from (`parameters.f90:337-339`) |

---

## The two FLARE mesh layouts

The layout branch is in [`ext/flare/src/fortran/mmesh/generator.f90`](../ext/flare/src/fortran/mmesh/generator.f90)
**lines 975-989**: `if (layout == LAYOUT_UNSTRUCTURED)` → `generate_unstructured_mmesh(...)`,
`else` → structured `construct_flux_tubes(...)`. Accepted layouts are declared in
`parameters.f90:6-11` (`generic`, `lsn`, `ddn`, `cdn`, `unstructured`).

**Unstructured** ([`unstructured/generator.f90:1378-1441`](../ext/flare/src/fortran/mmesh/unstructured/generator.f90#L1378-L1441)):
takes **only two contour files** (`C1`, `C2` = the inner boundary), builds the first layer
with `uqwork_layer(C1, C2, ...)`, then **auto-grows** radial layers (`add_snlayer` +
`delta_r` + `rinc`) with a quality gate (`any_bad_fluxtube` ~802-918) and **recursive
toroidal bisection** (`generate_zone` ~1131-1215) down to a floor of 2 intervals
(`it2-it1<=2`) ⇒ minimum `180/nt` deg. It never reads guiding/intermediate surfaces.

**Structured** (`legacy/base_mesh.f90`): tiles the whole region from inner boundary to
outer boundary in fixed `nr()` layers, using `guiding_contour` / `guiding_contour_L/R` and
`qmesh_generator`. Those keys are declared at `parameters.f90:138-141` and consumed only
here (`base_mesh.f90:955-1007`). No auto-grow, no bisection.

---

## Why Firefly requires the unstructured mesh

`firefly_geometry.init_workspace('mmesh.nc')` calls FLARE's `loadnc_mmesh`
([`firefly .../geometry.f90:96`](../ext/firefly/src/fortran/geometry.f90#L96)), which reads
the unstructured-only fields `corner`, `next_tube`, `rparam_tmap`, `iparam_tmap`
([`unstructured/mmesh.f90:207-222`](../ext/flare/src/fortran/mmesh/unstructured/mmesh.f90#L207-L222)).
`heat_load_proxy` then reconstructs field lines with `torosf_map`
([`firefly .../tasks.f90:154`](../ext/firefly/src/fortran/tasks.f90#L154)), which uses
those flux-tube coefficients. A structured EMC3-EIRENE mesh has none of these fields, so
it cannot be fed to the heat-load proxy.

---

## How the unstructured mesh is built (the "singular flux surface")

`singular.json` contains **one** `BoozerSurface` — the LCFS. That is the "singular flux
surface": the pipeline uses it to (a) build a magnetic-axis proxy, and (b) seed the inner
boundary. `p1`/`p2` are placed at the LCFS **outboard midplane** plus `sol_outer`/`sol_inner`
([firefly_heat_flux.py:343-365](../workflows/heat_flux/firefly_heat_flux.py#L343-L365)).
FLARE's `inner_boundary` subtask traces those two points and B-spline-fits them into the
closed contours `1st_inner_boundary0.dat` / `2nd_inner_boundary0.dat` (in the run dir),
which become `C1`/`C2`. The SOL mesh then grows radially outward from there to the wall.
The field used for tracing is the coils' mgrid, not the surface.

---

## Correctness check — jellyfish / `singular`

The namelist is **internally consistent and appropriate** for this config:
`symmetry=2` matches `surf.nfp`; `stellarator_symmetry=.true.` matches `surf.stellsym`
⇒ domain `[0°,90°]`; `delta_r=5 mm` over a ~0.1-0.3 m SOL ⇒ ~20-60 layers; `rinc=0` is
fine. **The problem is not correctness — it is resolution/algorithmic limits near the
X-point** (next section). Two caveats worth noting:

- The inner boundary sits only **1-3 mm** outside the LCFS (essentially on the
  separatrix); near φ≈90° the seed-point trace may not form a clean closed surface.
- `divmax`/`divavg` are hardcoded (0.9) and `it_base` is not exposed; tuning them today
  requires editing `firefly_heat_flux.py`.

---

## The φ≈90° SOL collapse (X-point plane)

For this config the mesh is healthy from 0° to ~82.5° (~6,500-11,000 valid tubes per
toroidal interval) but **collapses to ~1,583 tubes in `[85°,90°]`**, leaving a gap
between the LCFS and the wall (visible as the near-empty bottom-right panel in
`runs/heat_flux/jellyfish/mmesh_3x3_*.png`; `ERROR_XSECT` shows a degenerate tube at
Z≈0.48 m while the wall only reaches ≈0.26 m).

**Root cause:** φ=0° and φ=90° are both stellarator-symmetry planes but have different
shapes — φ=0° is a smooth bean, φ≈90° develops an **X-point-like** boundary. Near that
X-point the SOL field lines are long/sheared, auto-grown tubes fail the `any_bad_fluxtube`
quality gate, and the recursive bisection hits its **5° floor** (`nt=36`) before it can
refine enough — so radial growth halts. The `mmesh.f90` patch marks the failing tubes
`UNDEFINED_TMAP` so the run finishes with a sparse mesh there (see
[flare_mmesh_patches.md](flare_mmesh_patches.md) and the sentinel-tube section of
[heat_flux_pipeline.md](heat_flux_pipeline.md)).

---

## If you want guiding contours: the EMC3-EIRENE route

Nested intermediate flux surfaces as `guiding_contour` (PDF slide 34) are the way to
build a **structured** mesh with controlled radial layers — but that mesh feeds
**EMC3-Lite / EMC3-EIRENE** (see [emc3_installation.md](emc3_installation.md) and the
`workflows/emc3_lite/` drivers), **not** Firefly. Pursuing guiding contours therefore
means building a structured EMC3 mesh as a separate track, not changing the Firefly mesh.

---

## Real levers for the Firefly (unstructured) mesh — future experiment

To improve the φ≈90° region **within the unstructured/Firefly path** (no guiding
contours), the available knobs are:

- **`--nt` ↑** (72 ⇒ 2.5° floor, 144 ⇒ 1.25°) — lets the bisection refine the X-point
  region instead of stopping at 5°. The single most direct lever.
- **`--delta-r` ↓** (e.g. 0.0025) — smaller, less-distorted layers grow further before
  failing the quality gate.
- **`--np-mesh` ↑** (90-120) — finer poloidal tubes stay convex better near the sharp
  boundary.
- **`divmax`/`divavg`** — currently hardcoded 0.9; would need exposing to tune.
- **Inner-boundary placement** (`--sol-inner`/`--sol-outer`/`--phi-ref`).

These are a future parameter-scan experiment; no code has been changed as part of this
write-up.

---

## Reference (file:line)

- Namelist built inline (no `mmesh.ctr`): `workflows/heat_flux/firefly_heat_flux.py:389-404`, written `:410-412`
- CLI values: `workflows/various/sbatch/heat_flux.sbatch:36-54`
- `it_base` default `nt/2`: `ext/flare/src/fortran/mmesh/parameters.f90:337-339`
- Layout branch: `ext/flare/src/fortran/mmesh/generator.f90:975-989`; layouts declared `parameters.f90:6-11`
- Guiding-contour keys (structured only): `parameters.f90:138-141`, consumed `legacy/base_mesh.f90:955-1007`
- Unstructured generator: `ext/flare/src/fortran/mmesh/unstructured/generator.f90:1378-1441` (`generate_zone` ~1131-1215, `any_bad_fluxtube` ~802-918)
- Firefly requires unstructured: `ext/firefly/src/fortran/geometry.f90:96`, `tasks.f90:154`; fields `ext/flare/src/fortran/mmesh/unstructured/mmesh.f90:207-222`
