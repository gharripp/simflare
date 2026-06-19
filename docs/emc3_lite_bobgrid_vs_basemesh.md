# EMC3-Lite grids: internal basemesh vs. external "bobgrid"

This document explains the difference between the **two ways EMC3-Lite can get its 3-D
field-aligned grid** in this repo:

1. **Internal basemesh** — EMC3-Lite's own `basemesh` + `MESH` steps. This is what we used
   initially (`emc3_lite_designA_test.py`, `emc3_lite.sh`).
2. **External "bobgrid"** — Bob Davies' vessel-filling, multi-zone constructor, ported from
   Georg Harrer (`emc3_lite_bobgrid.py`, `ext/emc3_bobshelp/`).

Both produce a `GRID_3D.txt` that the same EMC3-Lite binary runs DEPO on. The difference is
**how the grid is built and how much of the plasma volume it actually covers** — which
directly controls how many Monte-Carlo particles survive to deposit heat on the targets.

---

## TL;DR

| | Internal basemesh (initial) | External bobgrid (new) |
|---|---|---|
| Grid builder | EMC3-Lite `basemesh` + `MESH` (Fortran) | Bob's `mesh3d_constructor.py` (Python, traces via the bingo f2py interface) |
| Inner boundary | innermost traced flux surface | innermost traced flux surface (probed seed `R0`) |
| Outer boundary | **last flux surface → ×1000 extrapolation to the wall** (`base_mesh.f:189`) | **the vessel wall itself**, scaled out past the PFCs (`wall_linear_scaling`) |
| Radial coverage | a thin flux-surface band + one extrapolated slab | the **whole vessel cross-section** (plasma → wall) |
| Zones | effectively one zone | several **field-aligned zones** (short toroidal traces, low deformation) |
| Toroidal extent | reference mesh planes | half or full field period, **driven by `stellsym`** |
| DEPO mapping loss | **60–99 %** in strongly-shaped configs | **~0.015 %** (designA test: 0.24 % leakage) |
| Pipeline | field → basemesh → MESH → TARG → DEPO | **probe → mesh → run** (no basemesh/MESH) |
| Driver | `emc3_lite_designA_test.py` / `emc3_lite.sh` | `emc3_lite_bobgrid.py` / `sbatch/bobgrid.sh` |

If you only remember one thing: **the internal basemesh meshes a thin shell around the
plasma and fakes the rest with a ×1000 radial jump to the wall; the bobgrid meshes the
entire vessel volume with real field-aligned cells.**

---

## The problem this solves: "mapping loss"

EMC3-Lite's DEPO step launches Monte-Carlo particles in the SOL and follows them along the
field until they hit a target (good) or leave the grid. A particle that exits the meshed
volume — radially past the outer boundary, or across a toroidal boundary the grid doesn't
represent — is counted as a **mapping loss** (`ESCAPE(2)`, `CASE(-2)` in `MONTE_CARLO.f`) or
an **inaccessible-domain** death (`ESCAPE(4)`, `CASE(-4)`). Those particles carry power that
never reaches a target, so the heat-flux result is wrong.

In gently-shaped devices (e.g. W7-X) the internal basemesh is fine. In **strongly-shaped /
compact stellarators** (designA, the 3X-points / star-lite family), the separatrix manifold
lobes swing far from the core flux surfaces. The thin internal mesh band doesn't contain
them, so they are culled and the particles following them die at the grid boundary. Measured
losses were **60–99 %** — the simulation was effectively unusable for heat-flux work.

The bobgrid drops this to a fraction of a percent because the grid actually fills the vessel.

---

## How the internal basemesh works (the initial approach)

Pipeline (`emc3_lite_designA_test.py`, or `emc3_lite.sh`):

```
field (.gou) → basemesh → MESH (3-D) → TARG → DEPO
```

1. **`basemesh`** reads `basemesh_input.ctr` and traces **`NR_RF` flux surfaces** (default 3)
   across the outboard plasma extent at a couple of reference phi planes, writing a 2-D
   `Reference_Mesh`. The radial grid is just those few flux surfaces.
2. The **outermost radial cell is extrapolated to the wall** by a large linear jump — in
   `base_mesh.f:189`:
   ```fortran
   RT(2) = RT(1) + (RF(NR_RF-1) - RT(1)) * 1000
   ```
   i.e. the last real flux surface is pushed ×1000 outward so the final slab "reaches" the
   wall. The whole SOL between the last flux surface and the wall is **one enormous radial
   cell**, not a resolved mesh. (Raising `NR_RF` shortens this jump but never removes it.)
3. **`MESH`** sweeps the reference mesh toroidally to build the 3-D `GRID_3D.txt` (essentially
   one zone), following the field between reference planes.
4. **`TARG` + `DEPO`** discretize the wall and run the Monte-Carlo heat deposition.

**Consequences**
- Radially, only a thin flux band is resolved; everything outside the last flux surface is
  the single extrapolated slab. Manifold lobes living in that region are not represented.
- The grid is tied to closed-ish flux surfaces, so where flux surfaces break up (near
  X-points / islands) the mesh degrades.
- Particles that wander into the unmeshed SOL volume are lost → high mapping loss.

---

## How the external bobgrid works (the new approach)

Pipeline (`emc3_lite_bobgrid.py`), three stages:

```
probe  →  mesh  →  run
```

1. **`probe`** — R-scan field-line traces at `phi=0, Z=0` to pick the **inner-surface seed
   `R0`**: the outermost radius whose field line stays bounded for `--probe-fp` field periods
   (i.e. the outermost good flux surface, just inside the separatrix). Writes
   `probe_seed_scan.png` + `probe_result.json`.
2. **`mesh`** — Bob's `generate_mesh_starlite` builds the grid between two boundaries:
   - **inner** = the traced flux surface from `R0` (a real flux surface, splined to
     `npol` poloidal points);
   - **outer** = the **vessel wall** (`vessel.kisslinger`) scaled outward by
     `--wall-scale` so it sits just past the PFCs.
   The volume between them is filled with **`nrad` radial × `npol` poloidal** cells, in
   several **field-aligned zones**. Each zone is seeded at a phi plane and its cells are
   built by tracing field lines ±`trace-deg` forward/backward, so the flux tubes stay
   field-aligned and only mildly deformed (short traces ⇒ low deformation ⇒ low numerical
   loss). Writes a **multi-zone** `GRID_3D.txt` + `Existing_Flux_tubes.txt`.
3. **`run`** — writes the EMC3-Lite input (`input.nml`, `field.list`, `TARGETS.kisslinger`)
   and runs **TARG + DEPO directly on the external grid** — no `basemesh`/`MESH` step. The
   binary is the symfix-patched `ext/emc3_lite/JOB/emc3_lite`.

**Consequences**
- The grid spans the **entire vessel cross-section** (plasma core out to the wall), so SOL /
  manifold structure is inside the mesh and particles deposit instead of escaping.
- No ×1000 extrapolation slab; the outer boundary is the real wall.
- Field-aligned multi-zone construction keeps cells well-shaped even in strongly-shaped
  fields where flux surfaces are not simple.

---

## Concrete differences

### 1. Radial coverage
- **Basemesh:** `NR_RF` flux surfaces + 1 extrapolated wall slab. Thin, with a giant cell in
  the SOL.
- **Bobgrid:** `nrad` (default 61) resolved cells from the inner flux surface to the scaled
  wall. The SOL is meshed.

### 2. Outer boundary
- **Basemesh:** synthetic — last flux surface × 1000 (`base_mesh.f:189`).
- **Bobgrid:** physical — the vessel `kisslinger` wall, scaled by `wall_linear_scaling`.

### 3. Zones
- **Basemesh:** one zone swept from the reference mesh.
- **Bobgrid:** multiple field-aligned zones (nfp=2 stellsym → 4 zones; non-stellsym → 7),
  each a short toroidal trace. The `GRID_3D.txt` header lists all zones up front, each with
  two toroidal boundary-condition ints.

### 4. Toroidal extent & stellarator symmetry
- **Basemesh:** governed by the reference-mesh phi planes.
- **Bobgrid:** derived from the design's `nfp`/`stellsym` (read from the config JSON):
  - `stellsym=True`  → mesh the **half** field period `[0, 180/nfp]`, end planes are
    **reflecting** (BC `-3`); EMC3 mirrors + repeats.
  - `stellsym=False` → mesh the **full** field period `[0, 360/nfp]`, end planes are a
    **periodic seam** (BC `3`); EMC3 just repeats.
  See `docs/emc3_lite_patches.md` for the implementation (the BC stamping and the
  periodic-seam contour fix).

### 5. `GRID_3D.txt` format
- **Basemesh:** typically one zone (still the 5-int header `NRAD NPOL NTOR BClo BChi`).
- **Bobgrid:** 1..N zones, all headers up front, then plane data zone-by-zone. The plot
  reader `emc3_lite_mesh_3x3.py::read_grid_3d` handles **both** layouts (auto-detects
  interleaved single-zone vs. blocked multi-zone) and is backward compatible.

### 6. Workflow & commands
- **Basemesh:**
  ```bash
  JSON=/data/.../designA_after_scaled.json bash workflows/emc3_lite/emc3_lite.sh
  ```
- **Bobgrid:** same JSON-driven interface (the launcher generates the `.gou` + vessel
  from the JSON, then runs the bobgrid stages):
  ```bash
  JSON=/data/.../designA_after_scaled.json bash workflows/emc3_lite/sbatch/bobgrid.sh
  # optional: VESSEL=json|<stem>|<path>  STAGE=probe|mesh|run|all  NR=128 NZ=128 NF=64
  ```

### 7. Plotting & outputs
The **bobgrid auto-produces the full set** at the end of the `run`/`all` stages (matching the
normal EMC3-Lite run), all into `OUTPUT/`:
- `lc_3x3.pdf` — **connection length** 3×3, via a CONNECTION pass at `--n-phi` angles on the
  external grid (`emc3_lite_lc_3x3.py`); disable with `--no-lc`.
- `heatflux_2d_*.pdf` + `heatflux_profiles_*.pdf` — **power deposition** map + profiles from
  the DEPO `TARGET_PROFILES` (`emc3_lite_plot_heatflux.py`).
- `mesh_3x3.pdf` — flux-tube mesh 3×3 (`emc3_lite_mesh_3x3.py`).
- (`probe_seed_scan.png` is written by the probe stage.)

Disable plotting with `--no-plot`. The mesh/Lc phi slices come from the grid's own toroidal
span, so half-period (stellsym) and full-period (non-stellsym) grids render automatically.
So a bobgrid run now computes **both** connection length (CONNECTION) and deposition (DEPO),
just like the internal pipeline — the difference is only the grid they run on.

---

## Results

On designA (reduced-resolution verification run):

```
Total power into SOL :  1.0000E+06 W
Power depo on targets:  9.9761E+05 W      (99.76 %)
Leakage para. transp.:  2.3905E+03 W      ( 0.24 %)
```

versus the internal basemesh's 60–99 % mapping loss on the same class of field. The
`fort.97`/`fort.98` diagnostics (added in the symfix) list any cells that still leak — on a
healthy bobgrid run they are essentially empty.

---

## Trade-offs / when to use which

**Use the bobgrid** for heat-flux / DEPO on strongly-shaped or compact configs (designA,
3X-points, star-lite family) — anywhere the internal basemesh shows high mapping loss. It is
the right default for production heat-deposition.

**The internal basemesh is still fine** for gently-shaped fields, for quick connection-length
work, and as the lighter-weight path. It needs no probe/seed tuning.

**Costs of the bobgrid**
- The **mesh** stage traces many field lines and is the expensive step (submit via
  `sbatch/bobgrid.sh`, not the login node).
- It needs a **probed seed `R0`** that lands just inside the separatrix; the per-config
  `probe_rmin/rmax` windows are best-guesses you may need to tune (the probe picks the
  outermost bounded line in the window).
- **Non-stellsym** designs mesh twice the toroidal span (full vs. half period), so ~2× the
  cells/runtime, and may want more zones / finer `--trace-deg` if flux tubes deform.
- It depends on the vendored `ext/emc3_bobshelp` bingo f2py tracer
  (`bash ext/emc3_bobshelp/build.sh`, needs `meson`+`ninja` in `emsimflare`) and the
  symfix-patched binary (`bash ext/emc3_lite/build.sh`).

---

## File map

| What | Path |
|---|---|
| Bobgrid driver (probe/mesh/run, per-design CONFIGS) | `workflows/emc3_lite/emc3_lite_bobgrid.py` |
| SLURM launcher + job | `workflows/emc3_lite/sbatch/bobgrid.sh`, `bobgrid_compute.sbatch` |
| Vendored Bob grid library (constructor + f2py tracer) | `ext/emc3_bobshelp/` (`build.sh`) |
| Symfix-patched EMC3-Lite binary | `ext/emc3_lite/JOB/emc3_lite` (`ext/emc3_lite/build.sh`) |
| Multi-zone-aware mesh plot | `workflows/emc3_lite/emc3_lite_mesh_3x3.py` |
| Internal basemesh driver (initial approach) | `workflows/emc3_lite/emc3_lite_designA_test.py`, `emc3_lite.sh` |
| Internal radial wall extrapolation | `ext/emc3_lite/Source/base_mesh.f:189` |
| Symfix + bobgrid patch notes | `docs/emc3_lite_patches.md` |

---

## Related docs
- [`docs/emc3_lite_patches.md`](emc3_lite_patches.md) — the Fortran symfix, the BC/symmetry
  handling, and the bobgrid pipeline components.
- [`docs/emc3_installation.md`](emc3_installation.md) — building EMC3-Lite and the toolkit.
