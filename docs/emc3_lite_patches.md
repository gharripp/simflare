# EMC3-Lite patches — makefile build mode and .gou format bugs

This document records the patches made directly to `ext/emc3_lite/` and the field
format bugs discovered while building the first working designA test case.

**Related script**: `scripts/emc3_lite_designA_test.py`
**Date discovered/patched**: 2026-05-28

---

## Patch 1 — `JOB/makefile`: switch to fast build mode (remove FPE traps)

**File patched**: `ext/emc3_lite/JOB/makefile`

### Problem

The makefile shipped with two build modes:

```makefile
OPT = -g -W -Wall -fcheck=all,no-array-temps -fbacktrace -finit-real=snan \
      -ffpe-trap=invalid,zero,overflow,underflow -Wcharacter-truncation \
      -Wsurprising -Wextra -fallow-invalid-boz
OP  = -O2 -fallow-invalid-boz

## Toggle between debug mode (OPT) and fast mode (OP)
CP0    = $(FC) $(OPT)    # DEBUG  ← default
# CP0    = $(FC) $(OP)   # FAST
```

The default debug mode includes two flags that make the binary unusable for
compact-stellarator (designA-type) fields:

| Flag | Effect |
|------|--------|
| `-finit-real=snan` | Initialises every unset Fortran `REAL` to signalling NaN at program start. Any uninitialised variable immediately raises `SIGFPE`. |
| `-ffpe-trap=underflow` | Traps floating-point **underflow** (a denormal result), not just overflow or divide-by-zero. |

The field grid for designA inevitably contains cells adjacent to coil wires where the
magnetic field is very large and where, after inpainting and clamping, the toroidal
field component **Bphi passes through near-zero values** during cubic Hermite
interpolation in `INTPOL_VACUUM`. With `-ffpe-trap=underflow`, any computation that
produces a denormal (e.g. a very small step size `FA = R·H/Bphi`) terminates the
program with `SIGFPE` before any OUTSIDE check can cleanly exit the tracer.

Separately, `-finit-real=snan` caused the module-level `REAL` variables `RBOX`,
`ZBOX`, `FIPER` etc. to start as signalling NaN; the very first arithmetic on them
triggered `SIGFPE` before any field was loaded.

### Symptom

Every run ended with:
```
Program received signal SIGFPE: Floating-point exception - erroneous arithmetic operation.
```
immediately after the field metadata was printed ("Rmin,Rmax: …").

### Fix

In `ext/emc3_lite/JOB/makefile`, swap the commented/active lines:

```makefile
## Toggle between debug mode (OPT) and fast mode (OP)
# CP0    = $(FC) $(OPT)    # DEBUG
CP0    = $(FC) $(OP)   # FAST
```

Also update the link rule (which hard-coded `$(OPT)`) to use `$(OP)`:

```makefile
emc3_light: $(MD) $(OJ)
    $(FC) $(OP) -oemc3_lite $(MD) $(OJ) -L$(XDR) -lfxdr -ltirpc $(TIRPC_LDFLAGS) $(SHLIB_UNDEF)
```

After the change, rebuild with:
```bash
bash ext/emc3_lite/build.sh
```

### Trade-off

Fast mode removes array-bounds checking (`-fcheck=all`) and sNaN initialisation.
Real bugs (uninitialised variables, out-of-bounds accesses) will no longer crash
immediately — they will instead silently corrupt results. The debug mode remains
the right choice for developing new features in the Fortran source; fast mode is
correct for production field-line tracing where the field data near coil wires
produces legitimate near-zero Bphi values.

---

## Bug 2 — `.gou` field data written in wrong byte order

**File affected**: `scripts/emc3_lite_designA_test.py`  
*(This is a Python script bug, not a change to `ext/`, but recorded here because it
manifested as silent incorrect results from the Fortran binary.)*

### Problem

Fortran opens `.gou` files with:
```fortran
OPEN(10, file=BFN, form='unformatted', convert='BIG_ENDIAN')
```

The Python script wrote the header correctly (using `struct.pack('>...')` for big-endian
doubles and integers), but wrote the `ba` field array as native (little-endian) bytes:

```python
# BUG — numpy default on x86 is little-endian:
fout.write(_frec(ba.flatten(order='F').astype(np.float32).tobytes()))
```

Fortran read these little-endian bytes as big-endian, interpreting every 4-byte float
as a byte-reversed number. A plasma Bphi of ~875 G (IEEE bits `0x44590000`) became
`0x00005944 ≈ 2 × 10⁻⁴¹ G` — a denormal, which simultaneously triggered
`-ffpe-trap=underflow` AND gave wrong field values.

This bug was invisible because the header fields (Rmin, Rmax, NR, NZ, …) were read
correctly, so the log appeared normal:
```
New FIELD identified:  1
Rmin,Rmax:     20.0000     85.0000
NR,NZ,NT,_PER:   64   64   32    2
```

Only when reading back the field data from Python (using `dtype='>f4'`) did the
garbage values become apparent.

### Fix

Use an explicit big-endian dtype for the field array:

```python
# CORRECT — explicit big-endian float32:
fout.write(_frec(ba.flatten(order='F').astype('>f4').tobytes()))
```

### Impact of this bug

All earlier runs (before the fix) had completely garbage field values. The SIGSEGV
crashes seen in those runs were a consequence of the wrong-endian field data
(specifically the near-zero or NaN Bphi values it produced), not of any logic error
in the Fortran code or the field conditioning pipeline.

---

## Bug 3 — cubic Hermite interpolation undershoots below Bphi = 0

**File affected**: `scripts/emc3_lite_designA_test.py`  
*(Python-side field generation; consequence for Fortran is SIGSEGV.)*

### Problem

The Gourdon format stores 8 field components per grid cell:
`[BF, BR, BZ, DBFR, DBFZ, DBRR, DBRZ, DBZZ]`.

`INTPOL_VACUUM` uses these stored derivatives together with the 8 neighbouring grid
values in a tricubic Hermite interpolation. Near cells where Bphi (BF) was clamped to
a minimum (to prevent the Runge–Kutta tracer from dividing by zero), the finite-
difference derivatives at the clamp boundary are large and of mixed sign. The cubic
Hermite polynomial between a clamped cell (BF = 200 G) and an adjacent plasma cell
(BF = 840 G) can overshoot **below zero** at the midpoint, giving an interpolated
BF ≈ −100 G.

In the Runge–Kutta tracer:
```fortran
FA(J) = R * H * A(J) / BF
```
BF = 0 → FA = ±∞. Near the equatorial plane (Z = 0), stellarator symmetry gives
BR ≈ 0, so:
```
QR = BR * FA ≈ 0 × ∞ = NaN
```
NaN propagates into the field-line coordinates. The OUTSIDE check
```fortran
OUTSIDE = NaN < RBOX(1) .OR. NaN > RBOX(3) ...
```
evaluates to `.FALSE.` (IEEE: all comparisons with NaN return false), so the tracer
continues. On the next `INTPOL_VACUUM` call, `INT(NaN)` produces an extreme integer
index → out-of-bounds `BFIELD` access → `SIGSEGV`.

### Fix

Store all derivative components as zero:

```python
zeros = np.zeros((NF, NR, NZ), dtype=np.float32)
ba = np.stack([BF, BR, BZ, zeros, zeros, zeros, zeros, zeros], axis=0)
```

With zero stored derivatives `INTPOL_VACUUM` degenerates to linear interpolation
of the node values. Linear interpolation is a convex combination of the eight
corner BF values; if all corners have BF ≥ BF_MIN > 0, the interpolated BF is also
positive. The Hermite overshoot is entirely eliminated.

**Accuracy note**: the tricubic correction terms (`BO(9:20, …)`) still use
phi-direction differences of BR, which are non-zero even with zero stored derivatives.
Their contribution to the BF interpolation is O(ΔBΦΔR/2) ≈ O(4 G) — negligible
compared to the 200 G floor.

---

## Patch 4 — `connection.f`: CONNECTION clobbers the requested plot phi

**File patched**: `ext/emc3_lite/Source/connection.f`

### Problem

The CONNECTION step (`connect_length`) reads the plot angle from the ctr file and
converts it to radians:

```fortran
READ(READFI,*)PHI,FL_MAX,LC_MAX   ! PHI in degrees
PHI = PHI*PI/1.8D2                ! → radians
```

`PHI` is later used (line ~144) to select which toroidal cross-section of the 3D
grid is written to `LC.txt`, and is echoed into the header as `PHI/PI*180`.

In between, a toroidal-B-direction diagnostic block (the Hampton incident-angle
addition) **reuses the same variable** `phi`:

```fortran
phi =  GEO_LIM(9,1)*(1.-b)/2. +GEO_LIM(10,1)*(1.+b)/2.   ! first target element mid-phi
call INTPOL(R,Z,PHI,BF,BR,BZ,JA)
```

This overwrites the user's `Phi_plot` with a constant (the first PFC element's
mid-phi, ≈ 0.25° for the standard vessel target). Every CONNECTION call therefore
writes the **same** cross-section regardless of the requested angle.

### Symptom

`workflows/emc3_lite/emc3_lite_lc_3x3.py` runs CONNECTION at 9 angles (0–80°) but
all 9 `lc_*.txt` files come out byte-identical with header phi = `0.250` → every
panel of `lc_3x3.pdf` shows the same toroidal position.

### Fix

Give the diagnostic its own variable so `PHI` (the plot angle) survives to the
cross-section selection:

```fortran
real*8 :: A,B,R,Z,PHI,BF,BR,BZ,phi_ele        ! + phi_ele
...
phi_ele =  GEO_LIM(9,1)*(1.-b)/2. +GEO_LIM(10,1)*(1.+b)/2.
call INTPOL(R,Z,phi_ele,BF,BR,BZ,JA)
```

Rebuild with `bash ext/emc3_lite/build.sh`, then re-run the Lc 3×3 step.

---

## Patch 5 — `REFERENCE.f`: up/down (stellarator) symmetry detection

**File patched**: `ext/emc3_lite/Source/REFERENCE.f`

Ported from Georg Harrer's `emc3_lite_symfix`. The `OPEN_REFERENCE` block that flags
up/down-symmetric toroidal reference slices (`SYM_RF(K)=2`) was commented out in our
tree; it is now active:

```fortran
      IF( UP_DOWN/=2) THEN
        DO K=1,NT_RF
        do J=0,(NP_RF-1)/2
        if( ZF(1,J,K)/=-ZF(1,NP_RF-1-J,K) ) EXIT
        enddo
        iF( J>(NP_RF-1)/2 ) SYM_RF(K)=2 ! up/down symmetric
        ENDDO
      ENDIF
```

`SYM_RF` drives **mesh generation**: `mesh_2d.f` uses it for the poloidal `MIRROR`
flag (`MIRROR = NPOLO+1==2*NP_RF .or. (NPOLO==NP_RF .and. SYM_RF(KREF)==2)`), and
`mesh_3d.f` uses `SYM_RF(J)==2` to apply the symmetric-boundary node treatment at the
first/last toroidal plane. Without this detection, stellarator-symmetric reference
slices are not recognised and the half-period mesh is built incorrectly.

## Patch 6 — `MONTE_CARLO.f`: mapping-loss / inaccessible-domain diagnostics

**File patched**: `ext/emc3_lite/Source/MONTE_CARLO.f`

Ported from `emc3_lite_symfix`. Two `write` statements log every particle that dies as
a mapping loss (`CASE(-2)`) or in an inaccessible domain (`CASE(-4)`):

```fortran
      CASE(-2) ! MAPPING LOSS
        ESCAPE(2) = ESCAPE(2) + WEIGHT
        write(97,'(I3,3I6,1pE12.4)') NZ0,JR0,JP0,JT0,WEIGHT
        EXIT MONTE_CARLO
      CASE(-4) ! inaccessible domain
        ESCAPE(4) = ESCAPE(4) + WEIGHT
        write(98,'(I3,3I6,1pE12.4)') NZ0,JR0,JP0,JT0,WEIGHT
        EXIT MONTE_CARLO
```

Units 97/98 are not `OPEN`ed, so gfortran auto-creates `fort.97` / `fort.98` in the
run CWD listing the `(zone, JR, JP, JT, weight)` of each lost cell. This instruments
exactly the 60–99 % mapping loss that the external-grid pipeline (below) fixes.

---

## External ("Bob") field-aligned grid pipeline

The above symfix binary is also the tracer for a new **mesh-generation path** that
replaces EMC3-Lite's internal basemesh (thin flux band + ×1000 wall extrapolation) with
a **vessel-filling, multi-zone, field-aligned grid** (Bob Davies' constructor). In
strongly-shaped configs the internal mesh culls manifold lobes and DEPO particles die at
every toroidal BC crossing (60–99 % mapping loss); the external grid drops this to
~0.015 %.

| Component | Location |
|-----------|----------|
| Vendored Bob grid library (f2py `bingo` tracer + `py_codes_shared` + `starlite_for_georg/mesh3d_constructor.py`) | `ext/emc3_bobshelp/` — build the tracer with `bash ext/emc3_bobshelp/build.sh` (needs `meson`+`ninja` in `emsimflare`) |
| Pipeline driver (probe → mesh → run), per-design `CONFIGS` table | `workflows/emc3_lite/emc3_lite_bobgrid.py` |
| SLURM launcher + job | `workflows/emc3_lite/sbatch/bobgrid.sh`, `bobgrid_compute.sbatch` |
| Multi-zone `GRID_3D.txt` reader (`read_grid_3d`) | `workflows/emc3_lite/emc3_lite_mesh_3x3.py` (backward compatible with the single-zone internal writer) |

Adapted from Georg's `threex_bobgrid.py`: paths repointed to the vendored tree and my
symfix binary; the hardwired 3X-points config replaced by a per-design table; `nfp`,
field period and zone geometry derived from the config.

### Stellarator symmetry (`nfp` / `stellsym`)

Each config carries a `json` path; `nfp` and `stellsym` are read from the design JSON
(`read_nfp_stellsym`, precedence CLI `--nfp`/`--stellsym`/`--no-stellsym` > JSON > config).
The **toroidal mesh span and the toroidal end-boundary-conditions both follow `stellsym`**:

| `stellsym` | mesh span | end-zone BC | EMC3 fills the period by |
|---|---|---|---|
| `True`  | half field period `[0, 180/nfp]` | `-3` (reflecting symmetry plane) | up/down reflection + periodicity |
| `False` | full field period `[0, 360/nfp]` | `3` (periodic seam) | periodicity only |

`zone_geometry(span)` tiles whichever span applies with fixed 15° one-sided traces
(stellsym nfp=2 → Bob's exact 4-zone `0,30,60,90`; non-stellsym nfp=2 → 7 zones to 180).
Two constructor hooks make the full period work: `Mesh3d.write_mesh_to_file` is forced to
`stellarator_symmetry=STELLSYM` (so the end BCs are `3`, not the hardcoded `-3`), and
`get_surface_selected_phi` is matched circularly mod the field period (so the boundary
seed at `360/nfp ≡ 0` reuses the phi=0 contour — the periodic seam). The 3×3 mesh plot
(`emc3_lite_mesh_3x3.py`) needs no symmetry flag: it takes its phi slices from the grid's
own planes, so half- and full-period grids both render correctly.

Run (from repo root) — JSON-driven, same idiom as the other workflows. The launcher
generates the `.gou` + vessel from the design JSON (via the EMC3-Lite field prep,
`emc3_lite_designA_test.py --no-run`), then runs the bobgrid stages:
```bash
JSON=/data/.../design.json bash workflows/emc3_lite/sbatch/bobgrid.sh
# options: VESSEL=json|<stem>|<path>  STAGE=probe|mesh|run|all  NR/NZ/NF  PROBE_RMIN/RMAX
#          EXTRA="--no-stellsym --nrad 81 --npol 600"
```
`nfp`/`stellsym` are read from the JSON. (The Python `emc3_lite_bobgrid.py` still accepts
explicit `--json/--gou/--vessel`, plus an optional named `--config` preset for parity runs.)

---

## Summary of changes to `ext/emc3_lite/`

| File | Change | Reason |
|------|--------|--------|
| `JOB/makefile` line ~19 | `CP0 = $(FC) $(OPT)` → `CP0 = $(FC) $(OP)` | Remove `-ffpe-trap=underflow` and `-finit-real=snan`; fast mode required for compact-stellarator fields |
| `JOB/makefile` line ~52 | Link rule: `$(OPT)` → `$(OP)` | Match the object-file compiler flags so FPE trap initialisation is not reintroduced at link time |
| `Source/connection.f` (`connect_length`) | Diagnostic block uses `phi_ele` instead of reusing `phi` | The reuse clobbered the user's `Phi_plot`, so every CONNECTION cross-section came out at the same (≈0.25°) plane |
| `Source/REFERENCE.f` (`OPEN_REFERENCE`) | Uncomment the up/down symmetry-detection block (`SYM_RF=2`) | Recognise stellarator-symmetric reference slices so `mesh_2d.f`/`mesh_3d.f` build the half-period mesh correctly (from `emc3_lite_symfix`) |
| `Source/MONTE_CARLO.f` (`CASE(-2)`/`CASE(-4)`) | Add `write(97/98,…)` diagnostics → `fort.97`/`fort.98` | Log mapping-loss / inaccessible-domain particle deaths (from `emc3_lite_symfix`) |

---

## Related documentation

- [`docs/emc3_installation.md`](emc3_installation.md) — building EMC3-Lite and eelab from source
- [`docs/flare_mmesh_patches.md`](flare_mmesh_patches.md) — patches to `ext/flare/` for SOL tube handling
- `scripts/emc3_lite_designA_test.py` — working end-to-end test script
- `ext/emc3_lite/PROCESS/` — upstream W7-X reference run (working baseline)
