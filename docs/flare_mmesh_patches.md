# FLARE mmesh patches — SOL tube boundary handling

**File patched**: `ext/flare/src/fortran/mmesh/unstructured/mmesh.f90`
**FLARE rebuilt**: 2026-05-28
**FIREFLY rebuilt**: 2026-05-27 (ABI compatibility — see [Rebuild rules](#rebuild-rules))

---

## Background

When FLARE generates an unstructured mmesh, it traces field lines from each flux tube
to neighbouring phi planes and builds a reference map (`iparam_tmap`). SOL tubes that
terminate on the vessel wall before reaching the adjacent phi plane cause two distinct
failure modes that crashed the pipeline. Both are patched below.

---

## Patch 1 — `init_torosf_map`: mark boundary SOL tubes as UNDEFINED_TMAP

**Location**: `init_torosf_map`, inside the `if (ierr > 0)` block (~line 885)

**Symptom**: `mcoords` failed with the error "failed to find reference map" for SOL
flux tubes whose traced field line ended on the wall before reaching the target phi
plane. Two observable winding-number patterns were seen:

| `wn(0:4)` | Meaning |
|---|---|
| `0 1 1 1 1` | Field-line endpoint is **outside** the flux surface (wall hit); all 4 corners of the cross-section are inside. |
| `1 1 1 1 0` | Field-line endpoint is **inside** (winding number 1), but one corner is outside — tube sits at the stellarator symmetry phi boundary (`iphi=0` or `iphi=nphi-1`) where mcoords cannot resolve the cross-section. |

Note: `wn(0)` is the winding number of the **field-line endpoint** (traced from the
phi plane inward); `wn(1:4)` are the winding numbers of the **four corner nodes** of
the flux-tube cross-section at the same phi plane. They are computed from different
reference surfaces, which is why the "center outside, corners inside" pattern is
physically consistent.

**Fix** (replaces the former hard abort):

```fortran
! Wall-terminating SOL tubes at the stellarator symmetry boundary
! (iphi=0 or iphi=nphi-1) can fail mcoords because the field-line
! did not reach this phi plane. Their cross-section is degenerate:
! wn(0)==0 (field-line endpoint hit the wall) is one symptom;
! mcoords failure with wn(0)==1 but a corner outside is another.
! Both are safe to mark UNDEFINED_TMAP rather than crash.
if (wn(0) == 0 .or. (iphi == 0 .or. iphi == this%nphi-1)) then
   this%iparam_tmap(2, side, itube) = UNDEFINED_TMAP
   cycle
endif
```

`UNDEFINED_TMAP = -2` (defined at line 10). Tubes with this value are skipped by
the downstream tracing and heat-load code — the SOL field lines that truly reach the
wall produce no contribution to the reference map, which is physically correct.

Note: `ERROR_RZMESH` and `ERROR_XSECT` files are written before this guard, so they
appear on disk even for tubes that are successfully skipped. This is harmless — they
are debug artefacts for the last failing tube encountered.

---

## Patch 2 — `lbound_tube` / `ubound_tube`: guard against sentinel izone_tube

**Location**: functions `lbound_tube` (~line 337) and `ubound_tube` (~line 358)

**Symptom**: After Patch 1, `firefly_geometry.set_pfc` / `firefly_tasks.heat_load_proxy`
crashed with `free(): invalid pointer` in `tracing_MOD_init`. The crash was in
`deallocate(icell_offset)` inside FLARE's `tracing.f90`.

**Root cause**: FLARE uses `izone_tube(itube) = nzones` as a sentinel value for
wall-terminated or undefined tubes (tubes that have no valid phi zone). The array
`iphi_zone` is allocated as `(0:1, 0:nzones-1)` — index `nzones` is out of bounds.
`lbound_tube` and `ubound_tube` both compute `iphi_zone(*, izone_tube(itube))` without
checking the sentinel, so for the ~76,000 undefined tubes they read garbage values.
Those garbage values are summed into `icell_offset`, a running accumulator in
`tracing_MOD_init`. The corrupted accumulator was then passed to `alloc()`, which
wrote garbage into the allocator's bookkeeping, causing `deallocate` to crash.

**Fix**:

```fortran
pure recursive function lbound_tube(this, itube) result(lb)
  ! ...
  ! izone_tube == nzones is the sentinel for wall-terminated/undefined tubes
  ! that have no valid zone.  Guard against the out-of-bounds iphi_zone access.
  if (this%izone_tube(itube) >= this%nzones) then
     lb = 0
  else
     lb = this%iphi_zone(0, this%izone_tube(itube))
  endif
end function lbound_tube

pure recursive function ubound_tube(this, itube) result(ub)
  ! izone_tube == nzones is the sentinel for wall-terminated/undefined tubes.
  if (this%izone_tube(itube) >= this%nzones) then
     ub = 0
  else
     ub = this%iphi_zone(1, this%izone_tube(itube))
  endif
end function ubound_tube
```

Returning `lb = ub = 0` for sentinel tubes means their phi range is empty (zero
length), so `tracing_MOD_init` accumulates zero cells for them — no corruption.

---

## Rebuild rules

**Build order**: MOOSE → FLARE → FIREFLY (each links against the previous).

**Critical**: whenever FLARE is patched and rebuilt, FIREFLY **must** be rebuilt
immediately afterwards. FIREFLY's Fortran modules are compiled against FLARE's `.mod`
files. Stale `.mod` files cause an ABI mismatch that manifests as `free(): invalid
pointer` in `tracing_MOD_init` at runtime — indistinguishable from the izone_tube
crash until you check the `.so` timestamps.

```bash
source /data/common/software/install/miniconda3/etc/profile.d/conda.sh
conda activate /data/common/raffael.wendlinger/envs/simflare

# Reconfigure if CMakeCache is stale (CMAKE_HOME_DIRECTORY points to wrong path):
rm ext/flare/build/CMakeCache.txt
cmake -S ext/flare -B ext/flare/build \
    -DCMAKE_INSTALL_PREFIX=/data/common/raffael.wendlinger/envs/simflare

make -C ext/flare/build   -j4 install   # rebuilds libFLARE.so

rm ext/firefly/build/CMakeCache.txt     # only if cmake source path is stale
cmake -S ext/firefly -B ext/firefly/build \
    -DCMAKE_INSTALL_PREFIX=/data/common/raffael.wendlinger/envs/simflare

make -C ext/firefly/build -j4 install   # rebuilds libFIREFLY.so + Python extension
```

cmake installs to `lib/` directly; no `lib64 → lib` copy is needed.

Verify timestamps after building:

```bash
ls -lh /data/common/raffael.wendlinger/envs/simflare/lib/libFLARE.so
ls -lh /data/common/raffael.wendlinger/envs/simflare/lib/libFIREFLY.so
```

FIREFLY's timestamp must be **newer** than FLARE's. If it is older, rebuild FIREFLY.

---

## Installed .so timestamps (as of 2026-05-28)

| Library | Timestamp | Notes |
|---|---|---|
| `libMOOSE.so` | 2026-05-18 | No source changes; skip unless MOOSE is patched |
| `libFLARE.so` | 2026-05-28 | Both patches applied |
| `libFIREFLY.so` | 2026-05-27 | Rebuilt to match FLARE ABI after the May-23 FLARE patch; the May-28 FLARE rebuild did not change the Fortran module interfaces, so no re-link was needed |

---

## Related files

- `ext/flare/src/fortran/mmesh/unstructured/tracing.f90` — contains `tracing_MOD_init`
  where `icell_offset` is accumulated via `lbound_tube`/`ubound_tube`
- `ext/firefly/src/fortran/geometry.f90` — `set_pfc` calls `tracing_workspace(mesh, pfc)`
  which triggers `tracing_MOD_init`
- `scripts/test_firefly.py` — minimal end-to-end test of mmesh → Firefly pipeline;
  submit via `scripts/sbatch/test_firefly.sbatch`
