# Reactor scaling study

Extrapolate the small `designA` QA stellarator (R≈0.5 m, B0≈0.0875 T, A≈6.67) toward
reactor-relevant size and field, and track how **ideal-MHD stability** (Mercier
`DMerc` and the ideal-ballooning eigenvalue λ) evolves. Anchored to ASDEX Upgrade-,
ITER-, and Helios-like operating points.

## Physics chain (per grid node)

Mirrors the Helios 0D-scoping → equilibrium → stability flow:

```
(scale L, B0)                       scale_design.py   (geometry ×L, currents → B0)
   → n_e = 0.6 · n_cutoff(B0)       scaling_physics.py (ECRH O-mode cutoff, n ∝ B²)
   → T   from ISS04 confinement (H)
   → p, β = 2µ0⟨p⟩/B²
   → finite-β VMEC (fixed boundary) run_vmec_from_json.py --run-fixed
   → DMerc(s)                        mercier.py
   → ballooning λ(s)                 run_vmec_ballooning_scan.py
   → one row in scaling_results.csv  run_scaling_point.py
```

**Key caveat — scale invariance.** Ideal MHD is invariant under a uniform geometric
scale + field scale at fixed β: `DMerc` and λ do not move. So size + current scaling
*alone* changes nothing; the stability variation comes entirely from **β** (set by the
n→T→β loop) and the plasma **shape / aspect ratio**. The Stage-1 `inv_L*` nodes
(fixed β, varying L) are the sanity check: their stability metrics must be flat.

## Files

| File | Role |
|---|---|
| `scale_design.py` | Uniform geometric scale (surface+axis+coils) + current scaling to a target B0; saves a consistent simsopt JSON. |
| `../../src/analysis/scaling_physics.py` | 0D density / ISS04 confinement / temperature / β (pure functions, unit-tested). |
| `../../src/analysis/mercier.py` | Read `DMerc` and contributions from a VMEC `wout`. |
| `run_scaling_point.py` | One grid node end to end → `scaling_results.csv` row. |
| `plot_scaling.py` | Stability vs β, (R,B0) maps, vs aspect ratio. |
| `sbatch/scaling_point.sbatch` | One node as a SLURM job. |
| `sbatch/scaling_grid.sh` | Define the grid; submit all nodes + a dependent plot job. |
| `tests/test_scaling_physics.py` | Unit tests (`python workflows/scaling/tests/test_scaling_physics.py`). |

## Running

```bash
# Fast wiring smoke test (1 node, debug VMEC/mgrid resolution):
SMOKE=1 bash workflows/scaling/sbatch/scaling_grid.sh

# Full anchor grid + scale-invariance sweep:
bash workflows/scaling/sbatch/scaling_grid.sh

# A single custom node on the login node (debug res only):
python workflows/scaling/run_scaling_point.py --tag test --outdir runs/scaling/adhoc \
    --scale 3.3 --b0 2.5 --P-MW 20 --H 1.0 --debug-grid
```

Outputs land in `runs/scaling/grid_<timestamp>/` (per-node subdirs with the scaled
JSON, `wout`, Mercier CSV, ballooning scan/plots) plus the shared
`scaling_results.csv` and summary PNGs.

## Aspect ratio

Uniform scaling preserves the base aspect ratio (A≈6.67). Independent R/a variation is
not a uniform scale and, for a stellarator, generally needs coil re-optimisation (as
Helios did with DESC) — it is **not** done here. The plotting supports an
aspect-ratio axis for when such re-optimised boundaries are added later.
