#!/usr/bin/env python
"""Run one node of the reactor scaling grid, end to end.

Pipeline for a single operating point ``(scale L, B0 target, heating power)``:

  1. Scale the base design (geometry by L, currents to hit B0)  -> scaled JSON
     [workflows/scaling/scale_design.py]
  2. 0D physics: density from the ECRH cutoff, T from ISS04 confinement, pressure
     -> beta                                   [src/analysis/scaling_physics.py]
  3. Fixed-boundary finite-beta VMEC at that beta
     [workflows/hint/run_vmec_from_json.py --run-fixed]
  4. Mercier stability from the wout           [src/analysis/mercier.py]
  5. Ideal-ballooning scan from the wout
     [ext/ballooning/run_vmec_ballooning_scan.py]
  6. Append a results row (size, field, n, T, beta, min_DMerc, max lambda, ...) to
     the shared scaling_results.csv.

The VMEC and ballooning steps reuse the exact entry points that the standalone
``workflows/ballooning/sbatch/ballooning.sbatch`` pipeline calls, so the physics and
resolution conventions stay identical.

Run from the repo root with the simflare env active. Heavy steps (VMEC + Boozer +
FEM eigenproblem) should go through SLURM (see sbatch/scaling_grid.sh); use
``--debug-grid`` for a fast login-node smoke test.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# src/ and ext/ are on sys.path via the env .pth; import after REPO_ROOT is known.
from analysis.mercier import read_mercier, write_mercier_csv  # noqa: E402
from analysis.scaling_physics import operating_point  # noqa: E402
from scale_design import scale_design  # noqa: E402  (workflows/scaling is the script dir)

RESULTS_COLUMNS = [
    "tag", "L", "R", "a", "aspect_ratio", "B0", "current_factor",
    "P_MW", "H", "iota", "n_e", "n_cutoff", "T_keV", "beta_percent", "beta_vmec",
    "sudo_frac", "min_DMerc", "n_unstable_mercier", "mercier_stable",
    "lambda_max", "n_unstable_balloon",
]


def _find_wout(rundir: Path, tag: str) -> Path:
    candidates = sorted(rundir.glob(f"wout_{tag}*.nc"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(f"VMEC produced no wout_{tag}*.nc in {rundir}")
    return candidates[-1]


def _run(cmd: list[str], cwd: Path | None = None, extra_env: dict | None = None) -> None:
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    print(f"\n+ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)


def run_point(args: argparse.Namespace) -> dict:
    outdir = Path(args.outdir).resolve()
    rundir = outdir / args.tag
    rundir.mkdir(parents=True, exist_ok=True)

    # ── 1. scale the design ──────────────────────────────────────────────────────
    scaled_json = rundir / f"design_{args.tag}.json"
    if scaled_json.exists() and not args.force_rescale:
        print(f"Reusing scaled design: {scaled_json}")
        from simsopt._core import load as simsopt_load
        from preprocessing.simsopt_io import load_design  # noqa: F401
        d = simsopt_load(str(scaled_json))
        surf = (d[0][0] if isinstance(d[0], (list, tuple)) else d[0]).surface
        R, a = float(surf.major_radius()), float(surf.minor_radius())
        scale_summary = {"major_radius": R, "minor_radius": a, "B0_final": args.b0,
                         "current_factor": float("nan")}
    else:
        scale_summary = scale_design(
            args.base_json, scaled_json, L=args.scale, B0_target=args.b0,
        )
        R = scale_summary["major_radius"]
        a = scale_summary["minor_radius"]

    B0 = scale_summary["B0_final"]

    # ── 2. 0D operating point ────────────────────────────────────────────────────
    op = operating_point(R=R, a=a, B=B0, P_MW=args.P_MW, iota=args.iota, H=args.H,
                         density_frac=args.density_frac, harmonic=args.harmonic)
    beta_percent = op["beta_percent"]
    print(f"\n[{args.tag}] R={R:.3f} a={a:.3f} A={R/a:.2f} B0={B0:.3f} T")
    print(f"[{args.tag}] n_e={op['n_e']:.3e} m^-3  T={op['T_keV']:.2f} keV  "
          f"beta={beta_percent:.3f}%  sudo_frac={op['sudo_frac']:.2f}")

    # Optional override of the beta actually fed to VMEC (e.g. a Helios-style hard cap,
    # or a fixed beta for the Stage-1 scale-invariance check / smoke tests). The 0D
    # physics is still computed and recorded above for reference.
    beta_for_vmec = args.beta_percent_override if args.beta_percent_override is not None else beta_percent
    if args.beta_percent_override is not None:
        print(f"[{args.tag}] overriding VMEC beta -> {beta_for_vmec:.4g}% "
              f"(physics beta was {beta_percent:.4g}%)")

    # ── 3. VMEC fixed-boundary at this beta (writes wout into rundir) ─────────────
    vmec_cmd = [
        sys.executable, str(REPO_ROOT / "workflows/hint/run_vmec_from_json.py"),
        str(scaled_json), "--outdir", ".", "--tag", args.tag,
        "--beta-percent", f"{beta_for_vmec:.8g}", "--imin", f"{args.imin:g}",
        "--run-fixed",
    ]
    if args.debug_grid:
        vmec_cmd.append("--debug-grid")
    _run(vmec_cmd, cwd=rundir)
    wout = _find_wout(rundir, args.tag)
    print(f"[{args.tag}] wout = {wout}")

    # ── 4. Mercier ───────────────────────────────────────────────────────────────
    merc = read_mercier(wout, s_min=args.s_min, s_max=args.s_max)
    write_mercier_csv(merc, rundir / f"{args.tag}_mercier.csv")
    print(f"[{args.tag}] min_DMerc={merc['min_DMerc']:.4e}  "
          f"n_unstable={merc['n_unstable']}  stable={merc['mercier_stable']}")

    # ── 5. ballooning scan ───────────────────────────────────────────────────────
    ns = 5 if args.debug_grid else args.ns
    nalpha = 4 if args.debug_grid else args.nalpha
    nalpha0 = 3 if args.debug_grid else args.nalpha0
    nturn = 4 if args.debug_grid else args.nturn
    balloon_cmd = [
        sys.executable, str(REPO_ROOT / "ext/ballooning/run_vmec_ballooning_scan.py"),
        "--wout", str(wout), "--outdir", str(rundir), "--label", args.tag,
        "--mboz", str(args.mboz), "--nboz", str(args.nboz), "--nturn", str(nturn),
        "--ns", str(ns), "--s-min", str(args.s_min), "--s-max", str(args.s_max),
        "--nalpha", str(nalpha), "--nalpha0", str(nalpha0),
    ]
    _run(balloon_cmd, extra_env={"PYTHONPATH": f"{REPO_ROOT / 'ext/ballooning'}:{os.environ.get('PYTHONPATH', '')}",
                                 "MPLBACKEND": "Agg"})
    balloon_summary = json.loads((rundir / f"{args.tag}_ballooning_summary.json").read_text())
    lambda_max = balloon_summary.get("lambda_max_global", float("nan"))
    n_unstable_balloon = len(balloon_summary.get("unstable_surfaces", []))
    print(f"[{args.tag}] lambda_max={lambda_max:.4e}  n_unstable_balloon={n_unstable_balloon}")

    # ── 6. results row ───────────────────────────────────────────────────────────
    row = {
        "tag": args.tag, "L": args.scale, "R": R, "a": a, "aspect_ratio": R / a,
        "B0": B0, "current_factor": scale_summary.get("current_factor", float("nan")),
        "P_MW": args.P_MW, "H": args.H, "iota": args.iota,
        "n_e": op["n_e"], "n_cutoff": op["n_cutoff"], "T_keV": op["T_keV"],
        "beta_percent": beta_percent, "beta_vmec": beta_for_vmec,
        "sudo_frac": op["sudo_frac"],
        "min_DMerc": merc["min_DMerc"], "n_unstable_mercier": merc["n_unstable"],
        "mercier_stable": merc["mercier_stable"],
        "lambda_max": lambda_max, "n_unstable_balloon": n_unstable_balloon,
    }
    (rundir / f"{args.tag}_scaling_point.json").write_text(json.dumps(row, indent=2))
    _append_results_row(outdir / "scaling_results.csv", row)
    print(f"\n[{args.tag}] done -> {rundir}")
    return row


def _append_results_row(csv_path: Path, row: dict) -> None:
    """Append a row to the shared results CSV, writing a header if new."""
    new = not csv_path.exists()
    with csv_path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RESULTS_COLUMNS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in RESULTS_COLUMNS})


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-json",
                   default="/data/common/raffael.wendlinger/data/orginal_designA_scaled/designA_after_scaled.json")
    p.add_argument("--tag", required=True, help="Unique label for this grid node")
    p.add_argument("--outdir", required=True, help="Grid run directory (shared across nodes)")
    p.add_argument("--scale", "-L", type=float, default=1.0, help="Geometric scale factor L")
    p.add_argument("--b0", type=float, required=True, help="Target on-axis |B| [T]")
    p.add_argument("--P-MW", type=float, default=10.0, dest="P_MW", help="Heating power [MW]")
    p.add_argument("--H", type=float, default=1.0, help="ISS04 confinement enhancement factor")
    p.add_argument("--iota", type=float, default=0.46, help="Rotational transform at 2/3 radius")
    p.add_argument("--imin", type=float, default=0.0, help="VMEC min toroidal current [A]")
    p.add_argument("--density-frac", type=float, default=0.6, dest="density_frac")
    p.add_argument("--harmonic", type=int, default=1, help="ECRH cyclotron harmonic")
    p.add_argument("--beta-percent-override", type=float, default=None,
                   dest="beta_percent_override",
                   help="Force this beta [%] into VMEC instead of the 0D-physics value")
    # ballooning / Boozer resolution (defaults match ballooning.sbatch)
    p.add_argument("--mboz", type=int, default=24)
    p.add_argument("--nboz", type=int, default=24)
    p.add_argument("--nturn", type=int, default=8)
    p.add_argument("--ns", type=int, default=11)
    p.add_argument("--s-min", type=float, default=0.05, dest="s_min")
    p.add_argument("--s-max", type=float, default=0.95, dest="s_max")
    p.add_argument("--nalpha", type=int, default=8)
    p.add_argument("--nalpha0", type=int, default=7)
    p.add_argument("--debug-grid", action="store_true", help="Low-res smoke test")
    p.add_argument("--force-rescale", action="store_true", help="Rebuild scaled JSON even if cached")
    return p


def main() -> None:
    args = parser().parse_args()
    run_point(args)


if __name__ == "__main__":
    main()
