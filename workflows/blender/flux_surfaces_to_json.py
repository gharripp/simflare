"""Embed nested flux surfaces into a simsopt-archive JSON (for Blender).

Reads the ``flux/`` cross-sections written by ``flux_surfaces_trace.py``, builds
closed full-torus flux surfaces with ``preprocessing.flux_surfaces``, and adds a
sibling top-level ``"flux_surfaces"`` key to the archive.  Designed to run after
``manifold_surfaces_to_json.py`` in the chain: pass that step's output as
``--json`` so the final JSON carries BOTH ``manifold_surfaces`` and
``flux_surfaces`` (the inject only *adds* a key; ``graph``/``simsopt_objs`` and
any existing ``manifold_surfaces`` are left untouched).

    fs = json.load(open(out))["flux_surfaces"]["surfaces"]["fs0"]
    grid = fs["grid"]            # (Nphi, M, 3) lists, metres, XYZ (closed both seams)

Run from the repo root:

    python workflows/blender/flux_surfaces_to_json.py \
        --run-dir runs/manifolds/<config> \
        --json    runs/blender/<config>/<config>_with_manifolds.json \
        --out     runs/blender/<config>/<config>_with_manifolds.json \
        --obj-dir runs/blender/<config>/obj
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from preprocessing import flux_surfaces as fs              # noqa: E402


def _write_obj_closed(grid: np.ndarray, path: str) -> None:
    """Write ``(Nphi, M, 3)`` as a Wavefront OBJ, closed in BOTH phi and poloidal u."""
    nphi, M, _ = grid.shape
    verts = grid.reshape(-1, 3)
    with open(path, "w") as f:
        for x, y, z in verts:
            f.write(f"v {x:.6e} {y:.6e} {z:.6e}\n")
        for i in range(nphi):
            ip = (i + 1) % nphi
            for j in range(M):                              # wrap poloidal too (closed)
                jp = (j + 1) % M
                a, b = i * M + j, i * M + jp
                c, d = ip * M + j, ip * M + jp
                f.write(f"f {a + 1} {c + 1} {d + 1}\n")
                f.write(f"f {a + 1} {d + 1} {b + 1}\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="run dir holding flux/")
    ap.add_argument("--json", required=True, help="archive JSON to augment")
    ap.add_argument("--out", required=True, help="output JSON path")
    ap.add_argument("--M", type=int, default=180, help="poloidal points per surface")
    ap.add_argument("--smooth-phi", type=float, default=1.0,
                    help="toroidal Gaussian sigma (planes); 0 disables")
    ap.add_argument("--nfp", type=int, default=None,
                    help="field periods (default: from flux/meta.txt)")
    ap.add_argument("--no-stellsym", action="store_true")
    ap.add_argument("--obj-dir", default=None, help="optional dir for per-surface OBJ QC")
    args = ap.parse_args()

    meta = fs.read_meta(args.run_dir)
    nfp = args.nfp if args.nfp is not None else int(meta.get("nfp", 1))

    surfaces = fs.build_flux_surfaces(args.run_dir, nfp=nfp, M=args.M,
                                      smooth_sigma_phi=args.smooth_phi)
    if not surfaces:
        print("ERROR: no flux-surface data found (run flux_surfaces_trace.py first).",
              file=sys.stderr)
        return 1
    for label, grid in surfaces.items():
        print(f"  {label}: grid {grid.shape}")

    payload = fs.surfaces_to_payload(surfaces, nfp=nfp, stellsym=not args.no_stellsym)

    with open(args.json) as f:
        archive = json.load(f)
    if "flux_surfaces" in archive:
        print("  NOTE: overwriting an existing 'flux_surfaces' key.")
    archive["flux_surfaces"] = payload

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(archive, f)
    print(f"Wrote   : {args.out}")

    if args.obj_dir:
        os.makedirs(args.obj_dir, exist_ok=True)
        for label, grid in surfaces.items():
            path = os.path.join(args.obj_dir, f"flux_{label}.obj")
            _write_obj_closed(grid, path)
            print(f"  OBJ → {path}  ({grid.shape[0] * grid.shape[1]} verts)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
