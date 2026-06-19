"""Embed renderable 3-D manifold surfaces into a simsopt-archive JSON (for Blender).

Reads a manifold run directory (``ManifoldPaths`` layout, as produced by the
pyoculus manifold tracer) and a base simsopt archive, builds the full-torus
manifold surfaces with ``preprocessing.manifold_surfaces``, and writes an
augmented copy of the archive with a sibling top-level ``"manifold_surfaces"``
key for a standalone Blender render app.

The base archive's ``graph`` / ``simsopt_objs`` are copied verbatim — the JSON is
loaded as a plain dict and only a new key is *added* — so legacy readers
(``simsopt._core.load`` / ``preprocessing.simsopt_io.load_design``) are
unaffected, and the renderer can read the manifold grids without simsopt:

    surf = json.load(open(out))["manifold_surfaces"]["branches"]["stable"]["+"]
    grid = surf["grid"]          # (Nphi, M, 3) nested lists, metres, XYZ

Run from the repository root, e.g.:

    python workflows/blender/manifold_surfaces_to_json.py \
        --run-dir runs/manifolds/orginal_designA_scaled \
        --json    runs/manifolds/orginal_designA_scaled/orginal_designA_scaled.json \
        --out     runs/blender/orginal_designA_scaled/orginal_designA_scaled_with_manifolds.json \
        --obj-dir runs/blender/orginal_designA_scaled/obj   # optional, for QC

Usually launched in batch over a glob of designs — see
``workflows/blender/sbatch/manifold_surfaces.sh``.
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

from preprocessing import manifold_surfaces as ms        # noqa: E402


def _write_obj(grid: np.ndarray, path: str) -> None:
    """Write ``(Nphi, M, 3)`` as a Wavefront OBJ (phi seam closed, u open).

    Pure numpy — no pyvista — so QC export always works.
    """
    nphi, M, _ = grid.shape
    verts = grid.reshape(-1, 3)
    faces = []
    for i in range(nphi):                                 # wrap phi (periodic)
        ip = (i + 1) % nphi
        for j in range(M - 1):                            # u open (no wrap)
            a, b = i * M + j, i * M + j + 1
            c, d = ip * M + j, ip * M + j + 1
            faces.append((a, c, d))                        # 1-based written below
            faces.append((a, d, b))
    with open(path, "w") as f:
        for x, y, z in verts:
            f.write(f"v {x:.6e} {y:.6e} {z:.6e}\n")
        for a, b, c in faces:
            f.write(f"f {a + 1} {b + 1} {c + 1}\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="manifold run directory")
    ap.add_argument("--json", required=True, help="base simsopt archive JSON")
    ap.add_argument("--out", required=True, help="output augmented JSON path")
    ap.add_argument("--M", type=int, default=200, help="points along each leg (u)")
    ap.add_argument("--smooth-phi", type=float, default=1.0,
                    help="Gaussian sigma (planes) for toroidal smoothing; 0 disables")
    ap.add_argument("--phi-upsample", type=int, default=1,
                    help="cubic toroidal upsampling factor (smoother render; e.g. 4)")
    ap.add_argument("--truncate-mode", choices=("common", "per_plane"),
                    default="common", help="equalise leg length across planes")
    ap.add_argument("--no-clip-vessel", action="store_true",
                    help="do NOT truncate ribbons at the vessel wall")
    ap.add_argument("--nfp", type=int, default=None,
                    help="field periods (default: inferred from the run dir)")
    ap.add_argument("--no-stellsym", action="store_true",
                    help="record stellsym=false in the payload metadata")
    ap.add_argument("--obj-dir", default=None,
                    help="optional dir to also dump one OBJ per leg for QC")
    args = ap.parse_args()

    nfp = args.nfp if args.nfp is not None else ms.infer_nfp(args.run_dir)
    print(f"Run dir : {args.run_dir}")
    print(f"X-point : {ms.xpoint_type(args.run_dir) or '(unknown)'}   nfp={nfp}")

    surfaces = ms.build_manifold_surfaces(
        args.run_dir, nfp=nfp, M=args.M,
        clip_vessel=not args.no_clip_vessel,
        truncate_mode=args.truncate_mode,
        smooth_sigma_phi=args.smooth_phi,
        phi_upsample=args.phi_upsample,
    )
    if not surfaces:
        print("ERROR: no manifold leg data found in run dir.", file=sys.stderr)
        return 1
    for kind, arms in surfaces.items():
        for arm, grid in arms.items():
            print(f"  {kind:9s} {arm}: grid {grid.shape}")

    payload = ms.surfaces_to_payload(surfaces, nfp=nfp,
                                     stellsym=not args.no_stellsym)

    # --- non-destructive injection: load base archive as opaque dict, add key ---
    with open(args.json) as f:
        archive = json.load(f)
    if "manifold_surfaces" in archive:
        print("  NOTE: overwriting an existing 'manifold_surfaces' key.")
    archive["manifold_surfaces"] = payload

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(archive, f)
    print(f"Wrote   : {args.out}")

    # --- optional mesh dump (OBJ) for visual QC ---
    if args.obj_dir:
        os.makedirs(args.obj_dir, exist_ok=True)
        for kind, arms in surfaces.items():
            for arm, grid in arms.items():
                tag = 'plus' if arm == '+' else 'minus' if arm == '-' else arm
                path = os.path.join(args.obj_dir, f"manifold_{kind}_{tag}.obj")
                _write_obj(grid, path)
                print(f"  OBJ → {path}  ({grid.shape[0] * grid.shape[1]} verts)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
