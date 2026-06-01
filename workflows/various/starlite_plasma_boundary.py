"""
Export the STARLITE (STAR_Lite-A) plasma boundary surfaces to STL and STEP.

Loads the three iota configurations from STAR_Lite-A.json, evaluates each
BoozerSurface.surface on a fine grid, and writes:
  output/starlite_plasma_boundary/starlite_<config>.stl   (PyVista, binary)
  output/starlite_plasma_boundary/starlite_<config>.step  (CadQuery, faceted B-rep)

Run from the repository root:
  python workflows/various/starlite_plasma_boundary.py
"""

import os
import sys
import traceback
import importlib.util

import numpy as np

# ── dependency checks ────────────────────────────────────────────────────────

def _require(pkg, install_hint):
    if importlib.util.find_spec(pkg) is None:
        print(f"Error: '{pkg}' is required. {install_hint}")
        sys.exit(1)

_require("simsopt", "pip install simsopt")
_require("pyvista", "conda install -c conda-forge pyvista")

CADQUERY_AVAILABLE = importlib.util.find_spec("cadquery") is not None
if not CADQUERY_AVAILABLE:
    print("Warning: 'cadquery' not found — STEP export will be skipped.")
    print("  Install with: conda install -c conda-forge cadquery\n")

from simsopt import load
import pyvista as pv
if CADQUERY_AVAILABLE:
    import cadquery as cq

# ── paths ────────────────────────────────────────────────────────────────────

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.dirname(os.path.dirname(SCRIPT_DIR))
CONFIG_PATH = os.path.join(
    REPO_ROOT, "simsopt", "src", "simsopt", "configs", "STAR_Lite-A.json"
)
OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "starlite_plasma_boundary")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── resolution ───────────────────────────────────────────────────────────────

# STL — high resolution for smooth mesh
NPHI_STL   = 128   # toroidal points (full torus)
NTHETA_STL = 64   # poloidal points

# STEP — lower resolution; CadQuery builds one OCC face per triangle
NPHI_STEP   = 64
NTHETA_STEP = 32

# ── config index mapping (must match zoo.py) ─────────────────────────────────

CONFIGS = [
    (0, "medium_iota0.23"),   # on-axis iota ≈ 0.23
    (1, "low_iota0.20"),      # on-axis iota ≈ 0.20
    (2, "high_iota0.30"),     # on-axis iota ≈ 0.30
]

# ── helpers ──────────────────────────────────────────────────────────────────

def resample_surface(surf, nphi, ntheta):
    """
    Return gamma (nphi, ntheta, 3) by re-evaluating the surface Fourier
    coefficients on a fresh full-torus grid.  Falls back to surf.gamma()
    if reconstruction fails.
    """
    surf_class = type(surf)
    try:
        phi_pts   = np.linspace(0, 1, nphi,   endpoint=False)
        theta_pts = np.linspace(0, 1, ntheta, endpoint=False)
        s_hi = surf_class(
            mpol=surf.mpol, ntor=surf.ntor,
            nfp=surf.nfp, stellsym=surf.stellsym,
            quadpoints_phi=phi_pts, quadpoints_theta=theta_pts,
        )
        s_hi.set_dofs(surf.get_dofs())
        return s_hi.gamma()
    except Exception as e:
        print(f"  Warning: high-res resample failed ({e}). Using original quadpoints.")
        return surf.gamma()


def gamma_to_closed_pyvista_mesh(gamma):
    """
    Convert an (nphi, ntheta, 3) array to a closed, triangulated PyVista mesh.
    Seams are closed by appending the first phi/theta rows.
    """
    # close both seams
    g = np.concatenate([gamma,   gamma[:1, :, :]],  axis=0)  # phi seam
    g = np.concatenate([g,       g[:, :1, :]],      axis=1)  # theta seam

    grid = pv.StructuredGrid()
    grid.points      = g.reshape(-1, 3)                     # C-order
    grid.dimensions  = (g.shape[1], g.shape[0], 1)          # (ntheta+1, nphi+1, 1)

    return grid.extract_surface(algorithm="dataset_surface").triangulate()


def export_stl(mesh, path):
    mesh.save(path, binary=True)
    print(f"  STL  → {path}  ({mesh.n_points} pts, {mesh.n_cells} tris)")


def export_step(mesh, path):
    """Build a faceted STEP B-rep from a triangulated PyVista mesh via CadQuery."""
    tris     = mesh.faces.reshape(-1, 4)[:, 1:]   # (n, 3) — strip leading count
    pts      = mesh.points
    n_tris   = len(tris)

    print(f"  Building CadQuery shell from {n_tris} triangles (may take a moment)...")
    occ_faces = []
    for tri in tris:
        p1, p2, p3 = (cq.Vector(*pts[i]) for i in tri)
        wire = cq.Wire.makePolygon([p1, p2, p3, p1])
        occ_faces.append(cq.Face.makeFromWires(wire))

    shell = cq.Shell.makeShell(occ_faces)
    solid = cq.Solid.makeSolid(shell)
    cq.exporters.export(solid, path)
    print(f"  STEP → {path}")

# ── main ─────────────────────────────────────────────────────────────────────

print(f"Loading STAR_Lite-A from:\n  {CONFIG_PATH}\n")
try:
    [boozer_surfaces, iota_Gs, axis_curves, xpoint_curves] = load(CONFIG_PATH)
    print(f"Loaded {len(boozer_surfaces)} BoozerSurface configurations.\n")
except Exception as e:
    print(f"Error loading config: {e}")
    traceback.print_exc()
    sys.exit(1)

for configID, config_name in CONFIGS:
    print(f"{'─'*60}")
    print(f"Config {configID}: {config_name}")

    surf = boozer_surfaces[configID].surface
    print(f"  Type : {type(surf).__name__}")
    print(f"  mpol={surf.mpol}, ntor={surf.ntor}, nfp={surf.nfp}, stellsym={surf.stellsym}")

    # ── STL ──────────────────────────────────────────────────────────────────
    try:
        gamma = resample_surface(surf, NPHI_STL, NTHETA_STL)
        print(f"  Resampled at {gamma.shape[0]}×{gamma.shape[1]} (phi×theta) for STL")
        mesh_stl = gamma_to_closed_pyvista_mesh(gamma)
        export_stl(mesh_stl, os.path.join(OUTPUT_DIR, f"starlite_{config_name}.stl"))
    except Exception:
        print("  STL export failed:")
        traceback.print_exc()

    # ── STEP ─────────────────────────────────────────────────────────────────
    if not CADQUERY_AVAILABLE:
        print("  STEP skipped (cadquery not available).")
        continue

    try:
        gamma_lo = resample_surface(surf, NPHI_STEP, NTHETA_STEP)
        print(f"  Resampled at {gamma_lo.shape[0]}×{gamma_lo.shape[1]} (phi×theta) for STEP")
        mesh_step = gamma_to_closed_pyvista_mesh(gamma_lo)
        export_step(mesh_step, os.path.join(OUTPUT_DIR, f"starlite_{config_name}.step"))
    except Exception:
        print("  STEP export failed:")
        traceback.print_exc()

print(f"\n{'─'*60}")
print(f"Done.  Output: {OUTPUT_DIR}")
