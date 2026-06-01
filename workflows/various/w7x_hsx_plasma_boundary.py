"""
Export plasma boundary surfaces for W7-X and HSX to STL and STEP.

W7-X  — loaded from the VMEC wout file (exact last closed flux surface, s=1).
HSX   — no VMEC equilibrium is bundled in this repo; the surface is constructed
        by fitting a SurfaceRZFourier around the magnetic axis with the known
        minor radius (~0.13 m).  Label in filename makes this clear.

Outputs go to:  output/w7x_hsx_plasma_boundary/

Run from repository root:
  conda run -n simsopt_env python workflows/various/w7x_hsx_plasma_boundary.py
"""

import os
import sys
import traceback
import importlib.util

import numpy as np

# ── dependency checks ─────────────────────────────────────────────────────────

def _require(pkg, hint):
    if importlib.util.find_spec(pkg) is None:
        print(f"Error: '{pkg}' is required. {hint}")
        sys.exit(1)

_require("simsopt", "pip install simsopt")
_require("pyvista",  "conda install -c conda-forge pyvista")

CADQUERY_AVAILABLE = importlib.util.find_spec("cadquery") is not None
if not CADQUERY_AVAILABLE:
    print("Warning: 'cadquery' not found — STEP export will be skipped.")
    print("  Install with: conda install -c conda-forge cadquery\n")

from simsopt.configs import get_data
from simsopt.geo import SurfaceRZFourier
import pyvista as pv
if CADQUERY_AVAILABLE:
    import cadquery as cq

# ── paths ─────────────────────────────────────────────────────────────────────

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.dirname(os.path.dirname(SCRIPT_DIR))
TEST_FILES = os.path.join(REPO_ROOT, "simsopt", "tests", "test_files")

W7X_WOUT = os.path.join(
    TEST_FILES,
    "wout_W7-X_without_coil_ripple_beta0p05_d23p4_tm_reference.nc",
)

OUTPUT_DIR = os.path.join(REPO_ROOT, "output", "w7x_hsx_plasma_boundary")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── resolution ────────────────────────────────────────────────────────────────

NPHI_STL    = 128
NTHETA_STL  = 64
NPHI_STEP   = 64
NTHETA_STEP = 32

# ── mesh helpers (same as starlite_plasma_boundary.py) ───────────────────────

def resample_surface(surf, nphi, ntheta):
    """Re-evaluate Fourier coefficients on a fresh full-torus grid."""
    surf_class = type(surf)
    try:
        s_hi = surf_class(
            mpol=surf.mpol, ntor=surf.ntor,
            nfp=surf.nfp, stellsym=surf.stellsym,
            quadpoints_phi=np.linspace(0, 1, nphi,   endpoint=False),
            quadpoints_theta=np.linspace(0, 1, ntheta, endpoint=False),
        )
        s_hi.set_dofs(surf.get_dofs())
        return s_hi.gamma()
    except Exception as e:
        print(f"  Warning: high-res resample failed ({e}). Using original quadpoints.")
        return surf.gamma()


def gamma_to_pyvista_mesh(gamma):
    """Closed, triangulated PyVista mesh from (nphi, ntheta, 3) array."""
    g = np.concatenate([gamma,  gamma[:1, :, :]],  axis=0)
    g = np.concatenate([g,      g[:, :1, :]],      axis=1)
    grid            = pv.StructuredGrid()
    grid.points     = g.reshape(-1, 3)
    grid.dimensions = (g.shape[1], g.shape[0], 1)
    return grid.extract_surface(algorithm="dataset_surface").triangulate()


def export_stl(mesh, path):
    mesh.save(path, binary=True)
    print(f"  STL  → {path}  ({mesh.n_points} pts, {mesh.n_cells} tris)")


def export_step(mesh, path):
    tris = mesh.faces.reshape(-1, 4)[:, 1:]
    pts  = mesh.points
    print(f"  Building CadQuery shell from {len(tris)} triangles...")
    occ_faces = []
    for tri in tris:
        p1, p2, p3 = (cq.Vector(*pts[i]) for i in tri)
        occ_faces.append(cq.Face.makeFromWires(cq.Wire.makePolygon([p1, p2, p3, p1])))
    solid = cq.Solid.makeSolid(cq.Shell.makeShell(occ_faces))
    cq.exporters.export(solid, path)
    print(f"  STEP → {path}")


def process(label, surf):
    """Run STL + STEP export pipeline for one surface."""
    print(f"\n{'─'*60}")
    print(f"{label}")
    print(f"  Type : {type(surf).__name__}")
    print(f"  mpol={surf.mpol}, ntor={surf.ntor}, nfp={surf.nfp}, stellsym={surf.stellsym}")

    # STL
    try:
        gamma = resample_surface(surf, NPHI_STL, NTHETA_STL)
        print(f"  Resampled at {gamma.shape[0]}×{gamma.shape[1]} (phi×theta) for STL")
        mesh_stl = gamma_to_pyvista_mesh(gamma)
        export_stl(mesh_stl, os.path.join(OUTPUT_DIR, f"{label}.stl"))
    except Exception:
        print("  STL export failed:")
        traceback.print_exc()

    # STEP
    if not CADQUERY_AVAILABLE:
        print("  STEP skipped (cadquery not available).")
        return
    try:
        gamma_lo = resample_surface(surf, NPHI_STEP, NTHETA_STEP)
        print(f"  Resampled at {gamma_lo.shape[0]}×{gamma_lo.shape[1]} (phi×theta) for STEP")
        mesh_step = gamma_to_pyvista_mesh(gamma_lo)
        export_step(mesh_step, os.path.join(OUTPUT_DIR, f"{label}.step"))
    except Exception:
        print("  STEP export failed:")
        traceback.print_exc()


# ── W7-X — exact LCFS from VMEC wout ─────────────────────────────────────────

print("=" * 60)
print("W7-X  (VMEC wout → exact last closed flux surface)")
print(f"  wout: {W7X_WOUT}")

if not os.path.exists(W7X_WOUT):
    print("  ERROR: wout file not found — skipping W7-X.")
else:
    try:
        surf_w7x = SurfaceRZFourier.from_wout(W7X_WOUT, s=1.0)
        print(f"  Loaded surface: mpol={surf_w7x.mpol}, ntor={surf_w7x.ntor}, nfp={surf_w7x.nfp}")
        process("W7-X_LCFS", surf_w7x)
    except Exception:
        print("  Failed to load W7-X surface:")
        traceback.print_exc()

# ── HSX — approximate surface around magnetic axis ───────────────────────────
#
# The repository does not include a VMEC equilibrium for HSX.  We therefore
# construct a SurfaceRZFourier that wraps around the magnetic axis (obtained
# from the zoo.py axis Fourier coefficients via get_data) at the published
# minor radius of HSX (~0.13 m).  This captures the torus topology and the
# axis shape but is NOT a computed flux surface.
#
# To get the true LCFS, supply a VMEC wout file and call:
#   SurfaceRZFourier.from_wout("wout_hsx.nc", s=1.0)

print("\n" + "=" * 60)
print("HSX  (axis-fitted approximate surface — no VMEC wout in repo)")

HSX_MINOR_RADIUS = 0.13   # metres, published value

try:
    _, _, ma_hsx, nfp_hsx, _ = get_data("hsx")
    print(f"  Magnetic axis loaded (nfp={nfp_hsx})")

    surf_hsx = SurfaceRZFourier.from_nphi_ntheta(
        mpol=6, ntor=6,
        stellsym=True, nfp=nfp_hsx,
        range="full torus",
    )
    surf_hsx.fit_to_curve(ma_hsx, HSX_MINOR_RADIUS, flip_theta=False)
    print(f"  Surface fitted around axis with minor radius {HSX_MINOR_RADIUS} m")

    process("HSX_approx_boundary", surf_hsx)

except Exception:
    print("  Failed to build HSX surface:")
    traceback.print_exc()

print(f"\n{'─'*60}")
print(f"Done.  Output: {OUTPUT_DIR}")
