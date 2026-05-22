"""Generate a Kisslinger vessel file from a PillPipeSDF embedded in a simsopt JSON."""
import os
import numpy as np


def _resample_closed_rz(points, n_points):
    """Return a closed R-Z contour with exactly n_points samples."""
    center = points.mean(axis=0)
    angle = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    points = points[np.argsort(angle)]

    keep = [0]
    for i in range(1, len(points)):
        if np.linalg.norm(points[i] - points[keep[-1]]) > 1.0e-5:
            keep.append(i)
    points = points[keep]

    closed = np.vstack([points, points[0]])
    ds = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    arclen = np.concatenate([[0.0], np.cumsum(ds)])
    if arclen[-1] <= 0.0:
        raise RuntimeError("degenerate PillPipeSDF vessel slice")

    sample = np.linspace(0.0, arclen[-1], n_points)
    r = np.interp(sample, arclen, closed[:, 0])
    z = np.interp(sample, arclen, closed[:, 1])
    return np.column_stack([r, z])


def _slice_surface_at_cylindrical_phi(xyz, phi_rad):
    """Intersect a sampled closed 3D surface with a constant cylindrical-phi plane."""
    ca, sa = np.cos(phi_rad), np.sin(phi_rad)
    normal = np.array([-sa, ca, 0.0])
    radial = np.array([ca, sa, 0.0])

    edges = [
        (xyz, np.roll(xyz, -1, axis=0)),      # periodic surface direction
        (xyz[:, :-1, :], xyz[:, 1:, :]),      # closed poloidal direction
    ]

    points = []
    for p0, p1 in edges:
        q0 = p0.reshape(-1, 3)
        q1 = p1.reshape(-1, 3)
        d0 = q0 @ normal
        d1 = q1 @ normal
        denom = d0 - d1
        mask = (np.abs(denom) > 1.0e-12) & (d0 * d1 <= 0.0)
        if not np.any(mask):
            continue

        t = d0[mask] / denom[mask]
        q = q0[mask] + t[:, None] * (q1[mask] - q0[mask])
        q = q[(q @ radial) > 1.0e-8]
        if q.size:
            points.append(q)

    if not points:
        raise RuntimeError(
            f"PillPipeSDF has no vessel intersection at phi={np.degrees(phi_rad):.3f} deg"
        )

    q = np.vstack(points)
    return np.column_stack([np.linalg.norm(q[:, :2], axis=1), q[:, 2]])


def _cylindrical_phi_slices_from_sdf(sdf, target_degs, n_points, n_phi_sample):
    """Slice PillPipeSDF at true constant cylindrical phi and return R-Z contours."""
    # Use at least moderate poloidal resolution for the triangulated slicing
    # surface, independent of the requested output contour resolution.
    n_theta_sample = max(n_points, 128)
    phi_norm_dense = np.linspace(0, 1, n_phi_sample, endpoint=False)
    theta_norm = np.linspace(0, 1, n_theta_sample, endpoint=False)

    print("  Sampling PillPipeSDF surface ...", end="", flush=True)
    xyz = sdf.gamma(phi_norm_dense, theta_norm)[0]
    xyz = np.concatenate([xyz, xyz[:, :1, :]], axis=1)
    print(" done")

    contours = []
    for phi_deg in target_degs:
        rz = _slice_surface_at_cylindrical_phi(xyz, np.radians(phi_deg))
        contours.append(_resample_closed_rz(rz, n_points))
    return contours


def vessel_kisslinger_from_json(data, out_path, n_phi_slice=181, n_theta=500,
                                n_phi_sample=3600):
    """
    Slice a PillPipeSDF from loaded simsopt data and write a Kisslinger vessel file.

    The written contours are true intersections with planes of constant
    cylindrical toroidal angle phi = atan2(y, x).  This matters for the
    PillPipeSDF because its surface parameter phi_norm follows the stadium-like
    centreline and is not identical to cylindrical phi away from the symmetry
    planes.

    Parameters
    ----------
    data : list
        Loaded simsopt data (return value of simsopt._core.load).
    out_path : str
        Destination path for the generated .kisslinger file (R/Z in cm).
    n_phi_slice : int
        Number of toroidal slices written, spanning 0° to 90° (default 181 → 0.5° steps).
    n_theta : int
        Poloidal points per slice (default 500, matches standard vessel files).
    n_phi_sample : int
        Dense phi sampling used to triangulate the PillPipeSDF surface before
        slicing (default 3600).
    """
    try:
        from star_lite_design.utils.pillpipevessel import PillPipeSDF
    except ImportError as exc:
        raise ImportError(
            'star_lite_design is not available — cannot extract vessel from JSON. '
            'Use --vessel <name> to specify a boundary file instead.'
        ) from exc

    # find first PillPipeSDF anywhere in the loaded object tree
    sdf = None

    def _find(obj):
        nonlocal sdf
        if sdf is not None:
            return
        if isinstance(obj, PillPipeSDF):
            sdf = obj
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _find(item)

    _find(data)

    if sdf is None:
        raise ValueError(
            'No PillPipeSDF found in the JSON. '
            'Use --vessel <name> to specify a vessel boundary file.'
        )

    target_degs = np.linspace(0.0, 90.0, n_phi_slice)
    contours = _cylindrical_phi_slices_from_sdf(
        sdf, target_degs, n_points=n_theta, n_phi_sample=n_phi_sample
    )

    out_abs  = os.path.abspath(out_path)
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)

    # write to a per-PID temp file then rename — atomic on Linux, prevents
    # concurrent array tasks from reading a partially-written file
    tmp_path = f'{out_abs}.tmp.{os.getpid()}'
    try:
        with open(tmp_path, 'w') as f:
            f.write('vessel_from_json\n')
            f.write(f'{n_phi_slice} {n_theta} 2 0.0 0.0\n')
            for tgt, rz in zip(target_degs, contours):
                R_cm = rz[:, 0] * 100.0
                Z_cm = rz[:, 1] * 100.0
                f.write(f'{tgt:.4f}\n')
                for r, z in zip(R_cm, Z_cm):
                    f.write(f'        {r:.10f} {z:.10f}\n')
        os.replace(tmp_path, out_abs)   # atomic on POSIX; last writer wins (identical content)
        print(f'  Vessel Kisslinger saved: {out_abs}')
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
