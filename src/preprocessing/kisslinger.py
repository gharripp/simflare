"""Convert vessel geometry to Kisslinger format (.kisslinger, R/Z in cm).

Kisslinger format:
  line 1:  name string
  line 2:  n_phi  n_pts  nfp  phi_offset_1  phi_offset_2
  then for each toroidal plane:
    line:   phi_deg
    n_pts lines: "  R_cm  Z_cm"

FLARE's is_closed() check requires the polygon to close (last point == first point),
which adds one extra point. Set close_polygon=True for heat_flux workflows.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd


def sdf_to_kisslinger(
    sdf,
    out_path: str | Path,
    n_phi: int = 64,
    n_pts: int = 256,
    grid_res: int = 400,
    close_polygon: bool = False,
) -> Path:
    """Write a Kisslinger vessel file from any vessel SDF (R/Z in cm).

    Idempotent — skips generation if the file already exists.

    Parameters
    ----------
    sdf:
        Any vessel SDF object (PillPipeSDF, RennaissanceSDF, TorusSDF,
        VariableOrigamiTorusSDF).
    out_path:
        Destination path for the .kisslinger file.
    n_phi:
        Number of toroidal planes written, spanning one full field period.
    n_pts:
        Poloidal points per plane (n_pts+1 if close_polygon=True).
    grid_res:
        Resolution of the R-Z grid used for marching-squares contouring.
    close_polygon:
        If True, append the first point at the end of each plane (required by
        FLARE's is_closed() check in heat_flux workflows).
    """
    from .vessel import sdf_bounds
    import matplotlib as mpl

    out_path = Path(out_path)
    if out_path.exists():
        print(f'  Using cached Kisslinger vessel: {out_path.name}')
        return out_path

    cls = type(sdf).__name__
    R_min, R_max, Z_max, nfp_v = sdf_bounds(sdf)
    phi_deg_range = 360.0 / nfp_v
    phi_vals = np.linspace(0, phi_deg_range, n_phi, endpoint=False)

    npts_written = n_pts + 1 if close_polygon else n_pts
    print(f'  Generating Kisslinger from {cls}  '
          f'({n_phi} planes × {npts_written} pts, nfp={nfp_v}) ...')

    R_g = np.linspace(R_min, R_max, grid_res).astype(np.float32)
    Z_g = np.linspace(-Z_max, Z_max, grid_res).astype(np.float32)
    RR, ZZ = np.meshgrid(R_g, Z_g)
    fig_c = mpl.figure.Figure()
    ax_c  = fig_c.add_subplot(111)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f'{out_path}.tmp.{os.getpid()}')
    try:
        with open(tmp, 'w') as fh:
            fh.write(f'vessel_from_json\n{n_phi} {npts_written} {nfp_v} 0.0 0.0\n')
            for phi_dv in phi_vals:
                phi_rv = np.radians(phi_dv)
                XX = (RR * np.cos(phi_rv)).astype(np.float32)
                YY = (RR * np.sin(phi_rv)).astype(np.float32)
                sdf_v = sdf.eval(XX, YY, ZZ)
                ax_c.cla()
                cs   = ax_c.contour(R_g, Z_g, sdf_v, levels=[0.0])
                segs = cs.allsegs[0]
                if not segs:
                    raise RuntimeError(f'{cls}: no contour at phi={phi_dv:.2f}°')
                seg = max(segs, key=len)
                dl    = np.hypot(np.diff(seg[:, 0]), np.diff(seg[:, 1]))
                arc   = np.concatenate([[0], np.cumsum(dl)])
                arc_u = np.linspace(0, arc[-1], n_pts)
                R_pts = np.interp(arc_u, arc, seg[:, 0]) * 100   # m → cm
                Z_pts = np.interp(arc_u, arc, seg[:, 1]) * 100
                if close_polygon:
                    R_pts = np.append(R_pts, R_pts[0])
                    Z_pts = np.append(Z_pts, Z_pts[0])
                fh.write(f'{phi_dv:.3f}\n')
                fh.write('\n'.join(f'  {rv:.10f} {zv:.10f}'
                                   for rv, zv in zip(R_pts, Z_pts)) + '\n')
        tmp.replace(out_path)
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise

    print(f'    Saved: {out_path.name}')
    return out_path


def pillpipe_to_kisslinger(
    sdf,
    out_path: str | Path,
    n_phi_slice: int = 181,
    n_theta: int = 500,
    n_phi_sample: int = 3600,
) -> Path:
    """Write a Kisslinger file from a PillPipeSDF using true cylindrical-phi slicing.

    Unlike sdf_to_kisslinger (which uses marching-squares on a grid), this
    slices the triangulated PillPipeSDF surface directly at constant cylindrical
    phi = atan2(y,x). Required when the vessel's surface-parameter phi differs
    from the cylindrical phi (which is the case for PillPipeSDF away from the
    symmetry planes).

    Delegates to vessel_kisslinger_from_json in scripts/vessel_utils.py.
    Idempotent — skips generation if the file already exists.
    """
    out_path = Path(out_path)
    if out_path.exists():
        print(f'  Using cached PillPipe Kisslinger: {out_path.name}')
        return out_path

    from scripts.vessel_utils import vessel_kisslinger_from_json

    # vessel_kisslinger_from_json expects the full loaded data list, but we
    # already have the sdf object.  Wrap it so the internal _find() locates it.
    vessel_kisslinger_from_json(
        data=[sdf],
        out_path=str(out_path),
        n_phi_slice=n_phi_slice,
        n_theta=n_theta,
        n_phi_sample=n_phi_sample,
    )
    return out_path


def csv_to_kisslinger(
    csv_path: str | Path,
    out_path: str | Path,
    close_polygon: bool = False,
) -> tuple[Path, str]:
    """Convert a big_torus-style CSV vessel to Kisslinger format.

    Expected CSV columns: Phi_Deg, Point_Index, R_mm, Z_mm.
    Returns (out_path, 'cm').  Idempotent.
    """
    csv_path = Path(csv_path)
    out_path = Path(out_path)

    if out_path.exists():
        print(f'  Using cached CSV→Kisslinger vessel: {out_path.name}')
        return out_path, 'cm'

    with open(csv_path) as fh:
        first = fh.readline()
    if ',' not in first:
        return csv_path, 'cm'   # already Kisslinger

    print(f'  Converting CSV vessel → Kisslinger: {out_path.name} ...')
    df        = pd.read_csv(csv_path)
    phi_vals  = sorted(df['Phi_Deg'].unique())
    n_phi     = len(phi_vals)
    n_pts     = int(df.groupby('Phi_Deg').size().iloc[0])
    nfp_v     = round(360.0 / phi_vals[-1]) if phi_vals[-1] > 0 else 1
    npts_out  = n_pts + 1 if close_polygon else n_pts
    name      = csv_path.stem
    df_s      = df.sort_values(['Phi_Deg', 'Point_Index'])
    r_cm      = df_s['R_mm'].values / 10.0
    z_cm      = df_s['Z_mm'].values / 10.0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as fh:
        fh.write(f'{name}\n{n_phi} {npts_out} {nfp_v} 0.0 0.0\n')
        for i, phi in enumerate(phi_vals):
            fh.write(f'{phi:.3f}\n')
            sl  = slice(i * n_pts, (i + 1) * n_pts)
            r_s = r_cm[sl]
            z_s = z_cm[sl]
            if close_polygon:
                r_s = np.append(r_s, r_s[0])
                z_s = np.append(z_s, z_s[0])
            fh.write('\n'.join(f'  {r:.10f} {z:.10f}'
                               for r, z in zip(r_s, z_s)) + '\n')

    print(f'    Done ({n_phi} planes × {npts_out} pts, nfp={nfp_v})')
    return out_path, 'cm'
