"""Generate a Kisslinger vessel file from a PillPipeSDF embedded in a simsopt JSON."""
import os
import numpy as np


def vessel_kisslinger_from_json(data, out_path, n_phi_slice=181, n_theta=500,
                                n_phi_sample=3600):
    """
    Sample a PillPipeSDF from loaded simsopt data and write a Kisslinger vessel file.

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
        Dense phi sampling used to map phi_norm → toroidal angle (default 3600).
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

    # sample the full surface: phi_norm in [0,1), theta_norm in [0,1)
    phi_norm_dense = np.linspace(0, 1, n_phi_sample, endpoint=False)
    theta_norm     = np.linspace(0, 1, n_theta, endpoint=False)

    print('  Sampling PillPipeSDF surface ...', end='', flush=True)
    gamma = sdf.gamma(phi_norm_dense, theta_norm)[0]  # XYZ; returns (XYZ, T, B, N)
    print(' done')

    # toroidal angle at each phi_norm = atan2(mean-Y, mean-X), wrapped to [0°, 360°)
    phi_torus_deg = np.degrees(
        np.arctan2(gamma[:, :, 1].mean(axis=1), gamma[:, :, 0].mean(axis=1))
    ) % 360.0

    target_degs = np.linspace(0.0, 90.0, n_phi_slice)

    out_abs  = os.path.abspath(out_path)
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)

    # write to a per-PID temp file then rename — atomic on Linux, prevents
    # concurrent array tasks from reading a partially-written file
    tmp_path = f'{out_abs}.tmp.{os.getpid()}'
    try:
        with open(tmp_path, 'w') as f:
            f.write('vessel_from_json\n')
            f.write(f'{n_phi_slice} {n_theta} 2 0.0 0.0\n')
            for tgt in target_degs:
                diffs = np.abs(phi_torus_deg - tgt)
                diffs = np.minimum(diffs, 360.0 - diffs)
                idx   = int(np.argmin(diffs))
                cross = gamma[idx]                        # (n_theta, 3) metres
                R_cm  = np.sqrt(cross[:, 0]**2 + cross[:, 1]**2) * 100.0
                Z_cm  = cross[:, 2] * 100.0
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
