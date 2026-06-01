"""Trace individual magnetic field lines in 3D for the flare_analysis workflow.

Thin wrapper around ``flare.analysis.Fieldline.trace`` (the ODE field-line
integrator described in the FLARE tutorial).  Each trace returns Cartesian node
coordinates suitable for a 3D line plot.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FieldlineTrace:
    """One traced field line in Cartesian coordinates."""
    label: str
    x: np.ndarray        # (3, N) Cartesian X, Y, Z [m]
    s: np.ndarray        # (N,) arc length [m]
    bounded: bool        # True if the field line terminated on the boundary
    R0: float
    Z0: float
    phi0_deg: float


def trace_fieldlines(
    launch_points: list[tuple[float, float, float]],
    n_turns: float,
    nfp: int,
    steps_per_deg: float = 1.0,
    both_directions: bool = True,
    stop_at_boundary: bool = True,
) -> list[FieldlineTrace]:
    """Trace field lines from each ``(R, Z, phi_deg)`` launch point.

    Parameters
    ----------
    launch_points:
        Cylindrical launch points ``(R [m], Z [m], phi [deg])``.
    n_turns:
        Number of full toroidal turns (360°) to trace per direction.
    nfp:
        Field periods (used only for labelling).
    steps_per_deg:
        Integration steps per toroidal degree (``ds`` = 1/steps_per_deg deg).
    both_directions:
        Trace forward (+1) and backward (-1); otherwise forward only.
    stop_at_boundary:
        Terminate a field line when it intersects the wall.

    Returns a flat list of `FieldlineTrace` (one per launch point × direction).
    """
    from flare.analysis import Fieldline

    ds = np.radians(1.0 / steps_per_deg)         # step size [rad]
    nsteps = int(round(n_turns * 360.0 * steps_per_deg))
    directions = [1, -1] if both_directions else [1]

    traces: list[FieldlineTrace] = []
    for (R0, Z0, phi0) in launch_points:
        for idir in directions:
            f = Fieldline.trace((R0, Z0, phi0), idir, ds, nsteps,
                                stop_at_boundary=stop_at_boundary,
                                coordinates='cartesian', angular_units='deg')
            tag = 'fwd' if idir > 0 else 'bwd'
            traces.append(FieldlineTrace(
                label=f'R={R0:.3f} {tag}', x=np.copy(f.x), s=np.copy(f.s),
                bounded=bool(f.bounded), R0=R0, Z0=Z0, phi0_deg=phi0))
            print(f'  traced R={R0:.3f} m {tag}: {f.x.shape[1]} nodes, '
                  f'len={f.s[-1]:.2f} m, hit_wall={bool(f.bounded)}')
    return traces
