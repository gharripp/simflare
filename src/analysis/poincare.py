"""Wrap FLARE Poincaré-map generation for the flare_analysis workflow.

A single ``poincare_map_Rlinspace`` call records Poincaré sections at several
toroidal angles from one set of field-line traces (recording is cheap; tracing
dominates), so we get the whole grid from one trace.

We restrict the sections to the **fundamental half field period**, 0 → 180/nfp
degrees (90° for nfp=2): with toroidal symmetry *and* stellarator symmetry
(φ→−φ, Z→−Z) everything beyond the half-period is a mirror image — exactly the
0–90° range the ``connection_length`` 3×3 grid uses.

``nsym`` MUST equal the field's toroidal symmetry (nfp): the task folds punctures
using a rotational symmetry, and stellarator symmetry is a *reflection*, not a
2·nfp-fold rotation — so we cannot fake a finer nsym.  Instead we ask FLARE for
``2·(n_plot−1)`` sections (spacing ``= (180/nfp)/(n_plot−1)``) and keep the first
``n_plot`` files, which span 0 → 180/nfp inclusive.  The model must be initialised
with a magnetic axis (``equi3d_autoconf``).
"""

from __future__ import annotations

import os
from pathlib import Path


def generate_poincare_sections(
    R_start: float,
    R_end: float,
    nR: int,
    nfp: int,
    n_plot: int,
    z0: float = 0.0,
    phi0_deg: float = 0.0,
    npoints: int = 1500,
    bounded: bool = False,
    output: str | Path = 'poincare_maps.dat',
) -> tuple[list[str], list[float]]:
    """Trace ``nR`` field lines and record ``n_plot`` sections over 0→180/nfp°.

    Parameters
    ----------
    R_start, R_end, nR:
        Equidistant launch major radii [m] at ``z0`` / ``phi0_deg``.
    nfp:
        Field-line / Poincaré toroidal symmetry (``nsym``).
    n_plot:
        Number of sections (subplots) spanning the half field period inclusive.
    npoints:
        Max punctures per field line.
    bounded:
        If False (default), tracing continues through the boundary.

    Returns ``(files, section_phis_deg)`` — the per-section ``poincare_maps_<k>.dat``
    files kept (index-aligned with the toroidal angles), redundant mirror
    sections beyond the half-period removed.
    """
    from flare import tasks

    output = Path(output)
    stem = str(output.with_suffix(''))          # FLARE appends _<k>.dat per section
    # FLARE writes the per-section files via an internal write into a
    # character(len=120) buffer (poincare_map_grid.f90 ~L133); a deep absolute
    # run-dir path + "_<k>.dat" overflows it with a Fortran "End of record"
    # crash.  FLARE runs cwd-relative (setup_flare_model chdir's into the run
    # dir), so hand it the shortest equivalent path (relative to cwd) while we
    # keep absolute names for our own bookkeeping below.
    flare_output = min(str(output), os.path.relpath(str(output)), key=len)

    half_period = 180.0 / nfp                    # stellarator-symmetric domain
    if n_plot <= 1:
        nsections_call = 1
        section_phis = [phi0_deg]
    else:
        # spacing = (360/nfp)/nsections_call must equal half_period/(n_plot-1)
        nsections_call = 2 * (n_plot - 1)
        step = half_period / (n_plot - 1)
        section_phis = [phi0_deg + k * step for k in range(n_plot)]

    print(f'  Poincaré: {nR} field lines R∈[{R_start:.3f}, {R_end:.3f}] m, '
          f'nsym={nfp}, {npoints} punctures, sections 0→{half_period:.1f}° '
          f'({n_plot} kept of {nsections_call}, bounded={bounded}) ...')
    tasks.poincare_map_Rlinspace(
        R_start, R_end, nR,
        z0=z0, phi0=phi0_deg,
        nsym=nfp, phi_section=phi0_deg,
        npoints=npoints, nsections=nsections_call, bounded=bounded,
        output=flare_output)

    # keep the first n_plot section files (0→180/nfp); drop redundant mirrors
    kept: list[str] = []
    for k in range(nsections_call):
        f = f'{stem}_{k}.dat'
        if k < n_plot:
            kept.append(f)
        elif os.path.isfile(f):
            os.remove(f)
    print(f'  → {len(kept)} section files: {os.path.basename(stem)}_0..{n_plot - 1}.dat')
    return kept, section_phis
