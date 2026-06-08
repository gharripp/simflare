"""
HINT-derived flux-surface contours for the structured EMC3-EIRENE mesh.

For chaotic / finite-β configurations the LCFS-scaling contour source
(:func:`preprocessing.guiding_contours.nested_lcfs_contours`) is too crude: nested
homothetic copies of the LCFS are not real flux surfaces.  HINT3D
(``ext/hint``: ``mkvac → mkflx/mklim → hint → hmag``) computes a proper 3-D MHD
equilibrium and HMAG produces Poincaré sections (``*.plot``) from which we can extract
ordered flux-surface contours at the mesh base plane — and a true magnetic axis
(O-point) for the core-domain tracer.

STATUS — NOT YET VALIDATED (cluster milestone).
-----------------------------------------------
This module is a *documented scaffold*.  Driving HINT for a star_lite design requires
inputs and tuning that have not been validated here:
  * HINT runs MPI and is fragile (see ``ext/hint/SESSION_LOG.md`` — ~7 vendored bug
    fixes, axis-search caveats, pmax=0 pitfalls).  Never run it on the login node.
  * The only surviving worked example is LHD (``/data/common/georg.harrer/HINT/run_LHD``,
    a Fortran-binary mgrid, very different parameters).  The ``run_designA_eq1`` notes in
    SESSION_LOG no longer have an on-disk run dir.
  * The mkvac/mklim namelists and the HMAG ``.plot`` column layout must be confirmed
    against a real run before the extractor (:func:`read_hmag_plot` in
    :mod:`preprocessing.guiding_contours`) can be trusted.

First integration milestone: produce HMAG Poincaré ``.plot`` files for
``designA_after_scaled`` from the EMC3-EIRENE mgrid, then wire :func:`hint_flux_surfaces`
to read them.  Until then, ``setup.py --contours hint`` raises a helpful error and the
default ``--contours lcfs_nested`` path is fully working.

References: ``ext/hint/README.md``, ``ext/hint/manual.txt``, ``ext/hint/SESSION_LOG.md``,
the LHD ``lhd_smoke.input`` / ``batchjob.pirate``, and the FLARE tutorial (guiding
contours, "Step 2: 2D base mesh (stellarators)").
"""

from __future__ import annotations

import os
from typing import Sequence

import numpy as np

__all__ = ["HINT_BIN_DIR", "hint_input_namelist", "hint_flux_surfaces",
           "hint_vessel_dat", "hint_lcfs_contour"]

# HINT executables (built by `bash ext/hint/build.sh`; rpath baked in).
HINT_BIN_DIR = "/data/common/raffael.wendlinger/simflare/ext/hint/bin"


def hint_vessel_dat(out_path, *, sdf=None, kisslinger=None, nfp: int,
                    nu: int = 500, nv: int = 91, n_phi_sample: int = 3600):
    """Write a HINT 3-D vessel ``.dat`` (read by MKLIM) and return (path, bounds).

    The format MKLIM expects is::

        nfp  nu  nv
        R Z          (nv*nu lines, metres, slice-by-slice over one field period)

    Slices are taken at true constant cylindrical phi over ``[0, 360/nfp)``.
    Provide **exactly one** source:

    * ``sdf``        — a vessel SDF embedded in a design (PillPipeSDF / TorusSDF /
      RennaissanceSDF / VariableOrigamiTorusSDF); sliced via
      :func:`preprocessing.vessel._cylindrical_phi_slices_from_sdf`.
    * ``kisslinger`` — a Kisslinger boundary file (R/Z in cm, e.g.
      ``data/boundries/<name>_vessel.kisslinger``); sampled via
      :func:`preprocessing.kisslinger.rzslice_symmetric`.

    All geometry/slicing reuses the shared helpers in ``preprocessing.vessel`` and
    ``preprocessing.kisslinger`` — this function only adds the HINT file format.
    """
    from pathlib import Path

    if (sdf is None) == (kisslinger is None):
        raise ValueError("hint_vessel_dat: pass exactly one of sdf= or kisslinger=")

    period_deg = 360.0 / nfp
    target_deg = np.linspace(0.0, period_deg, nv, endpoint=False)

    if sdf is not None:
        from .vessel import _cylindrical_phi_slices_from_sdf
        contours = _cylindrical_phi_slices_from_sdf(sdf, target_deg, nu, n_phi_sample)
    else:
        from .kisslinger import load_kisslinger, rzslice_symmetric
        from .vessel import _resample_closed_rz
        vessel = load_kisslinger(str(kisslinger), units="cm")
        contours = [_resample_closed_rz(rzslice_symmetric(vessel, float(d), units="m"), nu)
                    for d in target_deg]

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        f.write(f"  {nfp}  {nu}  {nv}\n")
        for rz in contours:
            for r, z in rz:
                f.write(f"  {r:.16e}  {z:.16e}\n")

    rr = np.vstack(contours)
    bounds = (float(rr[:, 0].min()), float(rr[:, 0].max()),
              float(rr[:, 1].min()), float(rr[:, 1].max()))
    return out_path, bounds


def hint_input_namelist(*, vac_file: str, flx_file: str, limiter_file: str,
                        mag_file: str, nr: int, nz: int, ntor: int,
                        rminb: float, rmaxb: float, zminb: float, zmaxb: float,
                        mtor: int, beta: float = 0.0, bt0: float = 0.0875,
                        rstart: float = 0.5, zstart: float = 0.0,
                        iprocs: int = 1, jprocs: int = 1, kprocs: int = 4
                        ) -> str:
    """Build a HINT ``hint.exe`` stdin namelist (modeled on LHD ``lhd_smoke.input``).

    Grid box ``[rminb,rmaxb]×[zminb,zmaxb]`` is in metres; ``mtor`` is the toroidal field
    period (= nfp).  MPI rank count must equal ``iprocs*jprocs*kprocs``.  For a vacuum-only
    field use ``beta=0``.  This is a template — values still need tuning for star_lite.
    """
    return (
        "&mpi_inp1\n"
        f" iprocs = {iprocs},\n jprocs = {jprocs},\n kprocs = {kprocs},\n&end\n"
        "&nlinp1\n lfile = .true.,\n run_mode = 'initial',\n"
        " flx_type = 'file',\n lresetp = .true.,\n p_type = 'parabolic',\n&end\n"
        "&nlinp2\n"
        f" beta = {beta},\n bt0 = {bt0},\n am0 = 0.01, 1.00, 1.00,\n"
        " nstep = 2,\n npchg = 1,\n nsave = 1,\n npset = 20,\n&end\n"
        "&nlinp3\n"
        f" nr = {nr},\n nz = {nz},\n ntor = {ntor},\n"
        f" rminb = {rminb},\n rmaxb = {rmaxb},\n zminb = {zminb},\n zmaxb = {zmaxb},\n"
        f" mtor = {mtor},\n&end\n"
        "&nlinp4\n"
        f" rstart = {rstart},\n zstart = {zstart},\n&end\n"
        "&nlinp5\n&end\n"
        "&stepa_inp1\n h_in = 1.0E-02,\n lc_in = 1.0E+01,\n&end\n"
        "&stepb_inp1\n lhistoryb = .true.,\n nstepb = 1000,\n nrefb = 1000,\n"
        " nsmoothb = 1,\n nenergyb = 100,\n dt_b = 1.0E-03,\n eta0 = 1.0E-03,\n"
        " nu1 = 1.0E-08,\n kappa_divb = 1.0E-08,\n&end\n"
        "&fopen_stepb\n historyb_file = 'hint.historyb',\n&end\n"
        "&fopen\n file_type = 'hdf5',\n"
        f" vac_file = '{vac_file}',\n flx_file = '{flx_file}',\n"
        f" limiter_file = '{limiter_file}',\n mag_file = '{mag_file}',\n&end\n"
    )


def hint_lcfs_contour(flx_nc_path: str, phi_deg: float,
                      n_resample: int = 256
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Extract the LCFS (psi_N = 1) contour at *phi_deg* from a HINT ``flx_*.nc`` file.

    HINT's ``flx_*.nc`` contains ``norm_s`` (normalised toroidal flux, psi_N) on a 3-D
    Cartesian (R, Z, phi) grid.  The psi_N = 1 level set at the requested phi plane is
    the free-boundary equilibrium LCFS — a good proxy for the topological LCFS while
    Andrew's manifold-tracing code is not yet available.

    Returns ``(R_m, Z_m)`` — arclength-resampled, closed contour in **metres** with the
    first point repeated at the end (``is_closed`` = True for FLARE's ``loadtxt_curve``).

    Parameters
    ----------
    flx_nc_path : path to ``flx_<tag>.nc`` from a completed HINT run.
    phi_deg     : toroidal angle [deg] at which to extract the contour; the nearest
                  available phi plane in the NetCDF is used.
    n_resample  : number of arclength-equal points in the returned contour (default 256).

    Raises
    ------
    RuntimeError  if no closed psi_N=1 contour is found (equilibrium not converged,
                  wrong phi, or domain too small).
    """
    import netCDF4
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.figure

    with netCDF4.Dataset(flx_nc_path, 'r') as nc:
        norm_s = np.array(nc['norm_s'][:])           # (ntor, nR, nZ)
        rminb  = float(nc.rminb)
        rmaxb  = float(nc.rmaxb)
        zminb  = float(nc.zminb)
        zmaxb  = float(nc.zmaxb)
        ntor, nR, nZ = norm_s.shape

    R_1d = np.linspace(rminb, rmaxb, nR)
    Z_1d = np.linspace(zminb, zmaxb, nZ)

    # HINT stores one full field period; phi_deg is in [0, 360/nfp).
    period = 360.0 / max(1, round(360.0 / (phi_deg + 1e-6))) if phi_deg > 0 else 360.0
    phi_planes = np.linspace(0.0, period, ntor, endpoint=False)
    phi_idx = int(np.argmin(np.abs(phi_planes - phi_deg)))

    psi_slice = norm_s[phi_idx, :, :]               # (nR, nZ)

    # Extract psi_N=1 contour with matplotlib (no display needed).
    fig = matplotlib.figure.Figure()
    ax  = fig.add_subplot(111)
    cs  = ax.contour(R_1d, Z_1d, psi_slice.T, levels=[1.0])
    segs = cs.allsegs[0] if cs.allsegs else []

    if not segs:
        raise RuntimeError(
            f'hint_lcfs_contour: no psi_N=1 contour found in {flx_nc_path} '
            f'at phi={phi_deg:.1f}° (phi_idx={phi_idx}).  '
            'Check that the HINT run converged and that phi_deg is inside the domain.')

    seg = max(segs, key=len)                         # largest contour = LCFS
    R_raw, Z_raw = seg[:, 0], seg[:, 1]

    # Resample evenly in arclength and close the contour.
    from .guiding_contours import order_contour
    R_out, Z_out = order_contour(R_raw, Z_raw, n_resample=n_resample, ordered=True)
    return R_out, Z_out


def hint_flux_surfaces(mgrid_file: str, vessel_file: str, nfp: int,
                       base_phi_deg: float, fractions: Sequence[float],
                       work_dir: str, *, beta: float = 0.0
                       ) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return ordered closed flux-surface contours (metres) at *base_phi_deg* from HINT.

    Intended pipeline (see module docstring — NOT yet validated):
      1. ``mkvac.exe`` on *mgrid_file* → ``*.vac.h5``;
      2. ``mklim.exe`` on *vessel_file* → ``*.limiter.h5`` (and flux via mkflx or
         ``flx_type='calc'``);
      3. ``hint.exe < input`` (MPI, via SLURM) → ``*.mag.h5``;
      4. ``hmag.exe`` → Poincaré ``*.plot`` at the base plane;
      5. read with :func:`preprocessing.guiding_contours.read_hmag_plot`, pick the
         surfaces nearest *fractions* of the minor radius, order each via
         :func:`preprocessing.guiding_contours.order_contour`.
    """
    raise NotImplementedError(
        "HINT-derived contours are not validated yet (cluster milestone). "
        "Run HINT (ext/hint, MPI via SLURM) to produce HMAG Poincaré .plot files for "
        "this design, confirm the .plot column layout, then implement the extraction "
        "here. Use --contours lcfs_nested in the meantime. "
        "See preprocessing/hint_flux.py and ext/hint/SESSION_LOG.md."
    )
