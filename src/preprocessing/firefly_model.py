"""Shared FIREFLY model setup for the firefly_analysis workflow.

This is the FIREFLY analogue of `flare_model.py`.  Where `flare_model` initialises
a FLARE field-line-tracing model from an mgrid, this module additionally builds the
*unstructured flux-tube magnetic mesh* (`mmesh.nc`) and PFC geometry (`pfc.nc`) that
FIREFLY's tasks (connection_length, strike_point_density, heat_load_proxy) reconstruct
field lines from.

The mesh is generated the way the FIREFLY documentation shows — a real ``mmesh.ctr``
driven by the ``flare mgen`` CLI — rather than an inline namelist.  Since our magnetic
field comes from a simsopt-derived ``mgrid.nc`` (not a FLARE-database model like
``HSX/qhs``), we assemble a *local* FLARE model directory holding ``.bfield`` /
``.boundary`` / ``.equi3d`` config files (exactly the layout of
``ext/flare/examples/database/W7-X/sdc/mgrid/``) and point ``mmesh.ctr`` at it with an
absolute path.  ``flare.model.path`` accepts absolute/local model directories, so no
database entry is required.

Typical use::

    from preprocessing.firefly_model import setup_firefly_model
    fm = setup_firefly_model(json_path, vessel='json', work_dir=outdir, data_dir=DATA_DIR)
    fm.init_workspace()                     # firefly.geometry.init_workspace + set_pfc
    firefly.tasks.connection_length('grid.dat')

Pipeline steps (mirrors `flare_model.setup_flare_model`, plus mesh build):

  1. load a simsopt design JSON   → BiotSavart field + LCFS surface,
  2. resolve a Kisslinger vessel  (named file or extracted from the design SDF),
  3. generate (or reuse) an mgrid NetCDF from the BiotSavart field,
  4. write the magnetic-axis file (LCFS-centroid proxy),
  5. derive the flux-tube inner boundary p1/p2 (LCFS outboard midplane + SOL offsets),
  6. write the local FLARE model dir + ``mmesh.ctr`` and run ``flare mgen``,
  7. build ``pfc.nc`` from the vessel.

Heavy steps are tag-cached: an unchanged parameter set reuses ``mmesh.nc``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from .simsopt_io import DesignData, extract_lcfs_highres, load_design
from .flare_model import (
    generate_or_load_mgrid,
    resolve_vessel_file,
)

try:
    from simsopt.field import compute_fieldlines, ToroidalTransitStoppingCriterion
except ImportError:
    compute_fieldlines = None
    ToroidalTransitStoppingCriterion = None

# mesh-generator subtasks understood by ``flare mgen`` (order matters — it maps to
# a boolean mask).  We run inner_boundary + flux_tubes and skip base_mesh, whose
# assert_equi2d step crashes on 3D mgrid equilibria (see firefly_heat_flux.py).
MGEN_TASKS = ('inner_boundary', 'base_mesh', 'flux_tubes',
              'n0_domain', 'plates', 'reservoirs')
DEFAULT_MGEN_TASKS = ('inner_boundary', 'flux_tubes')


# ──────────────────────────────────────────────────────────────────────────────
# inner boundary (flux-tube starting contour)
# ──────────────────────────────────────────────────────────────────────────────
def inner_boundary_points(
    surf,
    phi_ref_deg: float = 0.0,
    inner_offset: float = 0.003,
    inner_delta: float = 0.003,
    n_phi: int = 128,
    n_theta: int = 256,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return ``(p1, p2)`` reference points for the flux-tube inner boundary.

    Each point is ``(R, Z, phi_deg)``, anchored on the **JSON LCFS** (a guaranteed-good
    closed flux surface) at the outboard midplane for *phi_ref_deg*.  We place them just
    *inside* the LCFS so ``flare mgen`` traces good closed surfaces (plenty of Poincaré
    punctures for the B-spline fit) and then grows flux-tube layers *outward* through the
    LCFS into the SOL until the first wall is filled.

      p1 = R_out − inner_offset                 (1st / outer inner-boundary surface)
      p2 = R_out − inner_offset − inner_delta    (2nd surface, slightly further in)

    where ``R_out`` is the LCFS outboard-midplane major radius.  Placing the boundary in
    the SOL instead (positive offset) is fragile: for stochastic / short-Lc edges (e.g.
    jellyfish near φ≈90°) the trace yields "too few points in Poincare map".  Use a
    negative *inner_offset* to push the boundary outward (into the SOL) when desired.
    """
    gamma = extract_lcfs_highres(surf, n_phi=n_phi, n_theta=n_theta)
    if gamma is None:
        raise RuntimeError('could not extract LCFS for inner-boundary points')

    phis_deg = np.linspace(0, 360, n_phi, endpoint=False)
    idx = int(np.argmin(np.abs(phis_deg - (phi_ref_deg % 360.0))))
    g = gamma[idx]
    R = np.hypot(g[:, 0], g[:, 1])
    Z = g[:, 2]

    # outboard midplane: large R, small |Z|
    score = R - 5.0 * np.abs(Z)
    j = int(np.argmax(score))
    R_out, Z_out = float(R[j]), float(Z[j])

    p1 = (R_out - inner_offset, Z_out, float(phi_ref_deg))                 # 1st (outer)
    p2 = (R_out - inner_offset - inner_delta, Z_out, float(phi_ref_deg))   # 2nd (inner)
    return p1, p2


def poincare_inner_boundary(
    bs,
    surf,
    phi_ref_deg: float = 0.0,
    inner_frac: float = 0.90,
    inner_gap_frac: float = 0.03,
    n_seeds: int = 16,
    n_transits: int = 50,
    min_return_frac: float = 0.4,
    axis_xyz: tuple[float, float, float] | None = None,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Probe the actual magnetic field to locate a physically robust inner boundary.

    Instead of placing the inner boundary at a fixed offset from the optimization
    surface, seed field lines at multiple radii and trace them to find the outermost
    seed that produces a closed orbit (sufficient Poincaré punctures at phi_ref).
    This detects the true LCFS and avoids stochastic regions or non-convex surfaces.

    Args:
        bs: simsopt BiotSavart field
        surf: simsopt Boozer surface (used only for outer reference R and axis fallback)
        phi_ref_deg: reference toroidal angle [degrees] at which to seed and count punctures
        inner_frac: p1 placed at this fraction of axis→traced_LCFS distance (default 0.90)
        inner_gap_frac: p2 placed at (inner_frac - inner_gap_frac) fraction (default 0.03)
        n_seeds: number of radial seed points to trace (default 16)
        n_transits: number of toroidal transits per seed (default 50)
        min_return_frac: seed is "closed" if it returns ≥ this × n_transits times (default 0.4)
        axis_xyz: optional (X, Y, Z) on magnetic axis; if None, inferred from optimization surface

    Returns:
        (p1, p2) tuples (R, Z, phi) for the inner boundary reference points.
        The points are anchored at Z=0 (outboard midplane) and phi_ref_deg.

    Raises:
        RuntimeError: if the probe fails (no closed surfaces found, or imports unavailable).
    """
    if compute_fieldlines is None:
        raise RuntimeError(
            'compute_fieldlines not available: check simsopt installation. '
            'Fallback to inner_boundary_points() with explicit --p1 / --p2 args.')

    gamma = extract_lcfs_highres(surf, n_phi=128, n_theta=256)
    if gamma is None:
        raise RuntimeError('could not extract optimization surface for probe')

    phis_deg = np.linspace(0, 360, 128, endpoint=False)
    idx = int(np.argmin(np.abs(phis_deg - (phi_ref_deg % 360.0))))
    g = gamma[idx]
    R_opt = np.hypot(g[:, 0], g[:, 1])
    Z_opt = g[:, 2]

    score = R_opt - 5.0 * np.abs(Z_opt)
    j_out = int(np.argmax(score))
    R_opt_out = float(R_opt[j_out])

    if axis_xyz is not None:
        R_axis = float(np.hypot(axis_xyz[0], axis_xyz[1]))
        Z_axis = float(axis_xyz[2])
    else:
        R_axis = float(R_opt[j_out] - 0.15)
        Z_axis = 0.0

    s = np.linspace(0.4, 0.98, n_seeds)
    R0 = R_axis + s * (R_opt_out - R_axis)
    Z0 = Z_axis + s * (0.0 - Z_axis)

    phi_ref_rad = float(phi_ref_deg * np.pi / 180.0)
    min_punctures = max(1, int(np.ceil(min_return_frac * n_transits)))

    try:
        _, hits = compute_fieldlines(
            bs, R0, Z0, tmax=1e6, tol=1e-12,
            phis=[phi_ref_rad],
            stopping_criteria=[ToroidalTransitStoppingCriterion(n_transits, False)])
    except Exception as e:
        raise RuntimeError(f'Field-line tracing failed: {e}') from e

    closed_seeds = []
    for i, hit in enumerate(hits):
        if hit is not None and hit.shape[0] >= min_punctures:
            R_puncture = hit[:, 0]
            R_outboard_max = float(np.max(R_puncture[np.abs(hit[:, 1]) < 0.05]))
            closed_seeds.append((R0[i], R_outboard_max, hit.shape[0]))

    if not closed_seeds:
        raise RuntimeError(
            f'No closed-orbit seeds found. '
            f'Tried {n_seeds} seeds with {n_transits} transits each, '
            f'min_return_frac={min_return_frac}. '
            f'Retry with larger n_transits or smaller min_return_frac.')

    outermost_seed_R, lcfs_R, n_hits = closed_seeds[-1]
    print(f'  Poincaré probe found {len(closed_seeds)} closed seeds; '
          f'outermost at R={outermost_seed_R:.6f} m with {n_hits} punctures → LCFS R={lcfs_R:.6f} m')

    p1_R = R_axis + inner_frac * (lcfs_R - R_axis)
    p2_R = R_axis + (inner_frac - inner_gap_frac) * (lcfs_R - R_axis)

    p1 = (p1_R, 0.0, float(phi_ref_deg))
    p2 = (p2_R, 0.0, float(phi_ref_deg))

    print(f'    → p1={p1}  p2={p2}')
    return p1, p2


# ──────────────────────────────────────────────────────────────────────────────
# magnetic axis file (model dir's .equi3d)
# ──────────────────────────────────────────────────────────────────────────────
def write_magnetic_axis(
    surf,
    nfp: int,
    out_path: str | Path,
    n_phi: int = 64,
    n_theta_hi: int = 256,
) -> Path:
    """Write a magnetic-axis file (LCFS-centroid proxy) over one field period.

    FLARE needs a point inside the plasma to locate the first wall; without it the
    winding-number check fails for every boundary.  We use the LCFS centroid at each
    toroidal plane as an axis proxy (same approach as firefly_heat_flux.py).  Format
    is ``n_phi nfp`` then ``R Z phi`` lines — accepted both as ``model.init``'s axis3d
    argument and as a model dir's ``.equi3d`` file.
    """
    out_path = Path(out_path)
    gamma = extract_lcfs_highres(surf, n_phi=128, n_theta=n_theta_hi)
    if gamma is None:
        raise RuntimeError('could not extract LCFS for magnetic-axis file')
    phis_hi = np.linspace(0, 360, 128, endpoint=False)

    phi_ax = np.linspace(0, 360.0 / nfp, n_phi, endpoint=False)
    with open(out_path, 'w') as f:
        f.write(f'{n_phi} {nfp}\n')
        for phi_d in phi_ax:
            ia = int(np.argmin(np.abs(phis_hi - phi_d)))
            g = gamma[ia]
            R = float(np.mean(np.hypot(g[:, 0], g[:, 1])))
            Z = float(np.mean(g[:, 2]))
            f.write(f'{R:.6f}  {Z:.6f}  {phi_d:.4f}\n')
    return out_path


# ──────────────────────────────────────────────────────────────────────────────
# local FLARE model directory  (.bfield / .boundary / .equi3d)
# ──────────────────────────────────────────────────────────────────────────────
def write_flare_model_dir(
    model_dir: str | Path,
    mgrid_file: str | Path,
    vessel_file: str | Path,
    vessel_units: str,
    axis_file: str | Path,
    stellarator_symmetry: bool = True,
) -> Path:
    """Write a local FLARE model directory for ``flare mgen``.

    Emits ``.bfield`` (mgrid equilibrium), ``.boundary`` (Kisslinger first wall) and
    copies *axis_file* to ``.equi3d``.  All referenced paths are absolute, so the
    model dir is relocatable and ``flare mgen`` can be pointed at it via an absolute
    ``model:`` entry in ``mmesh.ctr``.
    """
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    mgrid_abs = os.path.abspath(str(mgrid_file))
    vessel_abs = os.path.abspath(str(vessel_file))

    with open(model_dir / '.bfield', 'w') as f:
        f.write('[equi3d_mgrid]\n')
        f.write(f'filename:   {mgrid_abs}\n')
        f.write('amplitudes: [1.0]\n')

    with open(model_dir / '.boundary', 'w') as f:
        f.write('[DEFAULT]\n')
        f.write(f'stellarator_symmetry: {bool(stellarator_symmetry)}\n')
        f.write(f'units:                {vessel_units}\n\n')
        f.write('[firstwall:torosurf]\n')
        f.write(f'filename:   {vessel_abs}\n')

    shutil.copy2(str(axis_file), str(model_dir / '.equi3d'))
    return model_dir


# ──────────────────────────────────────────────────────────────────────────────
# mmesh.ctr
# ──────────────────────────────────────────────────────────────────────────────
def write_mmesh_ctr(
    ctr_path: str | Path,
    model_dir: str | Path,
    nfp: int,
    stellsym: bool,
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    nt: int,
    np_mesh: int,
    delta_r: float,
    rinc: float = 0.0,
    divmax: float = 0.9,
    divavg: float = 0.9,
) -> Path:
    """Write an ``mmesh.ctr`` control file (the FIREFLY.pdf route).

    ``[FLARE] model:`` points at *model_dir* by absolute path; ``[mmesh_parameters]``
    carries the unstructured layout, symmetry, inner-boundary reference points p1/p2
    and the flux-tube resolution (nt poloidal, np toroidal, delta_r radial step).
    """
    ctr_path = Path(ctr_path)
    model_abs = os.path.abspath(str(model_dir))
    stell = 'True' if stellsym else 'False'
    with open(ctr_path, 'w') as f:
        f.write('[FLARE]\n')
        f.write(f'model: {model_abs}\n\n')
        f.write('[mmesh_parameters]\n')
        f.write('# simulation domain\n')
        f.write('layout:               "unstructured"\n')
        f.write(f'symmetry:             {nfp}\n')
        f.write(f'stellarator_symmetry: {stell}\n')
        f.write('pcoordinates:         "cylindrical"\n\n')
        f.write('# inner boundary (reference points R[m], Z[m], phi[deg])\n')
        f.write(f'p1 = {p1[0]:.6f}, {p1[1]:.6f}, {p1[2]:.4f}\n')
        f.write(f'p2 = {p2[0]:.6f}, {p2[1]:.6f}, {p2[2]:.4f}\n\n')
        f.write('# resolution\n')
        f.write(f'nt = {nt}\n')
        f.write(f'np = {np_mesh}\n')
        f.write(f'delta_r = {delta_r:.6f}\n')
        f.write(f'rinc = {rinc:.6f}\n')
        f.write(f'divmax = {divmax}\n')
        f.write(f'divavg = {divavg}\n')
    return ctr_path


# ──────────────────────────────────────────────────────────────────────────────
# run the mesh generator
# ──────────────────────────────────────────────────────────────────────────────
def run_mgen(
    ctr_path: str | Path,
    work_dir: str | Path,
    tasks: Sequence[str] = DEFAULT_MGEN_TASKS,
    nprocs: int | None = None,
) -> Path:
    """Invoke ``flare mgen`` and return the produced ``mmesh.nc`` path.

    Runs ``flare mgen -c <ctr> -t <tasks>`` from *work_dir* (FLARE writes its output
    relative to cwd).  Wall-terminating SOL tubes leave ``mmesh_error.nc`` instead of
    ``mmesh.nc`` — that is normal (see the FLARE mmesh patch in CLAUDE.local.md); we
    accept it and rename it to ``mmesh.nc``.

    NOTE: unstructured flux-tube mesh generation is **serial-only** in this FLARE build
    (``flare -n N mgen`` aborts with "parallelization of unstructured mesh generation
    not implemented yet").  *nprocs* is therefore ignored except to warn; the heavy
    field-line tracing should instead be given CPU threads (``OMP_NUM_THREADS``).
    """
    work_dir = Path(work_dir)
    ctr_path = Path(ctr_path)
    invalid = [t for t in tasks if t not in MGEN_TASKS]
    if invalid:
        raise ValueError(f'unknown mgen task(s): {invalid}; valid: {MGEN_TASKS}')

    if nprocs and nprocs > 1:
        print(f'  NOTE: nprocs={nprocs} ignored — unstructured mmesh generation is '
              f'serial-only; run with OMP_NUM_THREADS for thread parallelism.')

    # always serial: build the mesh on a single rank
    cmd = ['flare', 'mgen', '-c', os.path.abspath(str(ctr_path)), '-t', *tasks]

    print(f'  Running mesh generator: {" ".join(cmd)}  (cwd={work_dir})', flush=True)
    result = subprocess.run(cmd, cwd=str(work_dir))

    mmesh_nc = work_dir / 'mmesh.nc'
    mmesh_err = work_dir / 'mmesh_error.nc'
    if mmesh_nc.exists():
        return mmesh_nc
    if mmesh_err.exists():
        print('  mmesh_error.nc produced (wall-terminating tubes — normal); '
              'using it as mmesh.nc')
        shutil.copy2(str(mmesh_err), str(mmesh_nc))
        return mmesh_nc
    raise RuntimeError(
        f'flare mgen produced neither mmesh.nc nor mmesh_error.nc '
        f'(exit {result.returncode}); check the FLARE output above.')


# ──────────────────────────────────────────────────────────────────────────────
# PFC geometry
# ──────────────────────────────────────────────────────────────────────────────
def make_pfc(
    vessel_file: str | Path,
    vessel_units: str,
    out_path: str | Path,
) -> Path:
    """Write a FIREFLY PFC NetCDF (``pfc.nc``) wrapping the vessel as a first wall."""
    from moose.geometry import Hypersurf3d
    from moose.geometry.surfaces.torosurf import Torosurf

    out_path = Path(out_path)
    wall = Torosurf.loadtxt(str(vessel_file), units=vessel_units)
    Hypersurf3d({'wall': wall}).savenc(str(out_path))
    return out_path


# ──────────────────────────────────────────────────────────────────────────────
# model handle
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class FireflyModel:
    """Handle on a generated FIREFLY mesh + PFC and its source geometry."""
    design: DesignData
    nfp: int
    mgrid_file: Path | None
    vessel_file: Path
    vessel_units: str
    vessel_label: str
    mmesh_file: Path
    pfc_file: Path
    p1: tuple[float, float, float] | None
    p2: tuple[float, float, float] | None
    work_dir: Path
    _initialised: bool = field(default=False, repr=False)

    @property
    def surf(self):
        return self.design.surf

    @property
    def bs(self):
        return self.design.bs

    def init_workspace(self, seed: int = 0) -> None:
        """Initialise the FIREFLY workspace from ``mmesh.nc`` and load ``pfc.nc``.

        Call from *work_dir* (FIREFLY, like FLARE, reads cwd-relative files;
        ``setup_firefly_model`` already chdir's there).
        """
        from firefly import geometry as firefly_geometry

        firefly_geometry.init_workspace(str(self.mmesh_file.name), seed=seed)
        firefly_geometry.set_pfc(str(self.pfc_file.name))
        self._initialised = True


# ──────────────────────────────────────────────────────────────────────────────
# top-level setup
# ──────────────────────────────────────────────────────────────────────────────
def setup_firefly_model(
    json_path: str | Path,
    vessel: str,
    work_dir: str | Path,
    data_dir: str | Path,
    mgrid_dir: str | Path | None = None,
    nr: int = 128,
    nz: int = 128,
    nphi: int = 64,
    nt: int = 90,
    np_mesh: int = 180,
    delta_r: float = 0.005,
    rinc: float = 0.0,
    inner_offset: float = 0.003,
    inner_delta: float = 0.003,
    inner_frac: float = 0.90,
    inner_gap_frac: float = 0.03,
    phi_ref: float = 0.0,
    use_poincare_probe: bool = True,
    p1: tuple[float, float, float] | None = None,
    p2: tuple[float, float, float] | None = None,
    tasks: Sequence[str] = DEFAULT_MGEN_TASKS,
    nprocs: int | None = None,
) -> FireflyModel:
    """Full FIREFLY setup: design → vessel → mgrid → mmesh.nc + pfc.nc.

    Parameters mirror `flare_model.setup_flare_model` for the field/vessel/mgrid
    stage, plus the flux-tube mesh controls (nt/np_mesh/delta_r) and inner-boundary
    controls. Inner boundary can be derived via Poincaré probe (inner_frac/inner_gap_frac)
    or via absolute offset (inner_offset/inner_delta, for fallback compatibility).
    Explicit p1/p2 override both methods.  Returns a `FireflyModel` with cwd set to
    *work_dir*; the mesh is tag-cached and skipped when its parameters are unchanged.
    """
    json_path = Path(json_path)
    if not json_path.is_file():
        raise FileNotFoundError(f'design JSON not found: {json_path}')

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    mgrid_dir = Path(mgrid_dir) if mgrid_dir else work_dir
    mgrid_dir.mkdir(parents=True, exist_ok=True)

    print(f'Loading design: {json_path}')
    design = load_design(json_path)
    stellsym = bool(design.surf.stellsym)
    print(f'  nfp={design.nfp}  mpol={design.surf.mpol}  ntor={design.surf.ntor}'
          f'  stellsym={stellsym}'
          f'  vessel_sdf={type(design.vessel_sdf).__name__ if design.vessel_sdf else None}')

    vessel_file, vessel_units, vessel_label = resolve_vessel_file(
        design, vessel, data_dir, work_dir)
    print(f'  vessel: {vessel_label}  ({vessel_file})')

    mgrid_tag = f'mgrid_{vessel_label}_nr{nr}_nz{nz}_nphi{nphi}.nc'
    mgrid_file = generate_or_load_mgrid(
        design, vessel_file, vessel_units, mgrid_dir / mgrid_tag,
        nr=nr, nz=nz, nphi=nphi)

    # FLARE/FIREFLY write cwd-relative files
    os.chdir(work_dir)

    # inner boundary reference points
    if p1 is None or p2 is None:
        if use_poincare_probe:
            from .simsopt_io import magnetic_axis_xyz
            axis_pt = magnetic_axis_xyz(design.raw)
            try:
                p1, p2 = poincare_inner_boundary(
                    design.bs, design.surf, phi_ref_deg=phi_ref,
                    inner_frac=inner_frac, inner_gap_frac=inner_gap_frac,
                    axis_xyz=axis_pt)
            except RuntimeError as e:
                print(f'  Poincaré probe failed: {e}; falling back to inner_offset/delta')
                p1, p2 = inner_boundary_points(
                    design.surf, phi_ref_deg=phi_ref,
                    inner_offset=inner_offset, inner_delta=inner_delta)
        else:
            p1, p2 = inner_boundary_points(
                design.surf, phi_ref_deg=phi_ref,
                inner_offset=inner_offset, inner_delta=inner_delta)
        print(f'  inner boundary: p1={p1}  p2={p2}')
    else:
        print(f'  inner boundary: explicit p1={p1}  p2={p2}')

    # cache tag — regenerate only when mesh-relevant params change
    mmesh_file = work_dir / 'mmesh.nc'
    if use_poincare_probe and p1 is not None and p2 is not None:
        boundary_tag = f'_pprobe_if{inner_frac:.2f}_igf{inner_gap_frac:.2f}'
    else:
        boundary_tag = f'_offset_io{inner_offset:.5f}_id{inner_delta:.5f}'
    tag = (f'nt{nt}_np{np_mesh}_dr{delta_r:.5f}_rinc{rinc:.4f}'
           f'_p1R{p1[0]:.5f}_p2R{p2[0]:.5f}_Z{p1[1]:.5f}_phi{p1[2]:.2f}'
           f'_nfp{design.nfp}_sym{stellsym}{boundary_tag}_tasks{"-".join(tasks)}')
    tag_file = work_dir / 'mmesh_params.txt'
    cached = (mmesh_file.exists() and tag_file.exists()
              and tag_file.read_text().strip() == tag)

    if cached:
        print('  Using cached mmesh.nc (parameters unchanged)')
    else:
        axis_file = write_magnetic_axis(design.surf, design.nfp,
                                        work_dir / 'magnetic_axis.dat')
        model_dir = write_flare_model_dir(
            work_dir / 'model', mgrid_file, vessel_file, vessel_units,
            axis_file, stellarator_symmetry=True)
        ctr_path = write_mmesh_ctr(
            work_dir / 'mmesh.ctr', model_dir, design.nfp, stellsym,
            p1, p2, nt=nt, np_mesh=np_mesh, delta_r=delta_r, rinc=rinc)
        mmesh_file = run_mgen(ctr_path, work_dir, tasks=tasks, nprocs=nprocs)
        tag_file.write_text(tag)
        print(f'  mmesh.nc written ({mmesh_file.stat().st_size // 1024:,} KB)')

    # PFC geometry
    pfc_file = work_dir / 'pfc.nc'
    if not pfc_file.exists():
        make_pfc(vessel_file, vessel_units, pfc_file)
        print('  pfc.nc written')
    else:
        print('  Using cached pfc.nc')

    return FireflyModel(
        design=design, nfp=design.nfp, mgrid_file=Path(mgrid_file),
        vessel_file=Path(vessel_file), vessel_units=vessel_units,
        vessel_label=vessel_label, mmesh_file=Path(mmesh_file),
        pfc_file=Path(pfc_file), p1=p1, p2=p2, work_dir=work_dir,
        _initialised=True)


def load_firefly_model(
    json_path: str | Path,
    vessel: str,
    work_dir: str | Path,
    data_dir: str | Path,
) -> FireflyModel:
    """Load an existing mmesh.nc / pfc.nc (built by `setup_firefly_model`) without
    regenerating the mesh.

    Downstream firefly_analysis steps (connection_length, strike_point_density,
    heat_load_proxy) use this so they reuse the mesh from the ``mmesh`` step verbatim —
    they never re-derive the inner boundary, so they can't accidentally trigger a
    (slow, possibly different) mesh rebuild.  Raises if the mesh is missing.
    """
    work_dir = Path(work_dir)
    mmesh_file = work_dir / 'mmesh.nc'
    pfc_file = work_dir / 'pfc.nc'
    if not mmesh_file.exists() or not pfc_file.exists():
        raise FileNotFoundError(
            f'mmesh.nc / pfc.nc not found in {work_dir} — run the mmesh step first '
            f'(workflows/firefly_analysis/mmesh_3x3.py).')

    design = load_design(json_path)
    vessel_file, vessel_units, vessel_label = resolve_vessel_file(
        design, vessel, data_dir, work_dir)
    # cached mgrid, if present (not needed by firefly tasks, but handy for callers)
    mgrid_hits = sorted(work_dir.glob('mgrid/*.nc')) + sorted(work_dir.glob('mgrid_*.nc'))
    mgrid_file = mgrid_hits[0] if mgrid_hits else None

    os.chdir(work_dir)
    return FireflyModel(
        design=design, nfp=design.nfp, mgrid_file=mgrid_file,
        vessel_file=Path(vessel_file), vessel_units=vessel_units,
        vessel_label=vessel_label, mmesh_file=mmesh_file, pfc_file=pfc_file,
        p1=None, p2=None, work_dir=work_dir, _initialised=True)
