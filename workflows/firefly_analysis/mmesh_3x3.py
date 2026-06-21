#!/usr/bin/env python3
"""Generate a FIREFLY unstructured flux-tube magnetic mesh and plot it as a 3×3 grid.

This is the foundation (and shared "setup") step of the firefly_analysis workflow,
the FIREFLY analogue of flare_analysis/poincare_3x3.py.  It loads a simsopt design
JSON, builds ``mmesh.nc`` + ``pfc.nc`` the way the FIREFLY documentation shows — a
real ``mmesh.ctr`` driven by ``flare mgen`` (see preprocessing.firefly_model) — and
saves a 3×3 cross-section figure overlaying vessel, LCFS and flux tubes.

Downstream firefly_analysis steps (connection_length, strike_point_density,
heat_load_proxy) reuse the cached ``mmesh.nc`` / ``pfc.nc`` this script writes.

Example (small serial smoke test):
    conda run -p /data/common/raffael.wendlinger/envs/simflare python \\
        workflows/firefly_analysis/mmesh_3x3.py \\
        --json data/pf_star_flake/design_tmp.json \\
        --np-mesh 60 --nt 24 --nprocs 1 \\
        --outdir runs/firefly_analysis/_smoke
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')

# ── paths ───────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
DATA_DIR = os.path.join(os.path.dirname(REPO_ROOT), 'data')
sys.path.insert(0, os.path.join(REPO_ROOT, 'src'))


def _triple(s: str) -> tuple[float, float, float]:
    parts = [float(x) for x in s.replace(',', ' ').split()]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError('expected "R,Z,phi" (3 numbers)')
    return parts[0], parts[1], parts[2]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--json', required=True, help='simsopt design JSON (magnetic field)')
    p.add_argument('--vessel', default='json',
                   help="vessel boundary stem, or 'json' for the design SDF (default: json)")
    p.add_argument('--outdir', default=None,
                   help='output dir (default: <repo>/runs/firefly_analysis/<config>)')
    p.add_argument('--mgrid_dir', default=None, help='shared mgrid cache dir (default: outdir/mgrid)')
    # mgrid resolution
    p.add_argument('--nr', type=int, default=128)
    p.add_argument('--nz', type=int, default=128)
    p.add_argument('--nphi', type=int, default=64)
    # flux-tube mesh resolution
    p.add_argument('--nt', type=int, default=90, help='poloidal points per flux tube (default 90)')
    p.add_argument('--np-mesh', type=int, default=180, dest='np_mesh',
                   help='toroidal points per field period (default 180)')
    p.add_argument('--delta-r', type=float, default=0.005, dest='delta_r',
                   help='radial step between flux-tube layers [m] (default 0.005)')
    p.add_argument('--rinc', type=float, default=0.0, help='radial increment rate (default 0.0)')
    # inner boundary — Poincaré probe method (default)
    p.add_argument('--inner-frac', type=float, default=0.90, dest='inner_frac',
                   help='p1 at this fraction of axis→traced-LCFS distance (default 0.90)')
    p.add_argument('--inner-gap-frac', type=float, default=0.03, dest='inner_gap_frac',
                   help='p2 offset as additional fraction inward (default 0.03)')
    p.add_argument('--n-poincare-seeds', type=int, default=16, dest='n_poincare_seeds',
                   help='number of radial seed points for probe (default 16)')
    p.add_argument('--n-poincare-trans', type=int, default=50, dest='n_poincare_trans',
                   help='toroidal transits per seed (default 50)')
    p.add_argument('--no-poincare-probe', action='store_true', dest='no_poincare_probe',
                   help='disable Poincaré probe; use inner_offset/delta fallback')
    # legacy inner boundary (absolute offset method, fallback only)
    p.add_argument('--inner-offset', type=float, default=0.003, dest='inner_offset',
                   help='(legacy) p1 distance INSIDE LCFS [m] (default 0.003; ignored if probe enabled)')
    p.add_argument('--inner-delta', type=float, default=0.003, dest='inner_delta',
                   help='(legacy) radial gap from p1 to p2 [m] (default 0.003; ignored if probe enabled)')
    p.add_argument('--phi-ref', type=float, default=0.0, dest='phi_ref',
                   help='reference toroidal angle for the inner boundary [deg] (default 0)')
    p.add_argument('--p1', type=_triple, default=None,
                   help='explicit inner-boundary point "R,Z,phi" (overrides auto)')
    p.add_argument('--p2', type=_triple, default=None,
                   help='explicit inner-boundary point "R,Z,phi" (overrides auto)')
    p.add_argument('--nprocs', type=int, default=None,
                   help='MPI ranks for flare mgen (default: serial)')
    args = p.parse_args()

    config_tag = os.path.basename(os.path.dirname(os.path.abspath(args.json)))
    outdir = os.path.abspath(
        args.outdir or os.path.join(REPO_ROOT, 'runs', 'firefly_analysis', config_tag))
    os.makedirs(outdir, exist_ok=True)
    mgrid_dir = args.mgrid_dir or os.path.join(outdir, 'mgrid')

    from preprocessing.firefly_model import setup_firefly_model
    from plotting.mmesh import plot_mmesh_3x3

    fm = setup_firefly_model(
        args.json, args.vessel, work_dir=outdir, data_dir=DATA_DIR,
        mgrid_dir=mgrid_dir, nr=args.nr, nz=args.nz, nphi=args.nphi,
        nt=args.nt, np_mesh=args.np_mesh, delta_r=args.delta_r, rinc=args.rinc,
        inner_frac=args.inner_frac, inner_gap_frac=args.inner_gap_frac,
        inner_offset=args.inner_offset, inner_delta=args.inner_delta,
        phi_ref=args.phi_ref,
        use_poincare_probe=not args.no_poincare_probe,
        p1=args.p1, p2=args.p2, nprocs=args.nprocs)

    out_png = os.path.join(outdir, 'mmesh_3x3.png')
    plot_mmesh_3x3(
        fm.mmesh_file, fm.surf, fm.vessel_file, fm.vessel_units, fm.nfp,
        n_show=9, out_path=out_png,
        title=f'Magnetic mesh — {os.path.basename(args.json)}  '
              f'(vessel: {fm.vessel_label}, np={args.np_mesh}, nt={args.nt})')
    print(f'\nSaved: {out_png}')
    print('Done.')


if __name__ == '__main__':
    main()
