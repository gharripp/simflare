#!/usr/bin/env python3
"""Heat-load proxy on the PFCs via FIREFLY's Monte-Carlo SOL model.

Reuses the cached ``mmesh.nc`` / ``pfc.nc`` from mmesh_3x3.py, launches particles on the
inner mesh boundary and follows them in a simplified heat-transport model.  Mirrors the
FIREFLY.pdf "Heat load proxy" slide.  This is the firefly_analysis-native driver for the
same calculation as workflows/heat_flux/firefly_heat_flux.py, now on the shared
preprocessing.firefly_model setup module (that older script is left untouched).

NOTE: first-pass stub — saves ``heat_load_proxy.nc`` + prints the summary; extend the
plotting (e.g. the 3×3 vessel heat-flux figure in firefly_heat_flux.py) as needed.

Example:
    conda run -p /data/common/raffael.wendlinger/envs/simflare python \\
        workflows/firefly_analysis/heat_load_proxy.py \\
        --json data/star_flake/star_flake.json --nparticles 50000 --nprocs 1
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
DATA_DIR = os.path.join(os.path.dirname(REPO_ROOT), 'data')
sys.path.insert(0, os.path.join(REPO_ROOT, 'src'))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--json', required=True)
    p.add_argument('--vessel', default='json')
    p.add_argument('--outdir', default=None)
    p.add_argument('--nr', type=int, default=128)
    p.add_argument('--nz', type=int, default=128)
    p.add_argument('--nphi', type=int, default=64)
    p.add_argument('--nt', type=int, default=36)
    p.add_argument('--np-mesh', type=int, default=180, dest='np_mesh')
    p.add_argument('--delta-r', type=float, default=0.005, dest='delta_r')
    p.add_argument('--n0', type=float, default=1e19, help='background density [m⁻³] (default 1e19)')
    p.add_argument('--T0', type=float, default=10.0, help='background temperature [eV] (default 10)')
    p.add_argument('--chi', type=float, default=1.0, help='cross-field heat diffusion [m²/s] (default 1.0)')
    p.add_argument('--nparticles', type=int, default=100000)
    p.add_argument('--tau', type=float, default=5e-7)
    p.add_argument('--dl', type=float, default=0.001)
    p.add_argument('--seed', type=int, default=1024)
    p.add_argument('--nprocs', type=int, default=None)
    args = p.parse_args()

    config_tag = os.path.basename(os.path.dirname(os.path.abspath(args.json)))
    outdir = os.path.abspath(
        args.outdir or os.path.join(REPO_ROOT, 'runs', 'firefly_analysis', config_tag))
    hl_dir = os.path.join(outdir, 'heat_load')
    os.makedirs(hl_dir, exist_ok=True)

    from preprocessing.firefly_model import load_firefly_model
    from firefly import tasks as firefly_tasks

    # reuse the mesh built by the mmesh step (no rebuild / no inner-boundary recompute)
    fm = load_firefly_model(args.json, args.vessel, work_dir=outdir, data_dir=DATA_DIR)
    fm.init_workspace(seed=args.seed)

    out_nc = os.path.join(hl_dir, 'heat_load_proxy.nc')
    print(f'\nRunning heat_load_proxy  (n0={args.n0:.1e}, T0={args.T0:.0f} eV, '
          f'chi={args.chi:.1f}, N={args.nparticles:,}) ...')
    summary = firefly_tasks.heat_load_proxy(
        args.n0, args.T0, args.chi, args.nparticles,
        tau=args.tau, dl=args.dl, output=out_nc)
    print(f'Saved: {out_nc}')

    print('\n── Heat Load Proxy Summary ───────────────────────────────')
    for i, res in enumerate(summary or []):
        print(f'   surface {i}:  f_hload = {res.get("f_hload", float("nan")):.2f} %   '
              f'q_peak = {res.get("q_peak", float("nan")):.3e} m⁻²')
    print('──────────────────────────────────────────────────────────\nDone.')


if __name__ == '__main__':
    main()
