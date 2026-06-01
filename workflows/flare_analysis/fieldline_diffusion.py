#!/usr/bin/env python3
"""Field-line diffusion: spread of nearby field lines vs. toroidal distance.

Launches tight bundles of field lines at several major radii (edge → SOL),
traces each bundle, and measures how its RMS spread in the R-Z plane grows with
toroidal distance — a direct diagnostic of field-line stochasticity.

``--json`` is required; vessel defaults to ``extended`` (``--vessel json`` for
the design SDF).
"""

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
DATA_DIR = os.path.join(os.path.dirname(REPO_ROOT), 'data')

p = argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--json', required=True)
p.add_argument('--vessel', default='extended')
p.add_argument('--outdir', default=None)
p.add_argument('--mgrid_dir', default=None)
p.add_argument('--nr', type=int, default=128)
p.add_argument('--nz', type=int, default=128)
p.add_argument('--nphi', type=int, default=64)
p.add_argument('--n_turns', type=float, default=50.0, help='toroidal turns to trace (default 50)')
p.add_argument('--n_seeds', type=int, default=4, help='bundles from LCFS edge outward (default 4)')
p.add_argument('--eps', type=float, default=1.0e-3, help='initial bundle radius [m] (default 1e-3)')
p.add_argument('--n_ring', type=int, default=16, help='members per bundle ring (default 16)')
p.add_argument('--steps_per_deg', type=float, default=1.0)
p.add_argument('--phi0', type=float, default=0.0)
args = p.parse_args()

outdir = os.path.abspath(args.outdir or os.path.join(REPO_ROOT, 'runs', 'flare_analysis', 'diffusion'))
os.makedirs(outdir, exist_ok=True)

sys.path.insert(0, os.path.join(REPO_ROOT, 'src'))
from preprocessing.flare_model import setup_flare_model, lcfs_geometry
from analysis.fieldline_diffusion import field_line_diffusion
from plotting.fieldline_diffusion import plot_diffusion

fm = setup_flare_model(
    args.json, args.vessel, work_dir=outdir, data_dir=DATA_DIR,
    mgrid_dir=args.mgrid_dir, nr=args.nr, nz=args.nz, nphi=args.nphi,
    with_axis=False)

geom = lcfs_geometry(fm.surf, phi_deg=args.phi0)
# seeds straddling the LCFS edge into the near SOL (where stochasticity lives)
R_seeds = np.linspace(geom.R_out - 0.02 * (geom.R_max - geom.R_min),
                      geom.R_out + 0.08 * (geom.R_max - geom.R_min),
                      args.n_seeds)

results = []
for R in R_seeds:
    print(f'\nBundle seed R={R:.4f} m')
    res = field_line_diffusion(
        (float(R), geom.Z_mid, args.phi0), n_turns=args.n_turns,
        eps=args.eps, n_ring=args.n_ring, steps_per_deg=args.steps_per_deg,
        label=f'R={R:.3f} m')
    results.append(res)

# persist the curves for later replotting
np.savez(os.path.join(outdir, 'fieldline_diffusion.npz'),
         **{f'phi_{i}': r.phi_deg for i, r in enumerate(results)},
         **{f'sigma_{i}': r.sigma for i, r in enumerate(results)},
         labels=np.array([r.label for r in results]),
         D_eff=np.array([r.D_eff for r in results]))

plot_diffusion(
    results,
    title=f'Field-line diffusion — {os.path.basename(args.json)}  (vessel: {fm.vessel_label})',
    out_path=os.path.join(outdir, 'fieldline_diffusion.png'))
print('Done.')
