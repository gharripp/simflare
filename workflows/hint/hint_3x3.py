#!/usr/bin/env python3
"""
HINT equilibrium 3×3 cross-section grid.

Reads a HINT ``eq_<tag>.nc`` (output of the hint workflow) and assembles a tight
3×3 figure of one field quantity at N_PHI toroidal angles spread across **one
field period** (0 → 360/mtor), for visual comparison of equilibria:

  • Each panel: (R, Z) pcolormesh of the chosen quantity at that φ
  • Pressure ``P`` (default) — its contours are flux surfaces, so the panel shows
    the confined plasma directly. Or ``|B|`` / a single B component.
  • Overlaid contour lines (flux-surface / level lines)
  • Vessel contour from the run's ``vessel_<tag>.dat`` (solid black), if present
  • Shared colorbar; last time snapshot (the converged equilibrium) by default

Output: ``<run-dir>/hint_3x3_<quantity>.png``

Usage
-----
    python workflows/hint/hint_3x3.py --run-dir runs/hint/orginal_designA_scaled
    python workflows/hint/hint_3x3.py --eq path/to/eq_case.nc --quantity B
"""
from __future__ import annotations

import argparse
import glob
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from netCDF4 import Dataset

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))

# quantity name → (netCDF var(s), colorbar label, colormap)
_QUANTITIES = {
    "P":     (("P",),                      "pressure  P [Pa]",        "viridis"),
    "B":     (("B_R", "B_phi", "B_Z"),     r"$|B|$ [T]",              "viridis"),
    "B_R":   (("B_R",),                    r"$B_R$ [T]",              "RdBu_r"),
    "B_phi": (("B_phi",),                  r"$B_\phi$ [T]",           "viridis"),
    "B_Z":   (("B_Z",),                    r"$B_Z$ [T]",              "RdBu_r"),
}


def read_hint_vessel_dat(path):
    """Return (nfp, phis_deg[nv], RZ[nv, nu, 2]) from a HINT vessel .dat, or None."""
    if not path or not os.path.exists(path):
        return None
    with open(path) as fh:
        nfp, nu, nv = (int(x) for x in fh.readline().split()[:3])
        vals = np.loadtxt(fh)
    RZ = vals.reshape(nv, nu, 2)
    phis = np.linspace(0.0, 360.0 / nfp, nv, endpoint=False)
    return nfp, phis, RZ


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", default=None, metavar="DIR",
                   help="hint run directory (contains eq_*.nc and vessel_*.dat)")
    p.add_argument("--eq", default=None, metavar="FILE",
                   help="explicit eq_<tag>.nc path (default: newest eq_*.nc in --run-dir)")
    p.add_argument("--vessel-dat", default=None, metavar="FILE",
                   help="HINT vessel .dat for overlay (default: vessel_*.dat in --run-dir)")
    p.add_argument("--quantity", default="P", choices=list(_QUANTITIES),
                   help="field to plot (default: P)")
    p.add_argument("--n-phi", type=int, default=9, metavar="N",
                   help="number of phi slices (default 9 → 3×3)")
    p.add_argument("--phi-max-deg", type=float, default=None, metavar="DEG",
                   help="max toroidal angle [deg] (default 180/mtor = half a field "
                        "period = 90° for nfp=2, the unique range under stellarator symmetry)")
    p.add_argument("--time-index", type=int, default=-1, metavar="T",
                   help="time snapshot index (default -1 = last = converged)")
    p.add_argument("--outdir", default=None, metavar="DIR",
                   help="where to write the PNG (default: --run-dir)")
    p.add_argument("--n-contours", type=int, default=8,
                   help="overlaid contour lines per panel (0 to disable)")
    args = p.parse_args()

    # ── locate the eq file ──────────────────────────────────────────────────────
    eq_path = args.eq
    if eq_path is None:
        if not args.run_dir:
            raise SystemExit("pass --eq or --run-dir")
        cands = sorted(glob.glob(os.path.join(args.run_dir, "eq_*.nc")),
                       key=os.path.getmtime)
        if not cands:
            raise SystemExit(f"no eq_*.nc found in {args.run_dir}")
        eq_path = cands[-1]
    eq_path = os.path.abspath(eq_path)
    run_dir = args.run_dir or os.path.dirname(eq_path)
    outdir = args.outdir or run_dir
    os.makedirs(outdir, exist_ok=True)
    print(f"eq      : {eq_path}")

    # ── read the equilibrium ────────────────────────────────────────────────────
    varnames, cbar_label, cmap_name = _QUANTITIES[args.quantity]
    with Dataset(eq_path) as nc:
        rminb = float(nc.variables["rminb"][...])
        rmaxb = float(nc.variables["rmaxb"][...])
        zminb = float(nc.variables["zminb"][...])
        zmaxb = float(nc.variables["zmaxb"][...])
        mtor = int(nc.variables["mtor"][...]) if "mtor" in nc.variables else 1
        arrs = [nc.variables[v][...] for v in varnames]   # each (time, phi, Z, R)

    t = args.time_index
    if len(varnames) == 1:
        field = np.asarray(arrs[0][t])                    # (phi, Z, R)
    else:
        field = np.sqrt(sum(np.asarray(a[t]) ** 2 for a in arrs))   # |B|

    n_phi_grid, nZ, nR = field.shape
    R = np.linspace(rminb, rmaxb, nR)
    Z = np.linspace(zminb, zmaxb, nZ)
    phi_grid_deg = np.linspace(0.0, 360.0 / mtor, n_phi_grid, endpoint=False)

    # Iterate over [0, phi_max]. For a stellarator-symmetric nfp=mtor device the
    # unique geometry spans only half a field period, so the default is 180/mtor
    # (= 90° for nfp=2). N_PHI angles inclusive of both ends → nearest grid slices.
    phi_max = args.phi_max_deg if args.phi_max_deg is not None else 180.0 / mtor
    targets = np.linspace(0.0, phi_max, args.n_phi)
    sel = [int(np.argmin(np.abs(phi_grid_deg - tp))) for tp in targets]
    print(f"mtor={mtor}  grid phi={n_phi_grid}  R[{rminb:.3f},{rmaxb:.3f}] "
          f"Z[{zminb:.3f},{zmaxb:.3f}]  phi 0→{phi_max:.1f}°  quantity={args.quantity}")

    # ── shared color scale over the selected slices ─────────────────────────────
    sub = field[sel]
    if args.quantity in ("B_R", "B_Z"):           # diverging → symmetric limits
        vmax = float(np.nanpercentile(np.abs(sub), 99)); vmin = -vmax
    else:
        vmin = float(np.nanpercentile(sub, 1)); vmax = float(np.nanpercentile(sub, 99))
    if vmin == vmax:
        vmax = vmin + 1e-12
    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
    cmap = mpl.colormaps[cmap_name]

    # ── vessel for overlay ──────────────────────────────────────────────────────
    vessel_dat = args.vessel_dat
    if vessel_dat is None and run_dir:
        vc = sorted(glob.glob(os.path.join(run_dir, "vessel_*.dat")))
        vessel_dat = vc[0] if vc else None
    vessel = read_hint_vessel_dat(vessel_dat)
    if vessel:
        print(f"vessel  : {vessel_dat}")

    # ── figure: gapless grid (panel aspect set by R/Z span, not set_aspect) ──────
    n = len(sel)
    ncols = int(np.ceil(np.sqrt(n)))
    nrows = int(np.ceil(n / ncols))
    R_span, Z_span = rmaxb - rminb, zmaxb - zminb
    cell_w = 2.6                              # inches per panel (width)
    cell_h = cell_w * Z_span / R_span        # → data aspect ratio ≈ equal
    lm, rm, tm, bm = 0.55, 1.25, 0.55, 0.45  # figure margins [inches]
    figw = ncols * cell_w + lm + rm
    figh = nrows * cell_h + tm + bm
    fig, axes = plt.subplots(nrows, ncols, figsize=(figw, figh),
                             sharex=True, sharey=True,
                             gridspec_kw={"hspace": 0, "wspace": 0}, squeeze=False)

    mesh = None
    for k, iphi in enumerate(sel):
        ax = axes[k // ncols][k % ncols]
        phi_deg = phi_grid_deg[iphi]
        Q = field[iphi]                               # (Z, R)
        mesh = ax.pcolormesh(R, Z, Q, cmap=cmap, norm=norm, shading="auto",
                             rasterized=True)
        if args.n_contours > 0:
            ax.contour(R, Z, Q, levels=args.n_contours, colors="k",
                       linewidths=0.3, alpha=0.5)
        if vessel:
            _, vphis, RZ = vessel
            j = int(np.argmin(np.abs(vphis - (phi_deg % (360.0 / vessel[0])))))
            vr, vz = RZ[j, :, 0], RZ[j, :, 1]
            ax.plot(np.append(vr, vr[0]), np.append(vz, vz[0]), "k-", lw=0.9)

        ax.text(0.03, 0.97, f"φ={phi_deg:.1f}°", transform=ax.transAxes,
                fontsize=8, va="top", ha="left",
                bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=2))
        ax.set_xlabel("R [m]", fontsize=8)
        ax.set_ylabel("Z [m]", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.label_outer()

    for k in range(n, nrows * ncols):
        axes[k // ncols][k % ncols].set_visible(False)

    axes[0, 0].set_xlim(rminb, rmaxb)
    axes[0, 0].set_ylim(zminb, zmaxb)
    l, r = lm / figw, 1.0 - rm / figw
    b, t_ = bm / figh, 1.0 - tm / figh
    fig.subplots_adjust(left=l, right=r, top=t_, bottom=b, hspace=0, wspace=0)
    cbar_ax = fig.add_axes([r + 0.02, b, 0.02, t_ - b])
    fig.colorbar(mesh, cax=cbar_ax).set_label(cbar_label, fontsize=9)

    run_name = os.path.basename(os.path.normpath(run_dir))
    fig.suptitle(f"HINT  {args.quantity}  —  {run_name}  (t-index {t})",
                 fontsize=11, x=(l + r) / 2)

    out_png = os.path.join(outdir, f"hint_3x3_{args.quantity}.png")
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"saved   : {out_png}")


if __name__ == "__main__":
    main()
