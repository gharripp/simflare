"""3×3 cross-section plot of a FIREFLY unstructured flux-tube magnetic mesh.

Lifted from the working block in ``workflows/heat_flux/firefly_heat_flux.py`` so the
firefly_analysis workflow and the heat-flux pipeline share one implementation.  Each
panel overlays, at a fixed toroidal angle: the vessel (grey fill + outline), the LCFS
(white fill, red outline) and the flux-tube wireframe (cornflower blue edges).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


def plot_mmesh_3x3(
    mmesh_file: str | Path,
    surf,
    vessel_file: str | Path,
    vessel_units: str,
    nfp: int,
    n_show: int = 9,
    out_path: str | Path | None = None,
    title: str = 'Magnetic mesh cross-sections',
) -> Path | None:
    """Render a 3×3 grid of mmesh cross-sections and save it to *out_path*.

    Parameters
    ----------
    mmesh_file: path to ``mmesh.nc`` (unstructured `flare.mmesh.unstructured.Mmesh`).
    surf:       simsopt LCFS surface (for the red LCFS overlay), or ``None`` to skip.
    vessel_file/vessel_units: Kisslinger wall (loaded as a `moose` `Torosurf`).
    nfp:        field periods (sets the LCFS phi lookup; mmesh phi spans 0…360/nfp/2).
    n_show:     number of toroidal planes to show (default 9 → a 3×3 grid).
    """
    from flare.mmesh.unstructured import Mmesh
    from moose.geometry.surfaces.torosurf import Torosurf
    from preprocessing.flare_model import rzslice_symmetric, lcfs_rz_closed

    mmesh = Mmesh.loadnc(str(mmesh_file))
    phi_arr = mmesh.phi
    nphi = int(mmesh.nphi)
    vessel = Torosurf.loadtxt(str(vessel_file), units=vessel_units)

    ncols = int(np.ceil(np.sqrt(n_show)))
    nrows = int(np.ceil(n_show / ncols))

    # exclude the always-empty last plane (half-open interval convention)
    iphi_list = [int(round(k)) for k in np.linspace(0, max(nphi - 2, 0), n_show)]

    # global limits from the vessel across all shown planes
    all_R, all_Z = [], []
    for iphi in iphi_list:
        try:
            vc = rzslice_symmetric(vessel, float(phi_arr[iphi]), units='m')
            all_R.append(vc[:, 0]); all_Z.append(vc[:, 1])
        except Exception:
            pass
    if all_R:
        R_g = np.concatenate(all_R); Z_g = np.concatenate(all_Z)
        pad_r = 0.03 * (R_g.max() - R_g.min())
        pad_z = 0.03 * (Z_g.max() - Z_g.min())
        xlim = (float(R_g.min()) - pad_r, float(R_g.max()) + pad_r)
        ylim = (float(Z_g.min()) - pad_z, float(Z_g.max()) + pad_z)
    else:
        vc0 = vessel.rzslice(0.0, units='m').nodes
        xlim = (float(vc0[:, 0].min()), float(vc0[:, 0].max()))
        ylim = (float(vc0[:, 1].min()), float(vc0[:, 1].max()))

    # figure geometry (mirrors connection_length_grid_plot.py proportions)
    cell_w = 2.79
    cell_h = cell_w * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0]) * 0.80
    lm, rm, tm, bm = 0.55, 0.55, 0.75, 0.38
    fw = ncols * cell_w + lm + rm
    fh = nrows * cell_h + tm + bm
    l = lm / fw; r = 1.0 - rm / fw
    t = 1.0 - tm / fh; b = bm / fh

    fig, axes = plt.subplots(nrows, ncols, figsize=(fw, fh),
                             sharex=True, sharey=True,
                             gridspec_kw={'hspace': 0, 'wspace': 0},
                             squeeze=False)

    for i, iphi in enumerate(iphi_list):
        ax = axes[i // ncols][i % ncols]
        pd = float(phi_arr[iphi])

        # vessel
        try:
            vc = rzslice_symmetric(vessel, pd, units='m')
            ax.fill(vc[:, 0], vc[:, 1], color='lightgrey', alpha=0.25)
            ax.plot(np.append(vc[:, 0], vc[0, 0]),
                    np.append(vc[:, 1], vc[0, 1]), 'k-', lw=0.8)
        except Exception:
            pass

        # LCFS
        if surf is not None:
            try:
                lc = lcfs_rz_closed(surf, pd)
                if lc is not None:
                    lr, lz = lc
                    ax.fill(lr, lz, color='white', zorder=2)
                    ax.plot(lr, lz, 'r-', lw=0.9, zorder=3)
            except Exception:
                pass

        # flux-tube wireframe
        try:
            rz = mmesh.rzmesh(iphi, 0)
            x, y = rz.nodes[:, 0], rz.nodes[:, 1]
            quads = np.asarray(rz.quads, dtype=np.int32)
            i0, i1 = quads.ravel(), np.roll(quads, -1, 1).ravel()
            eidx = np.unique(
                np.column_stack([np.minimum(i0, i1), np.maximum(i0, i1)]), axis=0)
            lx = np.insert(x[eidx], 2, np.nan, axis=1)
            ly = np.insert(y[eidx], 2, np.nan, axis=1)
            ax.plot(lx.ravel(), ly.ravel(),
                    color='cornflowerblue', lw=0.25, alpha=0.6, rasterized=True)
        except Exception:
            pass

        ax.text(0.03, 0.97, f'φ = {pd:.1f}°',
                transform=ax.transAxes, fontsize=7, va='top', ha='left',
                bbox=dict(facecolor='white', alpha=0.65, edgecolor='none', pad=2))
        ax.set_xlabel('R [m]', fontsize=7); ax.set_ylabel('Z [m]', fontsize=7)
        ax.tick_params(labelsize=6); ax.label_outer()

    # hide unused panels
    for j in range(n_show, nrows * ncols):
        axes[j // ncols][j % ncols].set_visible(False)

    axes[0, 0].set_xlim(xlim); axes[0, 0].set_ylim(ylim)
    fig.subplots_adjust(left=l, right=r, top=t, bottom=b, hspace=0, wspace=0)
    fig.legend(
        handles=[Line2D([0], [0], color='k', lw=0.8, label='Vessel'),
                 Line2D([0], [0], color='r', lw=0.8, label='LCFS'),
                 Line2D([0], [0], color='cornflowerblue', lw=0.8, label='Flux tubes')],
        fontsize=7, ncol=3,
        bbox_to_anchor=((l + r) / 2, b - 0.01), bbox_transform=fig.transFigure,
        loc='upper center', framealpha=0.8)
    fig.suptitle(title, fontsize=10, x=(l + r) / 2, y=(t + 1.0) / 2)

    if out_path is not None:
        out_path = Path(out_path)
        fig.savefig(str(out_path), dpi=150, bbox_inches='tight')
        plt.close(fig)
        return out_path
    return None
