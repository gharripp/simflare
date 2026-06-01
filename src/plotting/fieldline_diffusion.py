"""Plot field-line diffusion: RMS bundle spread vs. toroidal distance."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_diffusion(
    results,
    title: str = '',
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Plot RMS spread σ(φ) for one or more `DiffusionResult` bundles.

    Top panel: σ vs. toroidal distance on a log scale (flat = good surfaces,
    growing = stochastic).  Bottom panel: surviving bundle members vs. φ.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 6), sharex=True,
                                   gridspec_kw={'height_ratios': [3, 1]})
    cmap = plt.colormaps['viridis']
    n = len(results)
    for i, r in enumerate(results):
        c = cmap(i / max(1, n - 1))
        lbl = f'{r.label}  (ε={r.eps:g} m, D≈{r.D_eff:.2e} m²/rad)'
        ax1.semilogy(r.phi_deg, r.sigma, color=c, lw=1.2, label=lbl)
        ax2.plot(r.phi_deg, r.n_alive, color=c, lw=1.0)

    ax1.set_ylabel('RMS spread σ  [m]')
    ax1.grid(True, which='both', alpha=0.3)
    ax1.legend(fontsize=7, loc='upper left')
    ax2.set_xlabel('Toroidal distance  [deg]')
    ax2.set_ylabel('members alive')
    ax2.grid(True, alpha=0.3)
    if title:
        ax1.set_title(title, fontsize=10)
    fig.tight_layout()

    if out_path is not None:
        fig.savefig(str(out_path), dpi=150, bbox_inches='tight')
        print(f'  Saved: {Path(out_path).name}')
    return fig
