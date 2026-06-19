#!/usr/bin/env python3
"""Plot a ballooning lambda_max(s) profile with stable/unstable shading.

Reads a ``<label>_ballooning_scan.npz`` (written by
``ext/ballooning/run_vmec_ballooning_scan.py``) and writes
``<label>_ballooning_profile.{png,pdf}`` with the lambda>0 (unstable) region
shaded light red and the lambda<0 (stable) region light green, labelled in the
legend. Overwrites the plain profile plot the scan produces.

Kept separate from the vendored scan so ext/ballooning/ stays faithful upstream;
also reusable by a higher-level combined-analysis report.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npz", type=Path, required=True, help="<label>_ballooning_scan.npz")
    p.add_argument("--outdir", type=Path, default=None, help="output dir (default: the npz's dir)")
    p.add_argument("--label", default=None, help="output basename (default: derived from the npz name)")
    return p.parse_args()


def plot_profile(s: np.ndarray, max_lm: np.ndarray, outdir: Path, label: str) -> Path:
    """Render max lambda(s) with light-red (unstable) / light-green (stable) bands."""
    outdir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.0, 4.2))

    # y-limits with a small margin so the shaded bands fill the axes cleanly
    finite = max_lm[np.isfinite(max_lm)]
    ymax = float(np.max(finite)) if finite.size else 1.0
    ymin = float(np.min(finite)) if finite.size else -1.0
    pad = 0.08 * max(abs(ymax), abs(ymin), 1e-30)
    ymin, ymax = ymin - pad, ymax + pad
    if ymax <= 0.0:
        ymax = pad          # always show a sliver of the unstable band
    if ymin >= 0.0:
        ymin = -pad         # always show a sliver of the stable band

    ax.axhspan(0.0, ymax, color="lightcoral", alpha=0.35, label=r"$\lambda > 0$  (unstable)")
    ax.axhspan(ymin, 0.0, color="lightgreen", alpha=0.35, label=r"$\lambda < 0$  (stable)")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.plot(s, max_lm, marker="o", linewidth=1.8, color="black",
            label=r"$\max_{\alpha}\,\lambda(s)$")

    ax.set_xlabel("normalized toroidal flux  s")
    ax.set_ylabel(r"max $\lambda$  $(=-\omega^2)$")
    ax.set_ylim(ymin, ymax)
    ax.set_title(f"{label} — ballooning stability")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", framealpha=0.9)
    fig.tight_layout()

    png = outdir / f"{label}_ballooning_profile.png"
    fig.savefig(png, dpi=180)
    fig.savefig(outdir / f"{label}_ballooning_profile.pdf")
    plt.close(fig)
    return png


def main() -> None:
    args = parse_args()
    data = np.load(args.npz)
    s = data["s"]
    max_lm = np.nanmax(data["lambda"], axis=(1, 2))   # worst case over alpha, alpha0
    label = args.label or args.npz.stem.replace("_ballooning_scan", "")
    outdir = args.outdir or args.npz.parent
    png = plot_profile(s, max_lm, outdir, label)
    print(f"Wrote {png}")


if __name__ == "__main__":
    main()
