#!/usr/bin/env python
"""Plot the reactor scaling-study results from scaling_results.csv.

Produces:
  * stability vs beta      -- min_DMerc and max ballooning lambda against beta_percent
  * size/field maps        -- scatter of (R, B0) coloured by min_DMerc and by lambda_max
  * stability vs aspect    -- metrics against aspect ratio (for aspect-ratio scans)

The Mercier-stable region is min_DMerc >= 0; the ballooning-stable region is
lambda_max <= 0. Reference anchors (AUG / ITER / Helios) are annotated when present
(matched by tag substring).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_results(csv_path: Path) -> list[dict]:
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        rec = {}
        for k, v in r.items():
            if k in ("tag", "mercier_stable"):
                rec[k] = v
            else:
                try:
                    rec[k] = float(v)
                except (ValueError, TypeError):
                    rec[k] = np.nan
        out.append(rec)
    return out


def _col(rows, key):
    return np.array([r.get(key, np.nan) for r in rows], dtype=float)


def plot_vs_beta(rows, outdir: Path) -> None:
    beta = _col(rows, "beta_percent")
    order = np.argsort(beta)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, key, ylab, stable_below in (
        (axes[0], "min_DMerc", "min DMerc  (>=0 stable)", False),
        (axes[1], "lambda_max", "max ballooning lambda  (<=0 stable)", True),
    ):
        y = _col(rows, key)[order]
        ax.plot(beta[order], y, "o-", lw=1.6)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xlabel("beta [%]")
        ax.set_ylabel(ylab)
        ax.grid(True, alpha=0.25)
    fig.suptitle("Ideal-MHD stability vs beta")
    fig.tight_layout()
    fig.savefig(outdir / "stability_vs_beta.png", dpi=170)
    plt.close(fig)


def plot_size_field_maps(rows, outdir: Path) -> None:
    R = _col(rows, "R")
    B = _col(rows, "B0")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, key, label, cmap in (
        (axes[0], "min_DMerc", "min DMerc", "RdBu"),
        (axes[1], "lambda_max", "max lambda", "RdBu_r"),
    ):
        c = _col(rows, key)
        vmax = np.nanmax(np.abs(c)) if np.isfinite(c).any() else 1.0
        sc = ax.scatter(R, B, c=c, cmap=cmap, s=140, vmin=-vmax, vmax=vmax,
                        edgecolors="k", linewidths=0.5)
        fig.colorbar(sc, ax=ax, label=label)
        for r in rows:
            ax.annotate(r["tag"], (r["R"], r["B0"]), fontsize=6,
                        xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel("major radius R [m]")
        ax.set_ylabel("on-axis B0 [T]")
        ax.set_title(label)
        ax.grid(True, alpha=0.25)
    fig.suptitle("Stability across the (size, field) grid")
    fig.tight_layout()
    fig.savefig(outdir / "stability_size_field_map.png", dpi=170)
    plt.close(fig)


def plot_vs_aspect(rows, outdir: Path) -> None:
    A = _col(rows, "aspect_ratio")
    if np.nanstd(A) < 1e-6:  # no aspect-ratio variation in this grid
        return
    order = np.argsort(A)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, key, ylab in (
        (axes[0], "min_DMerc", "min DMerc"),
        (axes[1], "lambda_max", "max lambda"),
    ):
        ax.plot(A[order], _col(rows, key)[order], "s-", lw=1.6)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xlabel("aspect ratio A = R/a")
        ax.set_ylabel(ylab)
        ax.grid(True, alpha=0.25)
    fig.suptitle("Ideal-MHD stability vs aspect ratio")
    fig.tight_layout()
    fig.savefig(outdir / "stability_vs_aspect.png", dpi=170)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True, help="scaling_results.csv")
    p.add_argument("--outdir", default=None, help="Defaults to the CSV's directory")
    args = p.parse_args()

    csv_path = Path(args.csv).resolve()
    outdir = Path(args.outdir).resolve() if args.outdir else csv_path.parent
    outdir.mkdir(parents=True, exist_ok=True)

    rows = load_results(csv_path)
    if not rows:
        print("No rows in results CSV; nothing to plot.")
        return
    plot_vs_beta(rows, outdir)
    plot_size_field_maps(rows, outdir)
    plot_vs_aspect(rows, outdir)
    print(f"Wrote plots to {outdir}")


if __name__ == "__main__":
    main()
