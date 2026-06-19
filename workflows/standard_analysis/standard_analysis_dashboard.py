#!/usr/bin/env python3
"""Assemble a single 'standard analysis' dashboard for one design.

Gathers the key output figure from each sub-analysis that has run for a design
(ballooning, Poincare, X-point manifolds, connection length, strike points,
field-line trace, heat flux) and composes them into one montage PNG/PDF plus a
clickable index.html. Panels are discovered by globbing the canonical run dirs,
so missing analyses (not yet run / skipped / failed) degrade gracefully to a
labelled placeholder rather than erroring.

Standalone and re-runnable: it only reads existing run-dir outputs, so it can be
run any time after the sub-workflows finish (and is the final step of
workflows/standard_analysis/sbatch/standard_analysis.sh).
"""
from __future__ import annotations

import argparse
import glob
import html
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent          # workflows/standard_analysis/ -> repo root


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--json", type=Path, help="design JSON (config tag = parent folder name)")
    src.add_argument("--tag", help="config tag directly (basename of the design's folder)")
    p.add_argument("--vessel", default="json",
                   help="vessel tag used by flare_analysis run dirs ('json' = no suffix)")
    p.add_argument("--runs-root", type=Path, default=REPO_ROOT / "runs",
                   help="root of the per-workflow run dirs (default: <repo>/runs)")
    p.add_argument("--outdir", type=Path, default=None,
                   help="where to write the dashboard (default: runs/standard_analysis/<tag>)")
    p.add_argument("--label", default=None, help="title/basename (default: the config tag)")
    return p.parse_args()


def first_match(runs: Path, patterns: list[str]) -> Path | None:
    """Return the most-recently-modified file matching the first pattern that hits."""
    for pat in patterns:
        hits = [Path(h) for h in glob.glob(str(runs / pat))]
        hits = [h for h in hits if h.is_file()]
        if hits:
            return max(hits, key=lambda h: h.stat().st_mtime)
    return None


def panel_specs(tag: str, vtag: str) -> list[tuple[str, list[str]]]:
    """(panel title, candidate globs relative to runs-root) — order = search priority.

    `vtag` is the flare_analysis vessel suffix ('' for the default 'json' vessel).
    flare_analysis run dirs are <tag><vtag>; ballooning/firefly run dirs are <tag>.
    """
    fa = f"flare_analysis/{tag}{vtag}"
    fa0 = f"flare_analysis/{tag}"            # fallback without vessel suffix
    return [
        ("Ballooning  $\\lambda_{max}(s)$",
         [f"ballooning/{tag}/{tag}_ballooning_profile.png"]),
        ("Poincare 3x3",
         [f"{fa}/poincare/poincare_3x3.png", f"{fa0}/poincare/poincare_3x3.png"]),
        ("X-point manifolds 3x3",
         [f"{fa}/manifolds/manifolds_3x3.png", f"{fa0}/manifolds/manifolds_3x3.png",
          f"manifolds/{tag}/*manifolds*3x3*.png", f"manifolds/{tag}/*.png"]),
        ("Connection length $L_c$",
         [f"{fa}/connection_length/Lc_*json*.png", f"{fa}/connection_length/Lc_*.png",
          f"{fa0}/connection_length/Lc_*.png"]),
        ("Strike points",
         [f"{fa}/strike_points/strike_points_2d.png", f"{fa0}/strike_points/strike_points_2d.png",
          f"{fa}/strike_points/strike_point_density_3d.png"]),
        ("Field-line trace",
         [f"{fa}/fieldline_trace/fieldline_trace_3d.png", f"{fa0}/fieldline_trace/fieldline_trace_3d.png",
          f"{fa}/fieldline_trace/fieldline_trace_rz.png"]),
        ("Heat flux",
         [f"firefly_analysis/{tag}/heat_load/*.png",
          f"heat_flux/{tag}/*vessel*.png", f"heat_flux/{tag}/mmesh_3x3*.png",
          f"firefly_analysis/{tag}/mmesh_3x3.png"]),
    ]


def ballooning_summary(runs: Path, tag: str) -> str | None:
    f = runs / f"ballooning/{tag}/{tag}_ballooning_summary.json"
    if not f.is_file():
        return None
    try:
        d = json.loads(f.read_text())
    except Exception:
        return None
    unstable = d.get("unstable_surfaces", [])
    lam = d.get("lambda_max_global")
    verdict = "UNSTABLE" if (lam is not None and lam > 0) else "stable"
    lines = [
        f"lambda_max_global = {lam:.3e}  ({verdict})" if lam is not None else "lambda_max_global = n/a",
        f"unstable surfaces : {len(unstable)}",
        f"beta_percent={d.get('beta_percent', d.get('p0', 'n/a'))}  "
        f"mboz={d.get('mboz','?')} nturn={d.get('nturn','?')} ns={d.get('ns','?')}",
    ]
    return "\n".join(lines)


def build_montage(panels: list[tuple[str, Path | None]], title: str,
                  summary: str | None, out_png: Path) -> None:
    n = len(panels) + (1 if summary else 0)
    ncol = 3
    nrow = (n + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 4.2 * nrow))
    axes = axes.ravel()

    for ax, (label, path) in zip(axes, panels):
        ax.set_title(label, fontsize=11)
        ax.axis("off")
        if path is not None and path.is_file():
            try:
                ax.imshow(mpimg.imread(path))
            except Exception as exc:
                ax.text(0.5, 0.5, f"(failed to read)\n{exc}", ha="center", va="center", fontsize=8)
        else:
            ax.text(0.5, 0.5, "not available\n(run this analysis)", ha="center", va="center",
                    fontsize=10, color="0.5",
                    bbox=dict(boxstyle="round", fc="0.95", ec="0.8"))

    idx = len(panels)
    if summary:
        ax = axes[idx]
        ax.axis("off")
        ax.set_title("Ballooning summary", fontsize=11)
        ax.text(0.02, 0.95, summary, ha="left", va="top", family="monospace", fontsize=9)
        idx += 1
    for ax in axes[idx:]:
        ax.axis("off")

    fig.suptitle(f"Standard analysis — {title}", fontsize=15, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    fig.savefig(out_png.with_suffix(".pdf"))
    plt.close(fig)


def write_index_html(panels: list[tuple[str, Path | None]], title: str,
                     summary: str | None, montage: Path, out_html: Path) -> None:
    rows = []
    for label, path in panels:
        if path is not None and path.is_file():
            rel = os.path.relpath(path, out_html.parent)
            rows.append(f'<div class="card"><h3>{html.escape(label)}</h3>'
                        f'<a href="{rel}"><img src="{rel}"></a></div>')
        else:
            rows.append(f'<div class="card missing"><h3>{html.escape(label)}</h3>'
                        f'<p>not available</p></div>')
    summ = f"<pre>{html.escape(summary)}</pre>" if summary else ""
    montage_rel = os.path.relpath(montage, out_html.parent)
    out_html.write_text(f"""<!doctype html><meta charset="utf-8">
<title>Standard analysis — {html.escape(title)}</title>
<style>
 body{{font-family:sans-serif;margin:1.5rem;background:#fafafa}}
 .grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:1rem}}
 .card{{background:#fff;border:1px solid #ddd;border-radius:8px;padding:.6rem}}
 .card img{{width:100%;height:auto;border-radius:4px}}
 .card.missing{{color:#999;border-style:dashed}}
 h1{{margin-bottom:.2rem}} pre{{background:#f4f4f4;padding:.6rem;border-radius:6px}}
</style>
<h1>Standard analysis — {html.escape(title)}</h1>
{summ}
<p><a href="{montage_rel}">combined montage (PNG)</a></p>
<div class="grid">
{os.linesep.join(rows)}
</div>
""")


def main() -> None:
    args = parse_args()
    tag = args.tag or os.path.basename(os.path.dirname(str(Path(args.json).resolve())))
    vtag = "" if args.vessel == "json" else f"_{args.vessel}"
    runs = args.runs_root
    label = args.label or tag
    outdir = args.outdir or (runs / "standard_analysis" / tag)
    outdir.mkdir(parents=True, exist_ok=True)

    panels = [(lbl, first_match(runs, pats)) for lbl, pats in panel_specs(tag, vtag)]
    found = [lbl for lbl, p in panels if p is not None]
    print(f"[standard_analysis] {tag}: {len(found)}/{len(panels)} panels found: {', '.join(found) or 'none'}")

    summary = ballooning_summary(runs, tag)
    montage = outdir / f"standard_analysis_{tag}.png"
    build_montage(panels, label, summary, montage)
    write_index_html(panels, label, summary, montage, outdir / "index.html")
    print(f"Wrote {montage}")
    print(f"Wrote {outdir / 'index.html'}")


if __name__ == "__main__":
    main()
