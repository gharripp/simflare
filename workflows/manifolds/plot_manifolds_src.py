#!/usr/bin/env python3
"""Plot driver for the src-based X-point manifold engine.

Thin wrapper over plotting.manifold_grid.plot_manifold_grid, reading the grouped
run-dir layout (meta/, poincare/, cross_sections/, fixed_points/). Rendering knobs
come from the environment:
  MANIFOLD_DOT_SIZE   (default 5; try ~0.5-1 to de-blob the dots)
  MANIFOLD_PLOT_LINES (default 0; set 1 to draw s-ordered manifold LINES)
  MANIFOLD_LINE_WIDTH (default 0.6)

Usage:
    python workflows/manifolds/plot_manifolds_src.py <run_dir> [out.png]
"""

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, os.path.join(REPO_ROOT, 'src'))

from plotting.manifold_grid import plot_manifold_grid

run_dir = Path(sys.argv[1])
# Default name: mf_<run-dir-name>_<nseeds>mfns.png. The run-dir name already
# carries the config (and the external-vessel suffix, when one was chosen) from
# the launcher; the nseeds count records the manifold seed density used.
if len(sys.argv) > 2:
    out_path = sys.argv[2]
else:
    _ns = int(os.environ.get("MANIFOLD_NSEEDS", 30))
    out_path = run_dir / f"mf_{run_dir.name}_{_ns}mfns.png"

dot_size = float(os.environ.get("MANIFOLD_DOT_SIZE", 5))
lines = os.environ.get("MANIFOLD_PLOT_LINES", "0").lower() not in ("", "0", "false", "no")
line_width = float(os.environ.get("MANIFOLD_LINE_WIDTH", 0.6))

plot_manifold_grid(run_dir, out_path=out_path, dot_size=dot_size,
                   lines=lines, line_width=line_width)
