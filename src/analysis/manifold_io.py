"""Shared run-directory layout for the X-point manifold workflow.

A single source of truth for where each kind of output file lives, so the
tracing writers (`analysis.manifold_tracing`) and the plotter
(`plotting.manifold_grid`) can never drift apart.  Files are grouped by kind into
subfolders; plots / the copied JSON / SLURM logs stay at the run-dir top level.

Layout::

    <run>/  <config>.json  xs_<config>.png  slurm_*.{out,err}
      meta/           xpoint.txt phis.txt xpoint_type.txt legs.txt parabolic_cusp.txt
      poincare/       poincare_interior_<i>.txt  poincare_{top,bot}_<i>_<k>.txt
      cross_sections/ surface_cross_<i>.txt  vessel_cross_<i>.txt
      fixed_points/   fixed_points_<i>.txt
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class ManifoldPaths:
    """Resolve the grouped sub-directory paths under a manifold run directory."""
    root: Path

    def __init__(self, root: str | Path):
        self.root = Path(root)

    # ── grouped subdirectories ────────────────────────────────────────────────
    @property
    def meta(self) -> Path:
        return self.root / 'meta'

    @property
    def poincare(self) -> Path:
        return self.root / 'poincare'

    @property
    def cross_sections(self) -> Path:
        return self.root / 'cross_sections'

    @property
    def fixed_points(self) -> Path:
        return self.root / 'fixed_points'

    def ensure(self) -> 'ManifoldPaths':
        """Create the run dir and every grouped subdirectory; return self."""
        for d in (self.root, self.meta, self.poincare,
                  self.cross_sections, self.fixed_points):
            d.mkdir(parents=True, exist_ok=True)
        return self

    # ── individual file paths (writer + reader agree via these) ───────────────
    def xpoint(self) -> Path:        return self.meta / 'xpoint.txt'
    def phis(self) -> Path:          return self.meta / 'phis.txt'
    def xpoint_type(self) -> Path:   return self.meta / 'xpoint_type.txt'
    def legs(self) -> Path:          return self.meta / 'legs.txt'
    def parabolic_cusp(self) -> Path:return self.meta / 'parabolic_cusp.txt'

    def interior(self, i: int) -> Path:
        return self.poincare / f'poincare_interior_{i}.txt'

    def manifold(self, xp: str, i: int, k: int) -> Path:
        return self.poincare / f'poincare_{xp}_{i}_{k}.txt'

    def surface_cross(self, i: int) -> Path:
        return self.cross_sections / f'surface_cross_{i}.txt'

    def vessel_cross(self, i: int) -> Path:
        return self.cross_sections / f'vessel_cross_{i}.txt'

    def fixed_points_at(self, i: int) -> Path:
        return self.fixed_points / f'fixed_points_{i}.txt'
