"""Read Mercier ideal-MHD stability data from a VMEC ``wout`` NetCDF file.

VMEC writes the Mercier criterion and its four contributions on the half-mesh:

    DMerc = DShear + DWell + DCurr + DGeod

The configuration is Mercier-stable on a surface when ``DMerc > 0``. This module
extracts the per-surface profiles, writes a tidy CSV, and returns scalar summaries
(the minimum DMerc over the analysed interior surfaces) for the scaling study.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import netCDF4 as nc

MERCIER_KEYS = ("DMerc", "DShear", "DWell", "DCurr", "DGeod")


def read_mercier(wout: str | Path, s_min: float = 0.1, s_max: float = 0.95) -> dict:
    """Return Mercier profiles and summary scalars from a VMEC ``wout`` file.

    Parameters
    ----------
    wout : path to the VMEC wout NetCDF file.
    s_min, s_max : interior flux-surface window over which to summarise. The axis
        and edge surfaces are excluded by default because DMerc is singular/noisy
        at s=0 and s=1.

    Returns
    -------
    dict with:
        s            : normalized toroidal flux of the analysed surfaces (1D)
        DMerc, ...   : the five Mercier arrays on those surfaces (1D each)
        min_DMerc    : minimum DMerc over the window (negative => Mercier-unstable)
        n_unstable   : number of analysed surfaces with DMerc < 0
        mercier_stable : bool, True if min_DMerc >= 0
    """
    wout = Path(wout)
    with nc.Dataset(wout) as ds:
        ns = int(ds["ns"][:])
        # Mercier arrays are length ns, defined on the half mesh (index 0 unused).
        arrays = {k: np.asarray(ds[k][:]).ravel() for k in MERCIER_KEYS}

    # Half-mesh radial coordinate s_j = (j-0.5)/(ns-1) for j=1..ns-1; index 0 padded.
    s_full = (np.arange(ns) - 0.5) / (ns - 1)
    mask = (s_full >= s_min) & (s_full <= s_max)

    s = s_full[mask]
    out = {"s": s}
    for k in MERCIER_KEYS:
        out[k] = arrays[k][mask]

    dmerc = out["DMerc"]
    finite = np.isfinite(dmerc)
    out["min_DMerc"] = float(np.min(dmerc[finite])) if finite.any() else float("nan")
    out["n_unstable"] = int(np.sum(dmerc[finite] < 0.0))
    out["mercier_stable"] = bool(np.isfinite(out["min_DMerc"]) and out["min_DMerc"] >= 0.0)
    return out


def write_mercier_csv(result: dict, csv_path: str | Path) -> Path:
    """Write the per-surface Mercier profiles to CSV."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["s", *MERCIER_KEYS]
    with csv_path.open("w") as f:
        f.write(",".join(cols) + "\n")
        for i in range(len(result["s"])):
            f.write(",".join(f"{result[c][i]:.12e}" for c in cols) + "\n")
    return csv_path


def main() -> None:
    import argparse
    import json

    p = argparse.ArgumentParser(description="Summarise Mercier stability from a VMEC wout.")
    p.add_argument("wout", help="VMEC wout NetCDF file")
    p.add_argument("--csv", default=None, help="Optional path to write per-surface CSV")
    p.add_argument("--s-min", type=float, default=0.1)
    p.add_argument("--s-max", type=float, default=0.95)
    args = p.parse_args()

    res = read_mercier(args.wout, s_min=args.s_min, s_max=args.s_max)
    if args.csv:
        write_mercier_csv(res, args.csv)
        print(f"Wrote {args.csv}")
    summary = {
        "wout": str(args.wout),
        "min_DMerc": res["min_DMerc"],
        "n_unstable": res["n_unstable"],
        "mercier_stable": res["mercier_stable"],
        "n_surfaces": len(res["s"]),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
