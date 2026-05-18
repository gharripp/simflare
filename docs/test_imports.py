#!/usr/bin/env python3
"""
Smoke test for the simflare HPC environment.

Imports the key libraries used across this repo and writes a summary to
test_imports.out in the working directory.  Exit code 0 = all green,
non-zero = at least one import failed (details in the output file).
"""

import sys
import importlib
import socket
import platform
from pathlib import Path

CHECKS = [
    # (import_path, human_label)
    ("numpy",                              "numpy"),
    ("scipy",                              "scipy"),
    ("matplotlib",                         "matplotlib"),
    ("pandas",                             "pandas"),
    ("simsopt",                            "simsopt"),
    ("simsopt._core",                      "simsopt._core"),
    ("simsopt.geo",                        "simsopt.geo"),
    ("simsopt.configs",                    "simsopt.configs"),
    ("flare",                              "flare"),
    ("flare.model",                        "flare.model"),
    ("flare.tasks",                        "flare.tasks"),
    ("flare.mmesh",                        "flare.mmesh"),
    ("moose",                              "moose"),
    ("moose.data",                         "moose.data"),
    ("moose.grids",                        "moose.grids"),
    ("moose.geometry",                     "moose.geometry"),
    ("firefly",                            "firefly"),
    ("firefly.geometry",                   "firefly.geometry"),
    ("firefly.tasks",                      "firefly.tasks"),
]

def check_imports():
    results = []
    for mod_path, label in CHECKS:
        try:
            mod = importlib.import_module(mod_path)
            version = getattr(mod, "__version__", "n/a")
            results.append((label, True, version, None))
        except Exception as exc:
            results.append((label, False, None, str(exc)))
    return results

def main():
    results = check_imports()

    passed = [r for r in results if r[1]]
    failed = [r for r in results if not r[1]]

    lines = []
    lines.append("=" * 60)
    lines.append(f"simflare import smoke test")
    lines.append(f"host    : {socket.gethostname()}")
    lines.append(f"python  : {sys.version.split()[0]}  ({sys.executable})")
    lines.append(f"platform: {platform.platform()}")
    lines.append("=" * 60)
    lines.append("")
    lines.append(f"{'Library':<30} {'Status':<8} {'Version'}")
    lines.append("-" * 60)
    for label, ok, version, err in results:
        status = "OK" if ok else "FAIL"
        detail = version if ok else f"  -> {err}"
        lines.append(f"{label:<30} {status:<8} {detail}")

    lines.append("")
    lines.append(f"Result: {len(passed)}/{len(results)} imports succeeded")
    if failed:
        lines.append(f"Failed: {', '.join(r[0] for r in failed)}")
    else:
        lines.append("All imports succeeded.")
    lines.append("=" * 60)

    report = "\n".join(lines)
    print(report)

    out_path = Path("test_imports.out")
    out_path.write_text(report + "\n")
    print(f"\nReport written to {out_path.resolve()}")

    sys.exit(0 if not failed else 1)

if __name__ == "__main__":
    main()
