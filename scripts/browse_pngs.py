#!/usr/bin/env python3
"""
Device browser for folders like:

output/
  margin=0p10_well=0.0_Z=0_onvessel=0_distance=0_configID=2/
      xs_output_margin=0p10_well=0.0_Z=0_onvessel=0_distance=0_configID=2.png
      scene_top.png
      scene_left.png

logs/
  margin=0p10_well=0.0_Z=0_onvessel=0_distance=0_configID=2.nonQS

Features:
- Recursively finds device folders containing either xs*.png or scene_top.png / scene_left.png
- Reads nonQS values from a separate logs/ tree by matching the device folder name
- Computes quasisymmetry error (%) = 100 * sqrt(nonQS)
- Removes devices with quasisymmetry error > 20%
- Sorts devices by increasing nonQS
- Uses mouse-resizable table columns
- Uses a draggable splitter between the device table and the image panel
- Displays:
    * xs PNG on the left
    * scene_top.png stacked on the upper-right
    * scene_left.png stacked on the lower-right

Dependencies:
    pip install matplotlib pillow
"""

from __future__ import annotations

import math
import os
import re
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


PARAM_KEYS = ["margin", "well", "onvessel", "distance", "configID"]
MAX_QS_ERROR_PCT = 20.0


def parse_folder_params(folder_name: str) -> dict[str, str]:
    params = {}
    for part in folder_name.split("_"):
        if "=" in part:
            k, v = part.split("=", 1)
            params[k] = v
    return params


def extract_first_float(text: str) -> float:
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)
    if not m:
        raise ValueError("No numeric value found")
    return float(m.group(0))


def find_logs_dirs(root: Path) -> list[Path]:
    dirs: list[Path] = []

    for candidate in [root / "logs", root.parent / "logs"]:
        if candidate.exists() and candidate.is_dir() and candidate not in dirs:
            dirs.append(candidate)

    for p in root.rglob("logs"):
        if p.is_dir() and p not in dirs:
            dirs.append(p)

    return dirs


def build_nonqs_index(root: Path) -> dict[str, Path]:
    """
    Map device basename -> .nonQS path by scanning logs directories.
    Assumes files are named like:
        margin=..._configID=2.nonQS
    """
    index: dict[str, Path] = {}
    for logs_dir in find_logs_dirs(root):
        for p in logs_dir.rglob("*.nonQS"):
            stem = p.stem
            if stem not in index:
                index[stem] = p
    return index


def read_nonqs_value(folder_name: str, nonqs_index: dict[str, Path]) -> float | None:
    p = nonqs_index.get(folder_name)
    if p is None or not p.exists():
        return None

    try:
        raw = p.read_text().strip()
        if not raw:
            return None
        return extract_first_float(raw)
    except Exception:
        return None


def find_candidate_folders(root: Path) -> list[dict]:
    """
    A folder is included if it contains at least one of:
      - xs*.png
      - scene_top.png
      - scene_left.png

    Devices whose computed quasisymmetry error exceeds 20% are excluded.
    """
    nonqs_index = build_nonqs_index(root)
    candidates = []

    for dirpath, _, filenames in os.walk(root):
        folder = Path(dirpath)
        files = [folder / f for f in filenames]

        xs_pngs = sorted(
            [p for p in files if p.suffix.lower() == ".png" and p.name.startswith("xs")]
        )
        scene_top = folder / "scene_top.png"
        scene_left = folder / "scene_left.png"

        has_any_relevant_png = bool(xs_pngs) or scene_top.exists() or scene_left.exists()
        if not has_any_relevant_png:
            continue

        params = parse_folder_params(folder.name)
        nonqs = read_nonqs_value(folder.name, nonqs_index)
        qs_error_pct = None if nonqs is None or nonqs < 0 else 100.0 * math.sqrt(nonqs)

        # Drop devices with quasisymmetry error > 20%.
        if qs_error_pct is not None and qs_error_pct > MAX_QS_ERROR_PCT:
            continue

        candidates.append(
            {
                "path": folder,
                "name": folder.name,
                "params": params,
                "xs_png": xs_pngs[0] if xs_pngs else None,
                "scene_top": scene_top if scene_top.exists() else None,
                "scene_left": scene_left if scene_left.exists() else None,
                "nonqs": nonqs,
                "qs_error_pct": qs_error_pct,
            }
        )

    candidates.sort(
        key=lambda r: (
            r["nonqs"] is None,
            r["nonqs"] if r["nonqs"] is not None else float("inf"),
            r["name"],
        )
    )
    return candidates


def unique_sorted_values(records: list[dict], key: str) -> list[str]:
    vals = {r["params"].get(key) for r in records if r["params"].get(key) is not None}
    return sorted(vals, key=lambda x: (len(x), x))


class ImageBrowserApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Device Browser")
        self.geometry("1700x920")

        self.root_dir = tk.StringVar(value="")
        self.status_var = tk.StringVar(value="Choose a root folder to scan.")

        self.records: list[dict] = []
        self.filtered_records: list[dict] = []

        self.param_vars: dict[str, tk.StringVar] = {}
        self.count_labels: dict[str, ttk.Label] = {}
        self.comboboxes: dict[str, ttk.Combobox] = {}

        self._build_ui()

    def _build_ui(self):
        top = ttk.Frame(self, padding=10)
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(top, text="Choose Root Folder", command=self.choose_root).pack(
            side=tk.LEFT
        )
        ttk.Label(top, textvariable=self.root_dir).pack(side=tk.LEFT, padx=10)
        ttk.Label(top, textvariable=self.status_var).pack(side=tk.RIGHT)

        self.filters_frame = ttk.LabelFrame(self, text="Filters", padding=10)
        self.filters_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=5)

        button_row = ttk.Frame(self, padding=(10, 0, 10, 10))
        button_row.pack(side=tk.TOP, fill=tk.X)
        ttk.Button(button_row, text="Apply Filter", command=self.apply_filter).pack(
            side=tk.LEFT
        )
        ttk.Button(button_row, text="Clear Filter", command=self.clear_filter).pack(
            side=tk.LEFT, padx=8
        )

        main = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        main.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        left_panel = ttk.Frame(main, padding=10)
        right_panel = ttk.Frame(main, padding=10)
        main.add(left_panel, weight=1)
        main.add(right_panel, weight=3)

        ttk.Label(left_panel, text="Available devices").pack(anchor="w")

        table_frame = ttk.Frame(left_panel)
        table_frame.pack(fill=tk.BOTH, expand=True)

        self.device_table = ttk.Treeview(
            table_frame,
            columns=("device", "qs_error"),
            show="headings",
            height=28,
        )
        self.device_table.heading("device", text="Device")
        self.device_table.heading("qs_error", text="Quasisymmetry error (%)")

        # Mouse-resizable columns: drag the header separators.
        self.device_table.column(
            "device", width=280, minwidth=120, anchor="w", stretch=True
        )
        self.device_table.column(
            "qs_error", width=170, minwidth=110, anchor="e", stretch=True
        )

        yscroll = ttk.Scrollbar(
            table_frame, orient="vertical", command=self.device_table.yview
        )
        self.device_table.configure(yscrollcommand=yscroll.set)

        self.device_table.grid(row=0, column=0, sticky="nsew")
        yscroll.grid(row=0, column=1, sticky="ns")
        table_frame.columnconfigure(0, weight=1)
        table_frame.rowconfigure(0, weight=1)

        self.device_table.bind("<<TreeviewSelect>>", self.on_folder_select)

        # 2x2 panel with xs on the left spanning both rows,
        # and the scene images stacked vertically on the right.
        self.fig = plt.figure(figsize=(14, 6))
        gs = self.fig.add_gridspec(2, 2, width_ratios=[1.7, 1.0], wspace=0.08, hspace=0.18)

        self.ax_xs = self.fig.add_subplot(gs[:, 0])
        self.ax_scene_top = self.fig.add_subplot(gs[0, 1])
        self.ax_scene_left = self.fig.add_subplot(gs[1, 1])

        self.axes = [self.ax_xs, self.ax_scene_top, self.ax_scene_left]
        for ax in self.axes:
            ax.axis("off")

        self.canvas = FigureCanvasTkAgg(self.fig, master=right_panel)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self._show_empty_plot("Load a folder to begin")

    def choose_root(self):
        path = filedialog.askdirectory(title="Select root folder")
        if not path:
            return

        self.root_dir.set(path)
        root = Path(path)

        if not root.exists():
            messagebox.showerror("Error", f"Folder does not exist:\n{root}")
            return

        self.status_var.set("Scanning...")
        self.update_idletasks()

        self.records = find_candidate_folders(root)
        if not self.records:
            self.status_var.set("No matching folders found.")
            self._clear_filters()
            self._populate_table([])
            self._show_empty_plot(
                "No folders contain xs or scene PNGs,\nor all devices exceed 20% quasisymmetry error"
            )
            return

        self._build_filters()
        self.apply_filter()

    def _build_filters(self):
        for child in self.filters_frame.winfo_children():
            child.destroy()

        self.param_vars.clear()
        self.count_labels.clear()
        self.comboboxes.clear()

        all_keys = []
        for k in PARAM_KEYS:
            if any(k in r["params"] for r in self.records):
                all_keys.append(k)

        extra_keys = sorted(
            {
                k
                for r in self.records
                for k in r["params"].keys()
                if k not in all_keys
            }
        )
        all_keys.extend(extra_keys)

        for i, key in enumerate(all_keys):
            col = ttk.Frame(self.filters_frame, padding=(5, 0, 5, 0))
            col.grid(row=0, column=i, sticky="nsew")
            self.filters_frame.columnconfigure(i, weight=1)

            ttk.Label(col, text=key).pack(anchor="w")

            values = ["Any"] + unique_sorted_values(self.records, key)
            var = tk.StringVar(value="Any")
            cb = ttk.Combobox(
                col,
                textvariable=var,
                values=values,
                state="readonly",
                width=max(10, min(22, max(len(v) for v in values))),
            )
            cb.pack(fill=tk.X, pady=(2, 2))

            count_label = ttk.Label(col, text="0 matching folders", foreground="#555")
            count_label.pack(anchor="w")

            self.param_vars[key] = var
            self.count_labels[key] = count_label
            self.comboboxes[key] = cb

    def _clear_filters(self):
        self.param_vars.clear()
        self.count_labels.clear()
        self.comboboxes.clear()
        for child in self.filters_frame.winfo_children():
            child.destroy()

    def clear_filter(self):
        for var in self.param_vars.values():
            var.set("Any")
        self.apply_filter()

    def apply_filter(self):
        if not self.records:
            return

        selected = {k: v.get() for k, v in self.param_vars.items()}

        filtered = []
        for r in self.records:
            ok = True
            for key, choice in selected.items():
                if choice == "Any":
                    continue
                if r["params"].get(key) != choice:
                    ok = False
                    break
            if ok:
                filtered.append(r)

        filtered.sort(
            key=lambda r: (
                r["nonqs"] is None,
                r["nonqs"] if r["nonqs"] is not None else float("inf"),
                r["name"],
            )
        )
        self.filtered_records = filtered

        self._populate_table(self.filtered_records)
        self.status_var.set(f"{len(self.filtered_records)} matching folder(s).")

        for label in self.count_labels.values():
            label.config(text=f"{len(self.filtered_records)} matching folders")

        if self.filtered_records:
            first = self.device_table.get_children()[0]
            self.device_table.selection_set(first)
            self.device_table.focus(first)
            self.show_record(self.filtered_records[0])
        else:
            self._show_empty_plot("No folders match the current filter")

    def _populate_table(self, records: list[dict]):
        for row in self.device_table.get_children():
            self.device_table.delete(row)

        for r in records:
            qs_error = r["qs_error_pct"]
            qs_str = "NA" if qs_error is None else f"{qs_error:.6g}"

            self.device_table.insert(
                "",
                "end",
                iid=str(r["path"]),
                values=(r["name"], qs_str),
            )

    def on_folder_select(self, event=None):
        sel = self.device_table.selection()
        if not sel:
            return

        selected_path = sel[0]
        record = next(
            (r for r in self.filtered_records if str(r["path"]) == selected_path),
            None,
        )
        if record is None:
            return

        self.show_record(record)

    def _show_image_or_missing(self, ax, p: Path | None, title: str):
        ax.clear()
        ax.axis("off")
        ax.set_title(title, fontsize=10)

        if p is None or not Path(p).exists():
            ax.text(
                0.5,
                0.5,
                "Missing",
                ha="center",
                va="center",
                fontsize=14,
                transform=ax.transAxes,
            )
            return

        try:
            img = plt.imread(str(p))
            ax.imshow(img)
        except Exception as e:
            ax.text(
                0.5,
                0.5,
                f"Failed to load\n{p.name}\n\n{e}",
                ha="center",
                va="center",
                fontsize=10,
                transform=ax.transAxes,
            )

    def show_record(self, record: dict):
        # xs on the left, scenes stacked on the right.
        self._show_image_or_missing(
            self.ax_xs,
            record["xs_png"],
            record["xs_png"].name if record["xs_png"] is not None else "xs*.png",
        )
        self._show_image_or_missing(
            self.ax_scene_top,
            record["scene_top"],
            "scene_top.png",
        )
        self._show_image_or_missing(
            self.ax_scene_left,
            record["scene_left"],
            "scene_left.png",
        )

        self.fig.suptitle(str(record["path"]), fontsize=11)
        self.fig.tight_layout()
        self.canvas.draw_idle()

    def _show_empty_plot(self, message: str):
        for ax in self.axes:
            ax.clear()
            ax.axis("off")
            ax.text(
                0.5,
                0.5,
                message,
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
        self.fig.suptitle("")
        self.fig.tight_layout()
        self.canvas.draw_idle()


def main():
    app = ImageBrowserApp()
    app.mainloop()


if __name__ == "__main__":
    main()
