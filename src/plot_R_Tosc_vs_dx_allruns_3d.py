from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from axion_study import DEFAULT_OUTPUT_ROOT, apply_paper_style, save_figure_pair


RUN_SUMMARY_FILES = (
    "3d_size_dependence_dx1p0_run_summary.csv",
    "3d_study_run_summary.csv",
    "3d_size_dependence_dx4p0_run_summary.csv",
)
MARKERS_BY_L = {24: "o", 32: "s", 40: "^", 48: "D"}
COLORS_BY_DX = {1.0: "#1f77b4", 2.0: "#2ca02c", 4.0: "#d62728", 8.0: "#9467bd"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot R(T_osc) vs Delta x for all saved 3D runs."
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--figure-stem", default="3d_full_dynamics_R_Tosc_vs_dx_allruns")
    parser.add_argument("--data-prefix", default="3d_full_dynamics_R_Tosc_vs_dx_allruns")
    return parser


def load_rows(data_dir: Path) -> Tuple[List[dict], List[Path]]:
    rows_by_key: Dict[Tuple[float, int, int], dict] = {}
    files_read: List[Path] = []

    for name in RUN_SUMMARY_FILES:
        path = data_dir / name
        if not path.exists():
            continue
        files_read.append(path)
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                key = (float(row["dx"]), int(row["L"]), int(row["seed"]))
                if key in rows_by_key:
                    continue
                rows_by_key[key] = {
                    "dx": float(row["dx"]),
                    "L": int(row["L"]),
                    "seed": int(row["seed"]),
                    "shape_label": row["shape_label"],
                    "study_tags": row.get("study_tags", ""),
                    "u_osc": float(row["u_osc"]),
                    "R_uosc": float(row["R_uosc"]),
                }

    rows = sorted(rows_by_key.values(), key=lambda row: (row["dx"], row["L"], row["seed"]))
    return rows, files_read


def write_csv(path: Path, rows: Sequence[dict]) -> None:
    fieldnames = ["dx", "L", "seed", "shape_label", "study_tags", "u_osc", "R_uosc"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: Sequence[dict]) -> List[dict]:
    grouped: Dict[float, List[dict]] = {}
    for row in rows:
        grouped.setdefault(float(row["dx"]), []).append(row)

    summary_rows: List[dict] = []
    for dx in sorted(grouped):
        subset = grouped[dx]
        values = np.array([float(row["R_uosc"]) for row in subset], dtype=float)
        summary_rows.append(
            {
                "dx": dx,
                "nruns": len(subset),
                "L_values": ",".join(str(value) for value in sorted({int(row["L"]) for row in subset})),
                "R_uosc_mean": float(np.mean(values)),
                "R_uosc_std": float(np.std(values)),
            }
        )
    return summary_rows


def write_summary_csv(path: Path, rows: Sequence[dict]) -> None:
    fieldnames = ["dx", "nruns", "L_values", "R_uosc_mean", "R_uosc_std"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def copy_to_top_level(paths: Sequence[Path], output_root: Path) -> None:
    top_level = output_root.parent / "figures"
    top_level.mkdir(parents=True, exist_ok=True)
    for path in paths:
        target = top_level / path.name
        target.write_bytes(path.read_bytes())


def make_plot(rows: Sequence[dict], summary_rows: Sequence[dict], stem: Path) -> List[Path]:
    fig, ax = plt.subplots(figsize=(7.8, 5.4))
    dx_values = sorted({float(row["dx"]) for row in rows})
    dx_to_x = {dx: float(index) for index, dx in enumerate(dx_values)}

    for L in sorted({int(row["L"]) for row in rows}):
        subset = [row for row in rows if int(row["L"]) == L]
        xs = []
        ys = []
        colors = []
        for dx in dx_values:
            dx_rows = [row for row in subset if float(row["dx"]) == dx]
            if not dx_rows:
                continue
            jitter = np.linspace(-0.12, 0.12, len(dx_rows)) if len(dx_rows) > 1 else np.array([0.0])
            for offset, row in zip(jitter, dx_rows):
                xs.append(dx_to_x[dx] + offset)
                ys.append(float(row["R_uosc"]))
                colors.append(COLORS_BY_DX.get(dx, "#444444"))
        ax.scatter(
            xs,
            ys,
            s=54,
            marker=MARKERS_BY_L.get(L, "o"),
            c=colors,
            edgecolors="white",
            linewidths=0.4,
            alpha=0.90,
            label=rf"$L={L}$",
            zorder=2,
        )

    for row in summary_rows:
        dx = float(row["dx"])
        ax.errorbar(
            dx_to_x[dx],
            float(row["R_uosc_mean"]),
            yerr=float(row["R_uosc_std"]),
            fmt="D",
            ms=6.5,
            color="black",
            capsize=4,
            zorder=3,
        )

    ax.set_xticks([dx_to_x[dx] for dx in dx_values], [rf"$\Delta x={dx:g}$" for dx in dx_values])
    ax.set_xlabel(r"$\Delta x$")
    ax.set_ylabel(r"$R(T_{\rm osc})$")
    ax.set_ylim(0.84, 1.005)
    ax.legend(frameon=False, title=r"$L$")
    fig.tight_layout()
    return save_figure_pair(fig, stem)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    apply_paper_style()

    data_dir = args.output_root / "data"
    figures_dir = args.output_root / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    rows, files_read = load_rows(data_dir)
    summary_rows = summarize(rows)

    run_csv = data_dir / f"{args.data_prefix}_runs.csv"
    summary_csv = data_dir / f"{args.data_prefix}_summary.csv"
    write_csv(run_csv, rows)
    write_summary_csv(summary_csv, summary_rows)

    created_paths = make_plot(rows, summary_rows, figures_dir / args.figure_stem)
    copy_to_top_level(created_paths, args.output_root)

    print("\nFiles read:")
    for path in files_read:
        print(f"  {path}")

    print("\nSaved data files:")
    print(f"  {run_csv}")
    print(f"  {summary_csv}")

    print("\nSummary:")
    for row in summary_rows:
        print(
            f"  Delta x={row['dx']:g}: nruns={row['nruns']}, L={row['L_values']}, "
            f"R(T_osc)={row['R_uosc_mean']:.6f} +/- {row['R_uosc_std']:.6f}"
        )

    print("\nSaved figure files:")
    for path in created_paths:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
