from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from axion_study import DEFAULT_OUTPUT_ROOT, apply_paper_style, save_figure_pair


SUMMARY_FILENAME = "3d_full_dynamics_R_Tosc_vs_dx_allruns_summary.csv"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot interpolated central values of R(T_osc) vs Delta x from saved 3D summaries."
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-stem", default="3d_full_dynamics_R_Tosc_vs_dx_interpolated")
    parser.add_argument("--y-min", type=float, default=0.75)
    parser.add_argument("--y-max", type=float, default=1.0)
    parser.add_argument("--linear-x", action="store_true")
    return parser


def load_summary_rows(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = []
        for row in reader:
            rows.append(
                {
                    "dx": float(row["dx"]),
                    "nruns": int(row["nruns"]),
                    "L_values": row["L_values"],
                    "R_uosc_mean": float(row["R_uosc_mean"]),
                    "R_uosc_std": float(row["R_uosc_std"]),
                }
            )
    rows.sort(key=lambda row: row["dx"])
    return rows


def pchip_slopes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h = np.diff(x)
    delta = np.diff(y) / h
    n = len(x)
    d = np.zeros(n, dtype=float)

    if n == 2:
        d[:] = delta[0]
        return d

    for k in range(1, n - 1):
        if delta[k - 1] == 0.0 or delta[k] == 0.0 or np.sign(delta[k - 1]) != np.sign(delta[k]):
            d[k] = 0.0
        else:
            w1 = 2.0 * h[k] + h[k - 1]
            w2 = h[k] + 2.0 * h[k - 1]
            d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])

    d0 = ((2.0 * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / (h[0] + h[1])
    if np.sign(d0) != np.sign(delta[0]):
        d0 = 0.0
    elif np.sign(delta[0]) != np.sign(delta[1]) and abs(d0) > abs(3.0 * delta[0]):
        d0 = 3.0 * delta[0]
    d[0] = d0

    dn = ((2.0 * h[-1] + h[-2]) * delta[-1] - h[-1] * delta[-2]) / (h[-1] + h[-2])
    if np.sign(dn) != np.sign(delta[-1]):
        dn = 0.0
    elif np.sign(delta[-1]) != np.sign(delta[-2]) and abs(dn) > abs(3.0 * delta[-1]):
        dn = 3.0 * delta[-1]
    d[-1] = dn
    return d


def pchip_interpolate(x: np.ndarray, y: np.ndarray, x_new: np.ndarray) -> np.ndarray:
    d = pchip_slopes(x, y)
    y_new = np.empty_like(x_new, dtype=float)

    for i, value in enumerate(x_new):
        if value <= x[0]:
            k = 0
        elif value >= x[-1]:
            k = len(x) - 2
        else:
            k = np.searchsorted(x, value) - 1

        h = x[k + 1] - x[k]
        t = (value - x[k]) / h
        h00 = (2.0 * t**3) - (3.0 * t**2) + 1.0
        h10 = (t**3) - (2.0 * t**2) + t
        h01 = (-2.0 * t**3) + (3.0 * t**2)
        h11 = (t**3) - (t**2)
        y_new[i] = (
            h00 * y[k]
            + h10 * h * d[k]
            + h01 * y[k + 1]
            + h11 * h * d[k + 1]
        )

    return y_new


def copy_to_top_level(paths: Sequence[Path], output_root: Path) -> None:
    top_level = output_root.parent / "figures"
    top_level.mkdir(parents=True, exist_ok=True)
    for path in paths:
        target = top_level / path.name
        target.write_bytes(path.read_bytes())


def make_plot(rows: Sequence[dict], stem: Path, y_min: float, y_max: float, linear_x: bool = False) -> List[Path]:
    dx = np.array([row["dx"] for row in rows], dtype=float)
    y = np.array([row["R_uosc_mean"] for row in rows], dtype=float)
    yerr = np.array([row["R_uosc_std"] for row in rows], dtype=float)

    if linear_x:
        x_dense = np.linspace(dx.min(), dx.max(), 300)
        y_dense = pchip_interpolate(dx, y, x_dense)
    else:
        x_log = np.log10(dx)
        x_dense_log = np.linspace(x_log.min(), x_log.max(), 300)
        y_dense = pchip_interpolate(x_log, y, x_dense_log)
        x_dense = 10.0 ** x_dense_log

    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    ax.plot(x_dense, y_dense, color="#1f77b4", linewidth=2.4)
    ax.errorbar(dx, y, yerr=yerr, fmt="o", color="#1f77b4", capsize=4, ms=6.5)

    if not linear_x:
        ax.set_xscale("log")
    ax.set_xlabel(r"$\Delta x$")
    ax.set_ylabel(r"$R(T_{\rm osc})$")
    ax.set_ylim(y_min, y_max)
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

    summary_path = data_dir / SUMMARY_FILENAME
    rows = load_summary_rows(summary_path)
    created_paths = make_plot(
        rows,
        figures_dir / args.output_stem,
        y_min=args.y_min,
        y_max=args.y_max,
        linear_x=args.linear_x,
    )
    copy_to_top_level(created_paths, args.output_root)

    print("\nFiles read:")
    print(f"  {summary_path}")

    print("\nCentral values:")
    for row in rows:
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
