from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from axion_core import AxionModel, run_simulation
from axion_study import DEFAULT_OUTPUT_ROOT, apply_paper_style, save_figure_pair


SIZE_SCAN_SHAPES = ((24, 24, 24), (32, 32, 32), (40, 40, 40), (48, 48, 48))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a focused 3D box-size study at one or more dx values and make R(T_osc) vs box-size figures."
    )
    parser.add_argument("--u-max", type=float, default=4.2)
    parser.add_argument("--du", type=float, default=2e-3)
    parser.add_argument("--store-every", type=int, default=20)
    parser.add_argument("--snapshot-every", type=int, default=1_000_000)
    parser.add_argument("--size-seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--dx-values", nargs="+", type=float, default=[1.0, 4.0])
    parser.add_argument("--Ti", type=float, default=5.0)
    parser.add_argument("--T0", type=float, default=0.15)
    parser.add_argument("--m0", type=float, default=5e-2)
    parser.add_argument("--n", type=float, default=4.0)
    parser.add_argument("--H-ref", dest="H_ref", type=float, default=1.0)
    parser.add_argument("--T-ref", dest="T_ref", type=float, default=1.0)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-prefix", default="3d_size_dependence")
    return parser


def dx_tag(dx: float) -> str:
    return f"{dx:.1f}".replace(".", "p")


def find_u_osc(u: np.ndarray, mu: np.ndarray, target: float = 3.0) -> float:
    idx = np.where(mu >= target)[0]
    if len(idx) == 0:
        return np.nan
    return float(u[idx[0]])


def value_at_u(u: np.ndarray, y: np.ndarray, u0: float) -> float:
    if np.isnan(u0):
        return np.nan
    idx = np.argmin(np.abs(u - u0))
    return float(y[idx])


def ensure_dirs(output_root: Path) -> tuple[Path, Path, Path]:
    data_dir = output_root / "data"
    figures_dir = output_root / "figures"
    top_level_figures = output_root.parent / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    top_level_figures.mkdir(parents=True, exist_ok=True)
    return data_dir, figures_dir, top_level_figures


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run_size_scan_for_dx(args: argparse.Namespace, dx: float) -> tuple[list[dict], list[dict]]:
    model = AxionModel(
        Ti=args.Ti,
        T0=args.T0,
        m0=args.m0,
        n=args.n,
        H_ref=args.H_ref,
        T_ref=args.T_ref,
        dx=dx,
    )

    per_run_rows: list[dict] = []
    summary_rows: list[dict] = []

    for shape in SIZE_SCAN_SHAPES:
        r_uosc_values = []
        u_coh_values = []
        r_final_values = []

        for seed in args.size_seeds:
            print(f"Running 3D case: shape={shape}, dx={dx:g}, seed={seed}")
            hist = run_simulation(
                shape=shape,
                model=model,
                u_max=args.u_max,
                du=args.du,
                seed=seed,
                overdamped=False,
                store_every=args.store_every,
                snapshot_every=args.snapshot_every,
                compute_correlator=False,
                correlator_max_r=None,
            )

            u_osc = find_u_osc(hist["u"], hist["mu"], target=3.0)
            r_uosc = value_at_u(hist["u"], hist["R"], u_osc)
            idx_coh = np.where(hist["R"] >= 0.5)[0]
            u_coh = float(hist["u"][idx_coh[0]]) if len(idx_coh) else np.nan
            r_final = float(hist["R"][-1])

            per_run_rows.append(
                {
                    "dx": dx,
                    "shape_label": f"{shape[0]}x{shape[1]}x{shape[2]}",
                    "L": shape[0],
                    "seed": seed,
                    "u_osc": u_osc,
                    "R_uosc": r_uosc,
                    "u_coh": u_coh,
                    "R_final": r_final,
                }
            )
            r_uosc_values.append(r_uosc)
            u_coh_values.append(u_coh)
            r_final_values.append(r_final)

        summary_rows.append(
            {
                "dx": dx,
                "shape_label": f"{shape[0]}x{shape[1]}x{shape[2]}",
                "L": shape[0],
                "nruns": len(args.size_seeds),
                "R_uosc_mean": float(np.nanmean(r_uosc_values)),
                "R_uosc_std": float(np.nanstd(r_uosc_values)),
                "u_coh_mean": float(np.nanmean(u_coh_values)),
                "u_coh_std": float(np.nanstd(u_coh_values)),
                "R_final_mean": float(np.nanmean(r_final_values)),
                "R_final_std": float(np.nanstd(r_final_values)),
            }
        )

    return per_run_rows, summary_rows


def save_single_dx_plot(summary_rows: list[dict], figures_dir: Path, output_prefix: str, dx: float) -> list[Path]:
    rows = sorted(summary_rows, key=lambda row: row["L"])
    x_values = [row["L"] for row in rows]
    means = [row["R_uosc_mean"] for row in rows]
    stds = [row["R_uosc_std"] for row in rows]

    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.errorbar(x_values, means, yerr=stds, marker="o", capsize=4)
    ax.set_xlabel("Linear box size $L$")
    ax.set_ylabel(r"$R(T_{\rm osc})$")
    ax.set_title(rf"Dependence of $R(T_{{\rm osc}})$ on linear box size, $dx={dx:g}$")
    ax.set_xlim(min(x_values) - 2, max(x_values) + 2)

    stem = figures_dir / f"{output_prefix}_dx{dx_tag(dx)}_R_Tosc_vs_box_size"
    return save_figure_pair(fig, stem)


def save_side_by_side_plot(
    summaries_by_dx: dict[float, list[dict]],
    figures_dir: Path,
    output_prefix: str,
) -> list[Path]:
    dx_values = sorted(summaries_by_dx)
    fig, axes = plt.subplots(1, len(dx_values), figsize=(7.0 * len(dx_values), 5.2), constrained_layout=True)
    if len(dx_values) == 1:
        axes = [axes]

    global_y = []
    for rows in summaries_by_dx.values():
        for row in rows:
            global_y.append(row["R_uosc_mean"] - row["R_uosc_std"])
            global_y.append(row["R_uosc_mean"] + row["R_uosc_std"])
    y_min = min(global_y)
    y_max = max(global_y)
    pad = max(5e-5, 0.15 * (y_max - y_min))

    for ax, dx in zip(axes, dx_values):
        rows = sorted(summaries_by_dx[dx], key=lambda row: row["L"])
        x_values = [row["L"] for row in rows]
        means = [row["R_uosc_mean"] for row in rows]
        stds = [row["R_uosc_std"] for row in rows]

        ax.errorbar(x_values, means, yerr=stds, marker="o", capsize=4)
        ax.set_xlabel("Linear box size $L$")
        ax.set_ylabel(r"$R(T_{\rm osc})$")
        ax.set_title(rf"$dx={dx:g}$")
        ax.set_xlim(min(x_values) - 2, max(x_values) + 2)
        ax.set_ylim(y_min - pad, y_max + pad)

    fig.suptitle(r"Dependence of $R(T_{\rm osc})$ on linear box size")
    stem = figures_dir / f"{output_prefix}_R_Tosc_vs_box_size_side_by_side"
    return save_figure_pair(fig, stem)


def save_overlay_plot(
    summaries_by_dx: dict[float, list[dict]],
    figures_dir: Path,
    output_prefix: str,
) -> list[Path]:
    colors = {1.0: "#1f77b4", 4.0: "#d62728"}
    fig, ax = plt.subplots(figsize=(7.6, 5.4))

    for dx in sorted(summaries_by_dx):
        rows = sorted(summaries_by_dx[dx], key=lambda row: row["L"])
        x_values = [row["L"] for row in rows]
        means = [row["R_uosc_mean"] for row in rows]
        stds = [row["R_uosc_std"] for row in rows]
        ax.errorbar(
            x_values,
            means,
            yerr=stds,
            marker="o",
            capsize=4,
            color=colors.get(dx, None),
            label=rf"$\Delta x = {dx:g}$",
        )

    ax.set_xlabel("Linear box size $L$")
    ax.set_ylabel(r"$R(T_{\rm osc})$")
    ax.set_title(r"Dependence of $R(T_{\rm osc})$ on linear box size")
    ax.set_xlim(22, 50)
    ax.set_ylim(0.92, 1.00)
    ax.legend(frameon=False)

    stem = figures_dir / f"{output_prefix}_R_Tosc_vs_box_size_overlay"
    return save_figure_pair(fig, stem)


def copy_to_top_level(paths: list[Path], top_level_figures: Path) -> None:
    for path in paths:
        target = top_level_figures / path.name
        target.write_bytes(path.read_bytes())


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    apply_paper_style()

    data_dir, figures_dir, top_level_figures = ensure_dirs(args.output_root)
    all_created: list[Path] = []
    summaries_by_dx: dict[float, list[dict]] = {}

    for dx in args.dx_values:
        per_run_rows, summary_rows = run_size_scan_for_dx(args, dx)
        summaries_by_dx[dx] = summary_rows

        data_prefix = f"{args.output_prefix}_dx{dx_tag(dx)}"
        write_csv(
            data_dir / f"{data_prefix}_run_summary.csv",
            per_run_rows,
            ["dx", "shape_label", "L", "seed", "u_osc", "R_uosc", "u_coh", "R_final"],
        )
        write_csv(
            data_dir / f"{data_prefix}_size_scan_summary.csv",
            summary_rows,
            ["dx", "shape_label", "L", "nruns", "R_uosc_mean", "R_uosc_std", "u_coh_mean", "u_coh_std", "R_final_mean", "R_final_std"],
        )
        all_created.extend(save_single_dx_plot(summary_rows, figures_dir, args.output_prefix, dx))

    if len(summaries_by_dx) >= 2:
        all_created.extend(save_side_by_side_plot(summaries_by_dx, figures_dir, args.output_prefix))
        all_created.extend(save_overlay_plot(summaries_by_dx, figures_dir, args.output_prefix))

    copy_to_top_level(all_created, top_level_figures)

    print("\nCreated focused size-dependence figure(s):")
    for path in all_created:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
