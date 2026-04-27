from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from axion_core import wrap_angle
from axion_study import DEFAULT_OUTPUT_ROOT, apply_paper_style, save_figure_pair
from plot_RT_bands_3d import HISTORY_FILES, RUN_SUMMARY_FILES, SUPPLEMENTAL_HISTORY_FILENAME, load_expected_run_specs, load_history_records


DEFAULT_DX_VALUES = (1.0, 4.0)
COLORS = {1.0: "#1f77b4", 4.0: "#d62728"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot Psi(T_osc) and |Psi(T_osc)| for the saved 3D full-dynamics study."
    )
    parser.add_argument("--dx-values", nargs="+", type=float, default=list(DEFAULT_DX_VALUES))
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--figure-stem", default="3d_full_dynamics_Psi_Tosc_scatter_dx1_dx4")
    parser.add_argument("--data-prefix", default="3d_full_dynamics_Psi_Tosc")
    parser.add_argument("--y-max-radians", type=float, default=None)
    return parser


def crossing_u(u: np.ndarray, mu: np.ndarray, target: float = 3.0) -> float:
    above = np.where(mu >= target)[0]
    if above.size == 0:
        return np.nan
    index = int(above[0])
    if index == 0:
        return float(u[0])
    u0, u1 = float(u[index - 1]), float(u[index])
    mu0, mu1 = float(mu[index - 1]), float(mu[index])
    if mu1 == mu0:
        return u1
    frac = (target - mu0) / (mu1 - mu0)
    return float(u0 + frac * (u1 - u0))


def temperature_at_u(u: np.ndarray, T: np.ndarray, u0: float) -> float:
    logT = np.interp(u0, u, np.log(T))
    return float(np.exp(logT))


def phase_at_u(u: np.ndarray, phase: np.ndarray, u0: float) -> float:
    cos_u0 = np.interp(u0, u, np.cos(phase))
    sin_u0 = np.interp(u0, u, np.sin(phase))
    return float(np.angle(cos_u0 + 1j * sin_u0))


def circular_mean_std(values: Sequence[float]) -> tuple[float, float]:
    array = np.array(values, dtype=float)
    mean_phase = float(np.angle(np.mean(np.exp(1j * array))))
    residuals = wrap_angle(array - mean_phase)
    return mean_phase, float(np.sqrt(np.mean(residuals**2)))


def gather_rows(records: Dict[tuple[float, int, int], dict], expected_specs_by_dx: Dict[float, List[tuple[float, int, int]]]) -> List[dict]:
    rows: List[dict] = []
    for dx in sorted(expected_specs_by_dx):
        for spec in expected_specs_by_dx[dx]:
            if spec not in records:
                continue
            record = records[spec]
            u_osc = crossing_u(record["u"], record["mu"], target=3.0)
            psi_osc = phase_at_u(record["u"], record["Psi"], u_osc)
            rows.append(
                {
                    "dx": dx,
                    "L": record["L"],
                    "seed": record["seed"],
                    "shape_label": record["shape_label"],
                    "study_tags": record["study_tags"],
                    "u_osc": u_osc,
                    "T_osc": temperature_at_u(record["u"], record["T"], u_osc),
                    "Psi_osc": psi_osc,
                    "abs_Psi_osc": float(abs(psi_osc)),
                }
            )
    return rows


def summarize_rows(rows: Sequence[dict]) -> List[dict]:
    by_dx: Dict[float, List[dict]] = {}
    for row in rows:
        by_dx.setdefault(float(row["dx"]), []).append(row)

    summary_rows: List[dict] = []
    for dx in sorted(by_dx):
        subset = by_dx[dx]
        psi_values = [float(row["Psi_osc"]) for row in subset]
        abs_values = [float(row["abs_Psi_osc"]) for row in subset]
        psi_mean, psi_std = circular_mean_std(psi_values)
        summary_rows.append(
            {
                "dx": dx,
                "nruns": len(subset),
                "L_values": ",".join(str(value) for value in sorted({int(row["L"]) for row in subset})),
                "Psi_osc_mean": psi_mean,
                "Psi_osc_std": psi_std,
                "abs_Psi_osc_mean": float(np.mean(abs_values)),
                "abs_Psi_osc_std": float(np.std(abs_values)),
            }
        )
    return summary_rows


def write_csv(path: Path, rows: Sequence[dict], fieldnames: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _x_positions(dx_values: Sequence[float]) -> Dict[float, float]:
    return {float(dx): float(index) for index, dx in enumerate(sorted(dx_values))}


def make_figure(
    rows: Sequence[dict],
    summary_rows: Sequence[dict],
    stem: Path,
    y_max_radians: float | None = None,
) -> List[Path]:
    dx_values = sorted({float(row["dx"]) for row in rows})
    xpos = _x_positions(dx_values)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8), constrained_layout=True)

    if y_max_radians is None:
        panel_specs = [
            (axes[0], "Psi_osc", r"$\Psi(T_{\rm osc})$", (-np.pi, np.pi), [-np.pi, -0.5 * np.pi, 0.0, 0.5 * np.pi, np.pi], [r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"]),
            (axes[1], "abs_Psi_osc", r"$|\Psi(T_{\rm osc})|$", (0.0, np.pi), [0.0, 0.5 * np.pi, np.pi], [r"$0$", r"$\pi/2$", r"$\pi$"]),
        ]
    else:
        half = 0.5 * y_max_radians
        panel_specs = [
            (axes[0], "Psi_osc", r"$\Psi(T_{\rm osc})$", (-y_max_radians, y_max_radians), [-y_max_radians, -half, 0.0, half, y_max_radians], [rf"${-y_max_radians:g}$", rf"${-half:g}$", r"$0$", rf"${half:g}$", rf"${y_max_radians:g}$"]),
            (axes[1], "abs_Psi_osc", r"$|\Psi(T_{\rm osc})|$", (0.0, y_max_radians), [0.0, half, y_max_radians], [r"$0$", rf"${half:g}$", rf"${y_max_radians:g}$"]),
        ]

    for ax, key, ylabel, ylim, yticks, yticklabels in panel_specs:
        for dx in dx_values:
            subset = [row for row in rows if float(row["dx"]) == dx]
            values = np.array([float(row[key]) for row in subset], dtype=float)
            jitter = np.linspace(-0.10, 0.10, len(values)) if len(values) > 1 else np.array([0.0])
            x = np.full(len(values), xpos[dx], dtype=float) + jitter
            color = COLORS.get(dx)
            ax.scatter(x, values, s=44, color=color, alpha=0.80, edgecolors="none", zorder=2)

        for row in summary_rows:
            dx = float(row["dx"])
            ymean = float(row["Psi_osc_mean"] if key == "Psi_osc" else row["abs_Psi_osc_mean"])
            ystd = float(row["Psi_osc_std"] if key == "Psi_osc" else row["abs_Psi_osc_std"])
            ax.errorbar(
                xpos[dx],
                ymean,
                yerr=ystd,
                fmt="D",
                ms=6,
                color="black",
                capsize=4,
                zorder=3,
            )

        if key == "Psi_osc":
            ax.axhline(0.0, color="0.45", linewidth=1.0, linestyle="--", zorder=1)
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks, yticklabels)
        ax.set_xticks([xpos[dx] for dx in dx_values], [rf"$\Delta x={dx:g}$" for dx in dx_values])
        ax.set_xlabel(r"$\Delta x$")

    return save_figure_pair(fig, stem)


def copy_to_top_level(paths: Sequence[Path], output_root: Path) -> None:
    top_level = output_root.parent / "figures"
    top_level.mkdir(parents=True, exist_ok=True)
    for path in paths:
        target = top_level / path.name
        target.write_bytes(path.read_bytes())


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    apply_paper_style()

    data_dir = args.output_root / "data"
    figures_dir = args.output_root / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    history_paths = [
        (data_dir / SUPPLEMENTAL_HISTORY_FILENAME) if path.name == SUPPLEMENTAL_HISTORY_FILENAME else (data_dir / path.name)
        for path in HISTORY_FILES
    ]
    summary_paths = [data_dir / path.name for path in RUN_SUMMARY_FILES]

    records, history_files_read = load_history_records(history_paths, args.dx_values)
    expected_specs_by_dx, summary_files_read = load_expected_run_specs(summary_paths, args.dx_values)

    rows = gather_rows(records, expected_specs_by_dx)
    summary_rows = summarize_rows(rows)

    run_csv = data_dir / f"{args.data_prefix}_runs.csv"
    summary_csv = data_dir / f"{args.data_prefix}_summary.csv"
    write_csv(
        run_csv,
        rows,
        ["dx", "L", "seed", "shape_label", "study_tags", "u_osc", "T_osc", "Psi_osc", "abs_Psi_osc"],
    )
    write_csv(
        summary_csv,
        summary_rows,
        ["dx", "nruns", "L_values", "Psi_osc_mean", "Psi_osc_std", "abs_Psi_osc_mean", "abs_Psi_osc_std"],
    )

    created_paths = make_figure(
        rows,
        summary_rows,
        figures_dir / args.figure_stem,
        y_max_radians=args.y_max_radians,
    )
    copy_to_top_level(created_paths, args.output_root)

    print("\nFiles read:")
    for path in history_files_read + summary_files_read:
        print(f"  {path}")

    print("\nSaved data files:")
    print(f"  {run_csv}")
    print(f"  {summary_csv}")

    print("\nSummary:")
    for row in summary_rows:
        print(
            f"  Delta x={row['dx']:g}: nruns={row['nruns']}, L={row['L_values']}, "
            f"Psi(T_osc)={row['Psi_osc_mean']:.4e} +/- {row['Psi_osc_std']:.4e}, "
            f"|Psi(T_osc)|={row['abs_Psi_osc_mean']:.4e} +/- {row['abs_Psi_osc_std']:.4e}"
        )

    print("\nSaved figure files:")
    for path in created_paths:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
