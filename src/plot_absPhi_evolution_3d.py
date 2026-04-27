from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from axion_study import DEFAULT_OUTPUT_ROOT, apply_paper_style, save_figure_pair
from plot_RT_bands_3d import HISTORY_FILES, RUN_SUMMARY_FILES, SUPPLEMENTAL_HISTORY_FILENAME, load_expected_run_specs, load_history_records


DEFAULT_DX_VALUES = (1.0, 4.0)
COLORS = {1.0: "#1f77b4", 4.0: "#d62728"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot the evolution of |Phi(T)| for all saved 3D runs."
    )
    parser.add_argument("--dx-values", nargs="+", type=float, default=list(DEFAULT_DX_VALUES))
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-stem", default="3d_full_dynamics_absPhi_evolution_allruns_dx1_dx4")
    parser.add_argument("--y-max", type=float, default=0.05)
    return parser


def common_u_grid(records: Sequence[dict]) -> np.ndarray:
    u_start = max(float(record["u"][0]) for record in records)
    u_stop = min(float(record["u"][-1]) for record in records)
    npoints = max(len(record["u"]) for record in records)
    return np.linspace(u_start, u_stop, npoints)


def interpolate_abs_phase_mean(records: Sequence[dict]) -> tuple[np.ndarray, np.ndarray]:
    grid = common_u_grid(records)
    values = []
    for record in records:
        phase_abs = np.abs(record["Psi"])
        values.append(np.interp(grid, record["u"], phase_abs))
    values_array = np.array(values, dtype=float)
    logT = np.interp(grid, records[0]["u"], np.log(records[0]["T"]))
    return np.exp(logT), np.mean(values_array, axis=0)


def copy_to_top_level(paths: Sequence[Path], output_root: Path) -> None:
    top_level = output_root.parent / "figures"
    top_level.mkdir(parents=True, exist_ok=True)
    for path in paths:
        target = top_level / path.name
        target.write_bytes(path.read_bytes())


def make_plot(records_by_dx: Dict[float, List[dict]], stem: Path, y_max: float) -> List[Path]:
    fig, ax = plt.subplots(figsize=(8.0, 5.4))

    for dx in sorted(records_by_dx):
        color = COLORS.get(dx)
        records = records_by_dx[dx]
        for record in records:
            ax.plot(
                record["T"],
                np.abs(record["Psi"]),
                color=color,
                alpha=0.20,
                linewidth=0.8,
                marker="o",
                markersize=1.4,
                markeredgewidth=0.0,
            )

        mean_T, mean_abs_phase = interpolate_abs_phase_mean(records)
        ax.plot(
            mean_T,
            mean_abs_phase,
            color=color,
            linewidth=2.6,
            label=rf"$\Delta x={dx:g}$",
            zorder=3,
        )

    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel(r"$T$")
    ax.set_ylabel(r"$|\Phi(T)|$")
    ax.set_ylim(0.0, y_max)
    ax.legend(frameon=False, loc="upper left")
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

    history_paths = [
        (data_dir / SUPPLEMENTAL_HISTORY_FILENAME) if path.name == SUPPLEMENTAL_HISTORY_FILENAME else (data_dir / path.name)
        for path in HISTORY_FILES
    ]
    summary_paths = [data_dir / path.name for path in RUN_SUMMARY_FILES]

    records, history_files_read = load_history_records(history_paths, args.dx_values)
    expected_specs_by_dx, summary_files_read = load_expected_run_specs(summary_paths, args.dx_values)

    records_by_dx: Dict[float, List[dict]] = {}
    for dx in sorted({float(dx) for dx in args.dx_values}):
        specs = expected_specs_by_dx.get(dx, [])
        group_records = [records[spec] for spec in specs if spec in records]
        if len(group_records) != len(specs):
            raise SystemExit(f"Incomplete histories for dx={dx:g}: found {len(group_records)} of {len(specs)} runs.")
        records_by_dx[dx] = group_records

    created_paths = make_plot(records_by_dx, figures_dir / args.output_stem, y_max=args.y_max)
    copy_to_top_level(created_paths, args.output_root)

    print("\nFiles read:")
    for path in history_files_read + summary_files_read:
        print(f"  {path}")

    print("\nRuns used:")
    for dx in sorted(records_by_dx):
        L_values = ",".join(str(record["L"]) for record in sorted(records_by_dx[dx], key=lambda item: (item["L"], item["seed"])))
        print(f"  Delta x={dx:g}: nruns={len(records_by_dx[dx])}, L-seed entries={L_values}")

    print("\nSaved figure files:")
    for path in created_paths:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
