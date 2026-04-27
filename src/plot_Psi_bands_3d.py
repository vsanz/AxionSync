from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from axion_core import wrap_angle
from axion_study import DEFAULT_OUTPUT_ROOT, apply_paper_style, save_figure_pair
from plot_RT_bands_3d import (
    HISTORY_FILES,
    RUN_SUMMARY_FILES,
    SUPPLEMENTAL_HISTORY_FILENAME,
    crossing_temperature,
    load_expected_run_specs,
    load_history_records,
)


DEFAULT_DX_VALUES = (1.0, 4.0)
COLORS = {1.0: "#1f77b4", 4.0: "#d62728"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot paper-ready Psi(T) bands for the saved 3D full-dynamics study."
    )
    parser.add_argument("--dx-values", nargs="+", type=float, default=list(DEFAULT_DX_VALUES))
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-stem", default="3d_full_dynamics_Psi_bands_dx1_dx4")
    parser.add_argument("--sigma-multiplier", type=float, default=1.0)
    parser.add_argument("--absolute-value", action="store_true")
    return parser


def common_u_grid(records: Sequence[dict]) -> np.ndarray:
    u_start = max(float(record["u"][0]) for record in records)
    u_stop = min(float(record["u"][-1]) for record in records)
    npoints = max(len(record["u"]) for record in records)
    return np.linspace(u_start, u_stop, npoints)


def interpolate_phase_group(records: Sequence[dict], absolute_value: bool = False) -> dict:
    grid = common_u_grid(records)
    phases = []
    T_grid = None
    T_osc_values = []

    for record in records:
        cos_interp = np.interp(grid, record["u"], np.cos(record["Psi"]))
        sin_interp = np.interp(grid, record["u"], np.sin(record["Psi"]))
        phase_interp = np.angle(cos_interp + 1j * sin_interp)
        phases.append(phase_interp)

        if T_grid is None:
            logT = np.interp(grid, record["u"], np.log(record["T"]))
            T_grid = np.exp(logT)

        T_osc_values.append(crossing_temperature(record["u"], record["mu"], record["T"]))

    phase_array = np.array(phases, dtype=float)
    if absolute_value:
        abs_phase = np.abs(wrap_angle(phase_array))
        mean_phase = np.mean(abs_phase, axis=0)
        phase_std = np.std(abs_phase, axis=0)
    else:
        mean_phase = np.angle(np.mean(np.exp(1j * phase_array), axis=0))
        residuals = wrap_angle(phase_array - mean_phase[None, :])
        phase_std = np.sqrt(np.mean(residuals**2, axis=0))

    return {
        "T": T_grid,
        "Psi_mean": mean_phase,
        "Psi_std": phase_std,
        "T_osc": float(np.nanmean(np.array(T_osc_values, dtype=float))),
        "nruns": len(records),
        "L_values": sorted({record["L"] for record in records}),
    }


def make_plot(group_stats: Dict[float, dict], stem: Path, sigma_multiplier: float, absolute_value: bool = False) -> list[Path]:
    fig, ax = plt.subplots(figsize=(8.0, 5.4))

    for dx in sorted(group_stats):
        stats = group_stats[dx]
        T_plot = stats["T"][::-1]
        mean_plot = stats["Psi_mean"][::-1]
        band = sigma_multiplier * stats["Psi_std"][::-1]
        if absolute_value:
            lower = np.clip(mean_plot - band, 0.0, np.pi)
            upper = np.clip(mean_plot + band, 0.0, np.pi)
        else:
            lower = np.clip(mean_plot - band, -np.pi, np.pi)
            upper = np.clip(mean_plot + band, -np.pi, np.pi)
        color = COLORS.get(dx)

        ax.fill_between(T_plot, lower, upper, color=color, alpha=0.28, linewidth=0.0, zorder=1)
        ax.plot(T_plot, lower, color=color, alpha=0.50, linewidth=1.0, zorder=2)
        ax.plot(T_plot, upper, color=color, alpha=0.50, linewidth=1.0, zorder=2)
        ax.plot(T_plot, mean_plot, color=color, linewidth=2.4, label=rf"$\Delta x={dx:g}$", zorder=3)

    T_osc = float(np.nanmean([stats["T_osc"] for stats in group_stats.values()]))
    ax.axvline(T_osc, color="0.25", linestyle="--", linewidth=1.6, label=r"$T_{\rm osc}$")

    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel(r"$T$")
    if absolute_value:
        ax.set_ylabel(r"$|\Psi(T)|$")
        ax.set_ylim(0.0, np.pi)
        ax.set_yticks(
            [0.0, 0.5 * np.pi, np.pi],
            [r"$0$", r"$\pi/2$", r"$\pi$"],
        )
    else:
        ax.set_ylabel(r"$\Psi(T)$")
        ax.set_ylim(-np.pi, np.pi)
        ax.set_yticks(
            [-np.pi, -0.5 * np.pi, 0.0, 0.5 * np.pi, np.pi],
            [r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"],
        )
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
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

    group_stats: Dict[float, dict] = {}
    for dx in sorted({float(dx) for dx in args.dx_values}):
        specs = expected_specs_by_dx.get(dx, [])
        group_records = [records[spec] for spec in specs if spec in records]
        if len(group_records) != len(specs):
            raise SystemExit(f"Incomplete histories for dx={dx:g}: found {len(group_records)} of {len(specs)} runs.")
        group_stats[dx] = interpolate_phase_group(group_records, absolute_value=args.absolute_value)

    created_paths = make_plot(
        group_stats,
        figures_dir / args.output_stem,
        sigma_multiplier=args.sigma_multiplier,
        absolute_value=args.absolute_value,
    )
    copy_to_top_level(created_paths, args.output_root)

    print("\nFiles read:")
    for path in history_files_read + summary_files_read:
        print(f"  {path}")

    for dx in sorted(group_stats):
        stats = group_stats[dx]
        L_text = ", ".join(str(value) for value in stats["L_values"])
        print(f"\nDelta x={dx:g}:")
        print(f"  runs used: {stats['nruns']}")
        print(f"  L values: {L_text}")

    print("\nSaved figure files:")
    for path in created_paths:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
