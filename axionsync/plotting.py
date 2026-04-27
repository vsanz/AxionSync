from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from .io_utils import dx_to_tag, shape_to_label

MetricSpec = Tuple[str, str]

METRIC_SPECS: Dict[str, MetricSpec] = {
    "R_uosc": ("R(u_osc)", "order at oscillation onset"),
    "u_coh": ("u_coh", "coherence-onset proxy"),
    "R_final": ("R_final", "late-time order parameter"),
    "xi_uosc": ("xi(u_osc)", "coherence length at oscillation onset"),
    "xi_final": ("xi_final", "late-time coherence length"),
}


def _save(fig: plt.Figure, path: Path) -> Path:
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _has_finite_metric(records: Sequence[dict], metric: str) -> bool:
    return any(np.isfinite(record[metric]) for record in records)


def _history_stack(records: Sequence[dict], x_key: str, y_key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = records[0]["hist"][x_key]
    y = np.array([record["hist"][y_key] for record in records], dtype=float)
    return x, np.mean(y, axis=0), np.std(y, axis=0)


def save_mean_r_overlay_by_size(
    figure_dir: Path,
    tag: str,
    dx: float,
    size_groups: Sequence[tuple[Tuple[int, ...], Sequence[dict]]],
    x_key: str,
) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))
    for shape, records in size_groups:
        x, mean, std = _history_stack(records, x_key, "R")
        label = shape_to_label(shape)
        ax.plot(x, mean, label=label)
        ax.fill_between(x, mean - std, mean + std, alpha=0.2)

    if x_key == "T":
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_xlabel("T")
        filename = f"{tag}_dx{dx_to_tag(dx)}_mean_R_vs_T_by_size.png"
    else:
        ax.set_xlabel("u = ln(Ti/T)")
        filename = f"{tag}_dx{dx_to_tag(dx)}_mean_R_vs_u_by_size.png"

    ax.set_ylabel("R")
    ax.set_title(f"dx={dx:g}: ensemble mean R")
    ax.legend()
    return _save(fig, figure_dir / filename)


def save_mean_r_overlay_by_dx(
    figure_dir: Path,
    tag: str,
    shape: Tuple[int, ...],
    dx_groups: Sequence[tuple[float, Sequence[dict]]],
    x_key: str,
) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))
    for dx, records in dx_groups:
        x, mean, std = _history_stack(records, x_key, "R")
        label = f"dx={dx:g}"
        ax.plot(x, mean, label=label)
        ax.fill_between(x, mean - std, mean + std, alpha=0.2)

    shape_label = shape_to_label(shape)
    if x_key == "T":
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_xlabel("T")
        filename = f"{tag}_{shape_label}_mean_R_vs_T_by_dx.png"
    else:
        ax.set_xlabel("u = ln(Ti/T)")
        filename = f"{tag}_{shape_label}_mean_R_vs_u_by_dx.png"

    ax.set_ylabel("R")
    ax.set_title(f"{shape_label}: ensemble mean R")
    ax.legend()
    return _save(fig, figure_dir / filename)


def save_metric_vs_L(
    figure_dir: Path,
    tag: str,
    dx: float,
    summary_rows: Sequence[dict],
    metric: str,
) -> Path:
    fig, ax = plt.subplots(figsize=(7, 5))
    x_values = [row["L"] for row in summary_rows]
    means = [row[f"{metric}_mean"] for row in summary_rows]
    stds = [row[f"{metric}_std"] for row in summary_rows]
    ax.errorbar(x_values, means, yerr=stds, marker="o", capsize=4)
    ax.set_xlabel("Linear box size L")
    ax.set_ylabel(METRIC_SPECS[metric][0])
    ax.set_title(f"dx={dx:g}: {METRIC_SPECS[metric][1]}")
    return _save(fig, figure_dir / f"{tag}_dx{dx_to_tag(dx)}_{metric}_vs_L.png")


def save_metric_vs_dx(
    figure_dir: Path,
    tag: str,
    shape: Tuple[int, ...],
    summary_rows: Sequence[dict],
    metric: str,
) -> Path:
    fig, ax = plt.subplots(figsize=(7, 5))
    x_values = [row["dx"] for row in summary_rows]
    means = [row[f"{metric}_mean"] for row in summary_rows]
    stds = [row[f"{metric}_std"] for row in summary_rows]
    ax.errorbar(x_values, means, yerr=stds, marker="o", capsize=4)
    ax.set_xscale("log")
    ax.set_xlabel("dx")
    ax.set_ylabel(METRIC_SPECS[metric][0])
    ax.set_title(f"{shape_to_label(shape)}: {METRIC_SPECS[metric][1]}")
    return _save(fig, figure_dir / f"{tag}_{shape_to_label(shape)}_{metric}_vs_dx.png")


def save_r_uosc_scatter_by_dx(
    figure_dir: Path,
    tag: str,
    shape: Tuple[int, ...],
    dx_groups: Sequence[tuple[float, Sequence[dict]]],
) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))
    for index, (dx, records) in enumerate(dx_groups):
        values = np.array([record["R_uosc"] for record in records], dtype=float)
        x = np.full_like(values, fill_value=index, dtype=float)
        x = x + np.linspace(-0.08, 0.08, len(values))
        ax.scatter(x, values, s=40, label=f"dx={dx:g}")

    ax.set_xticks(range(len(dx_groups)), [f"{dx:g}" for dx, _ in dx_groups])
    ax.set_xlabel("dx")
    ax.set_ylabel("R(u_osc)")
    ax.set_title(f"{shape_to_label(shape)}: per-seed R(u_osc)")
    ax.legend()
    return _save(fig, figure_dir / f"{tag}_{shape_to_label(shape)}_R_uosc_scatter_by_dx.png")


def save_representative_field_plot(
    figure_dir: Path,
    tag: str,
    record: dict,
) -> Path:
    hist = record["hist"]
    theta_initial = hist["snapshots"][0]
    theta_final = hist["final_theta"]
    shape = record["shape"]
    shape_label = shape_to_label(shape)

    if len(shape) == 2:
        initial_view = theta_initial
        final_view = theta_final
        subtitle = "2D field"
    else:
        slice_index = theta_initial.shape[2] // 2
        initial_view = theta_initial[:, :, slice_index]
        final_view = theta_final[:, :, slice_index]
        subtitle = f"central slice z={slice_index}"

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    vmin, vmax = -np.pi, np.pi
    im0 = axes[0].imshow(initial_view, origin="lower", vmin=vmin, vmax=vmax)
    axes[0].set_title(f"initial ({subtitle})")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")

    im1 = axes[1].imshow(final_view, origin="lower", vmin=vmin, vmax=vmax)
    axes[1].set_title(
        f"final ({subtitle})\nseed={record['seed']}, R(u_osc)={record['R_uosc']:.4f}, u_coh={record['u_coh']:.4f}"
    )
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("y")

    fig.colorbar(im1, ax=axes.ravel().tolist(), shrink=0.9, label="theta")
    fig.suptitle(f"{shape_label}, dx={record['dx']:g}")
    filename = f"{tag}_rep_dx{dx_to_tag(record['dx'])}_{shape_label}.png"
    return _save(fig, figure_dir / filename)


def save_scan_figures(result, figure_dir: Path) -> List[Path]:
    saved_paths: List[Path] = []
    unique_sizes = sorted(result.unique_sizes)
    unique_dx_values = sorted(result.unique_dx_values)
    metric_names = ["R_uosc", "u_coh", "R_final"]
    if any(_has_finite_metric(result.records, metric) for metric in ("xi_uosc", "xi_final")):
        metric_names.extend(["xi_uosc", "xi_final"])

    if len(unique_sizes) > 1:
        for dx in unique_dx_values:
            size_groups = [
                (shape, result.grouped[(dx, shape)])
                for shape in unique_sizes
                if (dx, shape) in result.grouped
            ]
            if not size_groups:
                continue
            saved_paths.append(save_mean_r_overlay_by_size(figure_dir, result.config.output_tag, dx, size_groups, "u"))
            saved_paths.append(save_mean_r_overlay_by_size(figure_dir, result.config.output_tag, dx, size_groups, "T"))

            summary_rows = [row for row in result.summary_rows if row["dx"] == dx]
            for metric in metric_names:
                if any(np.isfinite(row[f"{metric}_mean"]) for row in summary_rows):
                    saved_paths.append(save_metric_vs_L(figure_dir, result.config.output_tag, dx, summary_rows, metric))

    if len(unique_dx_values) > 1:
        for shape in unique_sizes:
            dx_groups = [
                (dx, result.grouped[(dx, shape)])
                for dx in unique_dx_values
                if (dx, shape) in result.grouped
            ]
            if not dx_groups:
                continue
            saved_paths.append(save_mean_r_overlay_by_dx(figure_dir, result.config.output_tag, shape, dx_groups, "u"))
            saved_paths.append(save_mean_r_overlay_by_dx(figure_dir, result.config.output_tag, shape, dx_groups, "T"))

            summary_rows = [row for row in result.summary_rows if row["shape_label"] == shape_to_label(shape)]
            for metric in metric_names:
                if any(np.isfinite(row[f"{metric}_mean"]) for row in summary_rows):
                    saved_paths.append(save_metric_vs_dx(figure_dir, result.config.output_tag, shape, summary_rows, metric))

            if len(result.config.seeds) > 1:
                saved_paths.append(save_r_uosc_scatter_by_dx(figure_dir, result.config.output_tag, shape, dx_groups))

    for record in result.representative_records:
        saved_paths.append(save_representative_field_plot(figure_dir, result.config.output_tag, record))

    return saved_paths
