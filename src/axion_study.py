from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.colors import Normalize

from axion_core import AxionModel, run_simulation, wrap_angle


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs"


@dataclass(frozen=True)
class StudyConfig:
    Ti: float = 5.0
    T0: float = 0.15
    m0: float = 5e-2
    n: float = 4.0
    H_ref: float = 1.0
    T_ref: float = 1.0
    u_max: float = 4.2
    du: float = 2e-3
    store_every: int = 20
    snapshot_every: int = 1_000_000
    oscillation_target: float = 3.0
    coherence_threshold: float = 0.5
    baseline_shape: Tuple[int, int, int] = (32, 32, 32)
    baseline_seeds: Tuple[int, ...] = (0, 1, 2, 3, 4)
    size_scan_shapes: Tuple[Tuple[int, int, int], ...] = ((24, 24, 24), (32, 32, 32), (40, 40, 40))
    size_scan_seeds: Tuple[int, ...] = (0, 1, 2)
    dx_scan_shape: Tuple[int, int, int] = (32, 32, 32)
    dx_scan_values: Tuple[float, ...] = (1.0, 2.0, 4.0, 8.0)
    dx_scan_seeds: Tuple[int, ...] = (0, 1, 2)
    representative_cases: Tuple[Tuple[float, int, str], ...] = (
        (1.0, 0, "dx=1.0"),
        (4.0, 2, "dx=4.0"),
    )
    output_root: Path = DEFAULT_OUTPUT_ROOT
    output_prefix: str = "3d_study"
    include_size_48: bool = False

    @property
    def expanded_size_scan_shapes(self) -> Tuple[Tuple[int, int, int], ...]:
        if self.include_size_48:
            return self.size_scan_shapes + ((48, 48, 48),)
        return self.size_scan_shapes


def apply_paper_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.titlesize": 14,
            "axes.labelsize": 14,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 11,
            "figure.titlesize": 16,
            "lines.linewidth": 2.0,
            "axes.grid": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def ensure_output_dirs(output_root: Path) -> Tuple[Path, Path]:
    data_dir = output_root / "data"
    figures_dir = output_root / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    return data_dir, figures_dir


def write_csv(path: Path, rows: Iterable[dict], fieldnames: Sequence[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_json(path: Path, payload: dict) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def save_figure_pair(fig: plt.Figure, stem: Path, dpi: int = 240) -> List[Path]:
    png_path = stem.with_suffix(".png")
    pdf_path = stem.with_suffix(".pdf")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return [png_path, pdf_path]


def shape_label(shape: Sequence[int]) -> str:
    return "x".join(str(value) for value in shape)


def dx_label(dx: float) -> str:
    return f"{dx:g}"


def dx_tag(dx: float) -> str:
    return dx_label(dx).replace(".", "p")


def dx_display_label(dx: float) -> str:
    return rf"$\Delta x={dx:g}$"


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


def find_u_coh_from_R(u: np.ndarray, R: np.ndarray, threshold: float = 0.5) -> float:
    idx = np.where(R >= threshold)[0]
    if len(idx) == 0:
        return np.nan
    return float(u[idx[0]])


def central_slice(theta: np.ndarray) -> Tuple[np.ndarray, int]:
    kz = theta.shape[2] // 2
    return theta[:, :, kz], kz


def central_planes(theta: np.ndarray) -> Tuple[int, int, int]:
    return theta.shape[0] // 2, theta.shape[1] // 2, theta.shape[2] // 2


def build_model(config: StudyConfig, dx: float) -> AxionModel:
    return AxionModel(
        Ti=config.Ti,
        T0=config.T0,
        m0=config.m0,
        n=config.n,
        H_ref=config.H_ref,
        T_ref=config.T_ref,
        dx=dx,
    )


def summarize_history(hist: dict, config: StudyConfig) -> dict:
    u = hist["u"]
    mu = hist["mu"]
    R = hist["R"]
    u_osc = find_u_osc(u, mu, target=config.oscillation_target)
    return {
        "u_osc": u_osc,
        "R_uosc": value_at_u(u, R, u_osc),
        "u_coh": find_u_coh_from_R(u, R, threshold=config.coherence_threshold),
        "R_final": float(R[-1]),
        "Psi_final": float(hist["Psi"][-1]),
        "Egrad_final": float(hist["Egrad"][-1]),
        "Ekin_final": float(hist["Ekin"][-1]),
    }


def _safe_mean(values: Sequence[float]) -> float:
    array = np.array(values, dtype=float)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return np.nan
    return float(np.mean(finite))


def _safe_std(values: Sequence[float]) -> float:
    array = np.array(values, dtype=float)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return np.nan
    return float(np.std(finite))


def _history_mean_std(records: Sequence[dict], key: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = records[0]["hist"]["u"]
    values = np.array([record["hist"][key] for record in records], dtype=float)
    return x, np.mean(values, axis=0), np.std(values, axis=0)


def _representative_record(records: Sequence[dict]) -> dict:
    values = np.array([record["R_uosc"] for record in records], dtype=float)
    finite = np.where(np.isfinite(values))[0]
    if finite.size == 0:
        return records[0]
    mean_value = np.mean(values[finite])
    best_index = finite[np.argmin(np.abs(values[finite] - mean_value))]
    return records[int(best_index)]


def _plot_band(ax: plt.Axes, x: np.ndarray, mean: np.ndarray, std: np.ndarray, label: str) -> None:
    ax.plot(x, mean, label=label)
    ax.fill_between(x, mean - std, mean + std, alpha=0.22)


def save_mean_R_u_dx_scan(dx_groups: Dict[float, List[dict]], stem: Path) -> List[Path]:
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    for dx in sorted(dx_groups):
        u, mean, std = _history_mean_std(dx_groups[dx], "R")
        _plot_band(ax, u, mean, std, label=f"dx={dx_label(dx)}")

    ax.set_xlabel("u = ln(Ti/T)")
    ax.set_ylabel("R(u)")
    ax.set_title("3D full dynamics: mean order parameter")
    ax.legend()
    return save_figure_pair(fig, stem)


def save_R_uosc_vs_dx(dx_groups: Dict[float, List[dict]], stem: Path) -> List[Path]:
    dx_values = sorted(dx_groups)
    means = [_safe_mean([record["R_uosc"] for record in dx_groups[dx]]) for dx in dx_values]
    stds = [_safe_std([record["R_uosc"] for record in dx_groups[dx]]) for dx in dx_values]

    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    ax.errorbar(dx_values, means, yerr=stds, marker="o", capsize=4)
    ax.set_xscale("log")
    ax.set_xlabel("dx")
    ax.set_ylabel("R(u_osc)")
    ax.set_title("3D full dynamics: order at oscillation onset")
    return save_figure_pair(fig, stem)


def save_u_coh_vs_dx(dx_groups: Dict[float, List[dict]], stem: Path, threshold: float) -> List[Path]:
    dx_values = sorted(dx_groups)
    means = [_safe_mean([record["u_coh"] for record in dx_groups[dx]]) for dx in dx_values]
    stds = [_safe_std([record["u_coh"] for record in dx_groups[dx]]) for dx in dx_values]

    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    ax.errorbar(dx_values, means, yerr=stds, marker="o", capsize=4)
    ax.set_xscale("log")
    ax.set_xlabel("dx")
    ax.set_ylabel(f"u_coh from R={threshold:g}")
    ax.set_title("3D full dynamics: coherence-onset proxy")
    return save_figure_pair(fig, stem)


def save_R_uosc_vs_box_size(size_groups: Dict[Tuple[int, int, int], List[dict]], stem: Path) -> List[Path]:
    sizes = sorted(size_groups, key=lambda shape: shape[0])
    x_values = [shape[0] for shape in sizes]
    means = [_safe_mean([record["R_uosc"] for record in size_groups[shape]]) for shape in sizes]
    stds = [_safe_std([record["R_uosc"] for record in size_groups[shape]]) for shape in sizes]

    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    ax.errorbar(x_values, means, yerr=stds, marker="o", capsize=4)
    ax.set_xlabel("Linear box size L")
    ax.set_ylabel("R(u_osc)")
    ax.set_title("3D full dynamics: size dependence at oscillation onset")
    return save_figure_pair(fig, stem)


def save_R_uosc_scatter(dx_groups: Dict[float, List[dict]], stem: Path) -> List[Path]:
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    dx_values = sorted(dx_groups)
    for index, dx in enumerate(dx_values):
        values = np.array([record["R_uosc"] for record in dx_groups[dx]], dtype=float)
        jitter = np.linspace(-0.08, 0.08, len(values)) if len(values) > 1 else np.array([0.0])
        ax.scatter(np.full_like(values, index, dtype=float) + jitter, values, s=48, label=f"dx={dx_label(dx)}")

    ax.set_xticks(range(len(dx_values)), [dx_label(dx) for dx in dx_values])
    ax.set_xlabel("dx")
    ax.set_ylabel("R(u_osc)")
    ax.set_title("3D full dynamics: per-seed order at oscillation onset")
    ax.legend()
    return save_figure_pair(fig, stem)


def save_baseline_mean_R_u(records: Sequence[dict], stem: Path) -> List[Path]:
    u, mean, std = _history_mean_std(records, "R")
    fig, ax = plt.subplots(figsize=(7.8, 5.0))
    _plot_band(ax, u, mean, std, label="32^3 baseline")
    ax.set_xlabel("u = ln(Ti/T)")
    ax.set_ylabel("R(u)")
    ax.set_title("3D baseline: mean order parameter")
    ax.legend()
    return save_figure_pair(fig, stem)


def save_slice_triplet(case: dict, stem: Path) -> List[Path]:
    initial_slice, kz = central_slice(case["hist"]["snapshots"][0])
    final_slice, _ = central_slice(case["hist"]["final_theta"])
    residual = wrap_angle(final_slice - case["Psi_final"])
    residual_vmax = max(0.05, float(np.max(np.abs(residual))))
    case_label = dx_display_label(case["dx"])

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.2), constrained_layout=True)
    im0 = axes[0].imshow(initial_slice, origin="lower", vmin=-np.pi, vmax=np.pi, cmap="twilight")
    axes[0].set_title(f"{case_label}, initial")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")

    im1 = axes[1].imshow(final_slice, origin="lower", vmin=-np.pi, vmax=np.pi, cmap="twilight")
    axes[1].set_title(f"{case_label}, final")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("y")

    im2 = axes[2].imshow(residual, origin="lower", vmin=-residual_vmax, vmax=residual_vmax, cmap="RdBu_r")
    axes[2].set_title(f"{case_label}, final residual")
    axes[2].set_xlabel("x")
    axes[2].set_ylabel("y")

    cbar0 = fig.colorbar(im1, ax=axes[:2], shrink=0.92)
    cbar0.set_label(r"$\theta$")
    cbar1 = fig.colorbar(im2, ax=[axes[2]], shrink=0.92)
    cbar1.set_label(r"$\delta\theta = \mathrm{wrap}(\theta-\Psi_{\rm final})$")
    fig.suptitle(f"{case_label}, seed={case['seed']}, z={kz}", fontsize=15)
    return save_figure_pair(fig, stem)


def save_representative_slices(cases: Sequence[dict], stem: Path) -> List[Path]:
    fig, axes = plt.subplots(len(cases), 2, figsize=(9.2, 4.1 * len(cases)), constrained_layout=True)
    if len(cases) == 1:
        axes = np.array([axes])

    image = None
    for row, case in enumerate(cases):
        initial_slice, _ = central_slice(case["hist"]["snapshots"][0])
        final_slice, kz = central_slice(case["hist"]["final_theta"])
        case_label = dx_display_label(case["dx"])

        ax = axes[row, 0]
        image = ax.imshow(initial_slice, origin="lower", vmin=-np.pi, vmax=np.pi, cmap="twilight")
        ax.set_title(f"{case_label}, initial", fontsize=12)
        ax.set_xlabel("x")
        ax.set_ylabel("y")

        ax = axes[row, 1]
        image = ax.imshow(final_slice, origin="lower", vmin=-np.pi, vmax=np.pi, cmap="twilight")
        ax.set_title(
            f"{case_label}, final\nseed={case['seed']}, z={kz}, R(u_osc)={case['R_uosc']:.4f}",
            fontsize=11,
        )
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    cbar = fig.colorbar(image, ax=axes, shrink=0.92)
    cbar.set_label(r"$\theta$")
    fig.suptitle("Representative 3D central slices")
    return save_figure_pair(fig, stem)


def save_representative_residuals(cases: Sequence[dict], stem: Path) -> List[Path]:
    residual_entries = []
    for case in cases:
        final_slice, kz = central_slice(case["hist"]["final_theta"])
        residual = wrap_angle(final_slice - case["Psi_final"])
        residual_entries.append((case, residual, kz))

    vmax = max(0.05, max(float(np.max(np.abs(residual))) for _, residual, _ in residual_entries))

    fig, axes = plt.subplots(1, len(cases), figsize=(4.8 * len(cases), 4.3), constrained_layout=True)
    if len(cases) == 1:
        axes = np.array([axes])

    image = None
    for ax, (case, residual, kz) in zip(axes, residual_entries):
        case_label = dx_display_label(case["dx"])
        image = ax.imshow(residual, origin="lower", vmin=-vmax, vmax=vmax, cmap="RdBu_r")
        ax.set_title(
            f"{case_label}, final residual\nseed={case['seed']}, z={kz}, R(u_osc)={case['R_uosc']:.4f}",
            fontsize=11,
        )
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    cbar = fig.colorbar(image, ax=axes, shrink=0.92)
    cbar.set_label(r"$\delta\theta = \mathrm{wrap}(\theta-\Psi_{\rm final})$")
    fig.suptitle("Representative 3D residual slices")
    return save_figure_pair(fig, stem)


def _draw_box_edges(ax: plt.Axes, shape: Tuple[int, int, int]) -> None:
    nx, ny, nz = shape
    x0, x1 = 0, nx - 1
    y0, y1 = 0, ny - 1
    z0, z1 = 0, nz - 1
    edges = [
        ((x0, y0, z0), (x1, y0, z0)),
        ((x0, y1, z0), (x1, y1, z0)),
        ((x0, y0, z1), (x1, y0, z1)),
        ((x0, y1, z1), (x1, y1, z1)),
        ((x0, y0, z0), (x0, y1, z0)),
        ((x1, y0, z0), (x1, y1, z0)),
        ((x0, y0, z1), (x0, y1, z1)),
        ((x1, y0, z1), (x1, y1, z1)),
        ((x0, y0, z0), (x0, y0, z1)),
        ((x1, y0, z0), (x1, y0, z1)),
        ((x0, y1, z0), (x0, y1, z1)),
        ((x1, y1, z0), (x1, y1, z1)),
    ]

    for start, end in edges:
        ax.plot(
            [start[0], end[0]],
            [start[1], end[1]],
            [start[2], end[2]],
            color="0.35",
            linewidth=0.8,
            alpha=0.55,
        )


def _plot_orthogonal_box_slices(
    ax: plt.Axes,
    volume: np.ndarray,
    cmap_name: str,
    vmin: float,
    vmax: float,
    title: str,
) -> cm.ScalarMappable:
    nx, ny, nz = volume.shape
    ix, iy, iz = central_planes(volume)
    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = cm.get_cmap(cmap_name)

    y_grid, z_grid = np.meshgrid(np.arange(ny), np.arange(nz), indexing="ij")
    x_plane = np.full_like(y_grid, ix, dtype=float)
    ax.plot_surface(
        x_plane,
        y_grid,
        z_grid,
        facecolors=cmap(norm(volume[ix, :, :])),
        rstride=1,
        cstride=1,
        shade=False,
        linewidth=0,
        antialiased=False,
        alpha=0.95,
    )

    x_grid, z_grid = np.meshgrid(np.arange(nx), np.arange(nz), indexing="ij")
    y_plane = np.full_like(x_grid, iy, dtype=float)
    ax.plot_surface(
        x_grid,
        y_plane,
        z_grid,
        facecolors=cmap(norm(volume[:, iy, :])),
        rstride=1,
        cstride=1,
        shade=False,
        linewidth=0,
        antialiased=False,
        alpha=0.95,
    )

    x_grid, y_grid = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    z_plane = np.full_like(x_grid, iz, dtype=float)
    ax.plot_surface(
        x_grid,
        y_grid,
        z_plane,
        facecolors=cmap(norm(volume[:, :, iz])),
        rstride=1,
        cstride=1,
        shade=False,
        linewidth=0,
        antialiased=False,
        alpha=0.95,
    )

    _draw_box_edges(ax, volume.shape)
    ax.set_xlim(0, nx - 1)
    ax.set_ylim(0, ny - 1)
    ax.set_zlim(0, nz - 1)
    ax.set_box_aspect((nx, ny, nz))
    ax.view_init(elev=24, azim=-58)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title(title, pad=12)
    ax.grid(False)
    return cm.ScalarMappable(norm=norm, cmap=cmap)


def save_representative_box_slices(cases: Sequence[dict], stem: Path) -> List[Path]:
    nrows = len(cases)
    fig = plt.figure(figsize=(12.0, 5.2 * nrows), constrained_layout=True)
    mappable = None

    for row, case in enumerate(cases):
        initial = case["hist"]["snapshots"][0]
        final = case["hist"]["final_theta"]

        ax = fig.add_subplot(nrows, 2, 2 * row + 1, projection="3d")
        mappable = _plot_orthogonal_box_slices(
            ax,
            initial,
            cmap_name="twilight",
            vmin=-np.pi,
            vmax=np.pi,
            title=f"{case['label']}, initial box slices",
        )

        ax = fig.add_subplot(nrows, 2, 2 * row + 2, projection="3d")
        mappable = _plot_orthogonal_box_slices(
            ax,
            final,
            cmap_name="twilight",
            vmin=-np.pi,
            vmax=np.pi,
            title=f"{case['label']}, final box slices\nseed={case['seed']}, R(u_osc)={case['R_uosc']:.4f}",
        )

    cbar = fig.colorbar(mappable, ax=fig.axes, shrink=0.82, pad=0.04)
    cbar.set_label(r"$\theta$")
    fig.suptitle("Representative 3D boxed slice views", fontsize=16)
    return save_figure_pair(fig, stem)


def save_representative_box_residuals(cases: Sequence[dict], stem: Path) -> List[Path]:
    residuals = [wrap_angle(case["hist"]["final_theta"] - case["Psi_final"]) for case in cases]
    vmax = max(0.05, max(float(np.max(np.abs(residual))) for residual in residuals))

    fig = plt.figure(figsize=(6.0 * len(cases), 5.2), constrained_layout=True)
    mappable = None

    for index, (case, residual) in enumerate(zip(cases, residuals), start=1):
        ax = fig.add_subplot(1, len(cases), index, projection="3d")
        mappable = _plot_orthogonal_box_slices(
            ax,
            residual,
            cmap_name="RdBu_r",
            vmin=-vmax,
            vmax=vmax,
            title=f"{case['label']}, residual box slices\nseed={case['seed']}, R(u_osc)={case['R_uosc']:.4f}",
        )

    cbar = fig.colorbar(mappable, ax=fig.axes, shrink=0.82, pad=0.04)
    cbar.set_label(r"$\delta\theta = \mathrm{wrap}(\theta-\Psi_{\rm final})$")
    fig.suptitle("Representative 3D boxed residual views", fontsize=16)
    return save_figure_pair(fig, stem)


def _unique_run_specs(config: StudyConfig) -> Dict[Tuple[Tuple[int, int, int], float, int], set]:
    specs: Dict[Tuple[Tuple[int, int, int], float, int], set] = {}

    def register(shape: Tuple[int, int, int], dx: float, seed: int, tag: str) -> None:
        key = (tuple(shape), float(dx), int(seed))
        specs.setdefault(key, set()).add(tag)

    for seed in config.baseline_seeds:
        register(config.baseline_shape, 1.0, seed, "baseline")
    for shape in config.expanded_size_scan_shapes:
        for seed in config.size_scan_seeds:
            register(shape, 1.0, seed, "size_scan")
    for dx in config.dx_scan_values:
        for seed in config.dx_scan_seeds:
            register(config.dx_scan_shape, dx, seed, "dx_scan")
    for dx, seed, _ in config.representative_cases:
        register(config.dx_scan_shape, dx, seed, "representative")

    return specs


def run_study(config: StudyConfig) -> dict:
    apply_paper_style()
    data_dir, figures_dir = ensure_output_dirs(config.output_root)
    run_specs = _unique_run_specs(config)

    runs: Dict[Tuple[Tuple[int, int, int], float, int], dict] = {}
    run_rows: List[dict] = []
    history_rows: List[dict] = []

    for (shape, dx, seed), tags in sorted(run_specs.items(), key=lambda item: (item[0][1], item[0][0][0], item[0][2])):
        print(f"Running 3D case: shape={shape}, dx={dx_label(dx)}, seed={seed}")
        hist = run_simulation(
            shape=shape,
            model=build_model(config, dx),
            u_max=config.u_max,
            du=config.du,
            seed=seed,
            overdamped=False,
            store_every=config.store_every,
            snapshot_every=config.snapshot_every,
            compute_correlator=False,
            correlator_max_r=None,
        )

        summary = summarize_history(hist, config)
        record = {
            "shape": shape,
            "shape_label": shape_label(shape),
            "L": shape[0],
            "dx": dx,
            "seed": seed,
            "tags": tuple(sorted(tags)),
            "tag_string": ",".join(sorted(tags)),
            "hist": hist,
            **summary,
        }
        record["label"] = f"{record['shape_label']}, dx={dx_label(dx)}, seed={seed}"
        runs[(shape, dx, seed)] = record

        run_rows.append(
            {
                "shape_label": record["shape_label"],
                "L": record["L"],
                "dx": record["dx"],
                "seed": record["seed"],
                "study_tags": record["tag_string"],
                "u_osc": record["u_osc"],
                "R_uosc": record["R_uosc"],
                "u_coh": record["u_coh"],
                "R_final": record["R_final"],
                "Psi_final": record["Psi_final"],
                "Egrad_final": record["Egrad_final"],
                "Ekin_final": record["Ekin_final"],
            }
        )

        for index, u in enumerate(hist["u"]):
            history_rows.append(
                {
                    "shape_label": record["shape_label"],
                    "L": record["L"],
                    "dx": record["dx"],
                    "seed": record["seed"],
                    "study_tags": record["tag_string"],
                    "u": float(u),
                    "T": float(hist["T"][index]),
                    "mu": float(hist["mu"][index]),
                    "R": float(hist["R"][index]),
                    "Psi": float(hist["Psi"][index]),
                    "Egrad": float(hist["Egrad"][index]),
                    "Ekin": float(hist["Ekin"][index]),
                }
            )

    baseline_records = [runs[(config.baseline_shape, 1.0, seed)] for seed in config.baseline_seeds]
    size_groups = {
        shape: [runs[(shape, 1.0, seed)] for seed in config.size_scan_seeds]
        for shape in config.expanded_size_scan_shapes
    }
    dx_groups = {
        dx: [runs[(config.dx_scan_shape, dx, seed)] for seed in config.dx_scan_seeds]
        for dx in config.dx_scan_values
    }
    representative_records = [
        {
            **runs[(config.dx_scan_shape, dx, seed)],
            "label": label,
        }
        for dx, seed, label in config.representative_cases
    ]

    baseline_summary_rows = [
        {
            "shape_label": shape_label(config.baseline_shape),
            "dx": 1.0,
            "nruns": len(baseline_records),
            "R_uosc_mean": _safe_mean([record["R_uosc"] for record in baseline_records]),
            "R_uosc_std": _safe_std([record["R_uosc"] for record in baseline_records]),
            "u_coh_mean": _safe_mean([record["u_coh"] for record in baseline_records]),
            "u_coh_std": _safe_std([record["u_coh"] for record in baseline_records]),
            "R_final_mean": _safe_mean([record["R_final"] for record in baseline_records]),
            "R_final_std": _safe_std([record["R_final"] for record in baseline_records]),
            "Egrad_final_mean": _safe_mean([record["Egrad_final"] for record in baseline_records]),
            "Egrad_final_std": _safe_std([record["Egrad_final"] for record in baseline_records]),
            "Ekin_final_mean": _safe_mean([record["Ekin_final"] for record in baseline_records]),
            "Ekin_final_std": _safe_std([record["Ekin_final"] for record in baseline_records]),
        }
    ]

    size_summary_rows = []
    for shape in sorted(size_groups, key=lambda item: item[0]):
        records = size_groups[shape]
        size_summary_rows.append(
            {
                "shape_label": shape_label(shape),
                "L": shape[0],
                "dx": 1.0,
                "nruns": len(records),
                "R_uosc_mean": _safe_mean([record["R_uosc"] for record in records]),
                "R_uosc_std": _safe_std([record["R_uosc"] for record in records]),
                "u_coh_mean": _safe_mean([record["u_coh"] for record in records]),
                "u_coh_std": _safe_std([record["u_coh"] for record in records]),
                "R_final_mean": _safe_mean([record["R_final"] for record in records]),
                "R_final_std": _safe_std([record["R_final"] for record in records]),
            }
        )

    dx_summary_rows = []
    for dx in sorted(dx_groups):
        records = dx_groups[dx]
        dx_summary_rows.append(
            {
                "dx": dx,
                "shape_label": shape_label(config.dx_scan_shape),
                "L": config.dx_scan_shape[0],
                "nruns": len(records),
                "R_uosc_mean": _safe_mean([record["R_uosc"] for record in records]),
                "R_uosc_std": _safe_std([record["R_uosc"] for record in records]),
                "u_coh_mean": _safe_mean([record["u_coh"] for record in records]),
                "u_coh_std": _safe_std([record["u_coh"] for record in records]),
                "R_final_mean": _safe_mean([record["R_final"] for record in records]),
                "R_final_std": _safe_std([record["R_final"] for record in records]),
                "Egrad_final_mean": _safe_mean([record["Egrad_final"] for record in records]),
                "Egrad_final_std": _safe_std([record["Egrad_final"] for record in records]),
                "Ekin_final_mean": _safe_mean([record["Ekin_final"] for record in records]),
                "Ekin_final_std": _safe_std([record["Ekin_final"] for record in records]),
            }
        )

    representative_rows = [
        {
            "label": case["label"],
            "shape_label": case["shape_label"],
            "dx": case["dx"],
            "seed": case["seed"],
            "u_osc": case["u_osc"],
            "R_uosc": case["R_uosc"],
            "R_final": case["R_final"],
            "Psi_final": case["Psi_final"],
        }
        for case in representative_records
    ]

    config_payload = asdict(config)
    config_payload["output_root"] = str(config.output_root)
    config_payload["baseline_shape"] = list(config.baseline_shape)
    config_payload["size_scan_shapes"] = [list(shape) for shape in config.size_scan_shapes]
    config_payload["expanded_size_scan_shapes"] = [list(shape) for shape in config.expanded_size_scan_shapes]
    config_payload["dx_scan_shape"] = list(config.dx_scan_shape)
    config_payload["representative_cases"] = [list(case) for case in config.representative_cases]

    write_json(data_dir / f"{config.output_prefix}_config.json", config_payload)
    write_csv(
        data_dir / f"{config.output_prefix}_run_summary.csv",
        run_rows,
        [
            "shape_label",
            "L",
            "dx",
            "seed",
            "study_tags",
            "u_osc",
            "R_uosc",
            "u_coh",
            "R_final",
            "Psi_final",
            "Egrad_final",
            "Ekin_final",
        ],
    )
    write_csv(
        data_dir / f"{config.output_prefix}_histories.csv",
        history_rows,
        [
            "shape_label",
            "L",
            "dx",
            "seed",
            "study_tags",
            "u",
            "T",
            "mu",
            "R",
            "Psi",
            "Egrad",
            "Ekin",
        ],
    )
    write_csv(
        data_dir / f"{config.output_prefix}_baseline_summary.csv",
        baseline_summary_rows,
        [
            "shape_label",
            "dx",
            "nruns",
            "R_uosc_mean",
            "R_uosc_std",
            "u_coh_mean",
            "u_coh_std",
            "R_final_mean",
            "R_final_std",
            "Egrad_final_mean",
            "Egrad_final_std",
            "Ekin_final_mean",
            "Ekin_final_std",
        ],
    )
    write_csv(
        data_dir / f"{config.output_prefix}_size_scan_summary.csv",
        size_summary_rows,
        [
            "shape_label",
            "L",
            "dx",
            "nruns",
            "R_uosc_mean",
            "R_uosc_std",
            "u_coh_mean",
            "u_coh_std",
            "R_final_mean",
            "R_final_std",
        ],
    )
    write_csv(
        data_dir / f"{config.output_prefix}_dx_scan_summary.csv",
        dx_summary_rows,
        [
            "dx",
            "shape_label",
            "L",
            "nruns",
            "R_uosc_mean",
            "R_uosc_std",
            "u_coh_mean",
            "u_coh_std",
            "R_final_mean",
            "R_final_std",
            "Egrad_final_mean",
            "Egrad_final_std",
            "Ekin_final_mean",
            "Ekin_final_std",
        ],
    )
    write_csv(
        data_dir / f"{config.output_prefix}_representative_cases.csv",
        representative_rows,
        [
            "label",
            "shape_label",
            "dx",
            "seed",
            "u_osc",
            "R_uosc",
            "R_final",
            "Psi_final",
        ],
    )

    figure_paths: List[Path] = []
    figure_paths.extend(save_baseline_mean_R_u(baseline_records, figures_dir / f"{config.output_prefix}_baseline_mean_R_u"))
    figure_paths.extend(save_mean_R_u_dx_scan(dx_groups, figures_dir / f"{config.output_prefix}_dx_scan_mean_R_u"))
    figure_paths.extend(save_R_uosc_vs_dx(dx_groups, figures_dir / f"{config.output_prefix}_dx_scan_R_uosc_vs_dx"))
    figure_paths.extend(
        save_u_coh_vs_dx(dx_groups, figures_dir / f"{config.output_prefix}_dx_scan_u_coh_vs_dx", config.coherence_threshold)
    )
    figure_paths.extend(save_R_uosc_vs_box_size(size_groups, figures_dir / f"{config.output_prefix}_size_scan_R_uosc_vs_box_size"))
    figure_paths.extend(save_R_uosc_scatter(dx_groups, figures_dir / f"{config.output_prefix}_dx_scan_R_uosc_per_seed"))
    figure_paths.extend(save_representative_slices(representative_records, figures_dir / f"{config.output_prefix}_representative_slices"))
    figure_paths.extend(
        save_representative_residuals(representative_records, figures_dir / f"{config.output_prefix}_representative_residuals")
    )
    figure_paths.extend(
        save_representative_box_slices(representative_records, figures_dir / f"{config.output_prefix}_representative_box_slices")
    )
    figure_paths.extend(
        save_representative_box_residuals(
            representative_records,
            figures_dir / f"{config.output_prefix}_representative_box_residuals",
        )
    )

    for case in representative_records:
        stem = figures_dir / f"{config.output_prefix}_case_dx{dx_tag(case['dx'])}_seed{case['seed']}_slices"
        figure_paths.extend(save_slice_triplet(case, stem))

    return {
        "config": config,
        "data_dir": data_dir,
        "figures_dir": figures_dir,
        "runs": runs,
        "baseline_records": baseline_records,
        "size_groups": size_groups,
        "dx_groups": dx_groups,
        "representative_records": representative_records,
        "run_rows": run_rows,
        "history_rows": history_rows,
        "baseline_summary_rows": baseline_summary_rows,
        "size_summary_rows": size_summary_rows,
        "dx_summary_rows": dx_summary_rows,
        "representative_rows": representative_rows,
        "figure_paths": figure_paths,
    }
