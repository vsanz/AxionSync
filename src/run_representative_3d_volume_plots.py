from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import List

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from skimage.measure import marching_cubes

from axion_core import AxionModel, run_simulation, wrap_angle


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs"
DEFAULT_CONFIG_PATH = DEFAULT_OUTPUT_ROOT / "data" / "3d_study_config.json"
DEFAULT_CASES_PATH = DEFAULT_OUTPUT_ROOT / "data" / "3d_study_representative_cases.csv"
DEFAULT_CASE_SPECS = ((1.0, 0), (4.0, 2))

POSITIVE_COLOR = "#c93c4a"
NEGATIVE_COLOR = "#2f6fb3"
DEFAULT_VIEW = (24, -58)


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.titlesize": 14,
            "axes.labelsize": 14,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "figure.titlesize": 16,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def dx_tag(dx: float) -> str:
    return f"{dx:.1f}".replace(".", "p")


def parse_shape_label(text: str) -> tuple[int, int, int]:
    parts = tuple(int(piece) for piece in text.lower().split("x"))
    if len(parts) != 3:
        raise ValueError(f"Invalid 3D shape label: {text}")
    return parts


def find_u_osc(u: np.ndarray, mu: np.ndarray, target: float) -> float:
    idx = np.where(mu >= target)[0]
    if len(idx) == 0:
        return np.nan
    return float(u[idx[0]])


def value_at_u(u: np.ndarray, y: np.ndarray, u0: float) -> float:
    if np.isnan(u0):
        return np.nan
    idx = np.argmin(np.abs(u - u0))
    return float(y[idx])


def save_figure_pair(fig: plt.Figure, stem: Path, dpi: int = 260) -> list[Path]:
    png_path = stem.with_suffix(".png")
    pdf_path = stem.with_suffix(".pdf")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return [png_path, pdf_path]


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_representative_cases(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = []
        for row in reader:
            rows.append(
                {
                    "label": row["label"],
                    "shape": parse_shape_label(row["shape_label"]),
                    "dx": float(row["dx"]),
                    "seed": int(row["seed"]),
                    "u_osc": float(row["u_osc"]),
                    "R_uosc": float(row["R_uosc"]),
                    "R_final": float(row["R_final"]),
                    "Psi_final": float(row["Psi_final"]),
                }
            )
    return rows


def select_cases(rows: list[dict], case_specs: list[tuple[float, int]]) -> list[dict]:
    selected = []
    for dx, seed in case_specs:
        match = None
        for row in rows:
            if abs(row["dx"] - dx) < 1e-12 and row["seed"] == seed:
                match = row
                break
        if match is None:
            raise ValueError(f"Could not find representative case dx={dx}, seed={seed} in the saved scan results.")
        selected.append(match)
    return selected


def build_model(config: dict, dx: float) -> AxionModel:
    return AxionModel(
        Ti=float(config["Ti"]),
        T0=float(config["T0"]),
        m0=float(config["m0"]),
        n=float(config["n"]),
        H_ref=float(config["H_ref"]),
        T_ref=float(config["T_ref"]),
        dx=dx,
    )


def set_clean_3d_axes(ax: plt.Axes, shape: tuple[int, int, int], elev: float, azim: float) -> None:
    nx, ny, nz = shape
    ax.set_xlim(0, nx)
    ax.set_ylim(0, ny)
    ax.set_zlim(0, nz)
    ax.set_box_aspect((nx, ny, nz))
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.view_init(elev=elev, azim=azim)
    ax.set_facecolor("white")
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor("0.82")

    ticks = [0, shape[0] // 2, shape[0]]
    ax.set_xticks(ticks)
    ax.set_yticks([0, shape[1] // 2, shape[1]])
    ax.set_zticks([0, shape[2] // 2, shape[2]])


def compute_shared_level(values: list[np.ndarray], quantile: float, min_floor: float) -> float:
    flat = np.concatenate([np.abs(volume).ravel() for volume in values])
    auto = max(min_floor, float(np.quantile(flat, quantile)))
    max_allowed = min(float(np.max(np.abs(volume))) for volume in values) * 0.9
    if max_allowed > 0:
        auto = min(auto, max_allowed)
    return auto


def regenerate_case_volume(case: dict, config: dict, cache_path: Path) -> dict:
    model = build_model(config, case["dx"])
    hist = run_simulation(
        shape=case["shape"],
        model=model,
        u_max=float(config["u_max"]),
        du=float(config["du"]),
        seed=case["seed"],
        overdamped=False,
        store_every=int(config["store_every"]),
        snapshot_every=int(config.get("snapshot_every", 1_000_000)),
        compute_correlator=False,
        correlator_max_r=None,
    )

    psi_final = float(hist["Psi"][-1])
    u_osc = find_u_osc(hist["u"], hist["mu"], target=float(config.get("oscillation_target", 3.0)))
    r_uosc = value_at_u(hist["u"], hist["R"], u_osc)
    np.savez_compressed(
        cache_path,
        initial_theta=hist["snapshots"][0],
        final_theta=hist["final_theta"],
        Psi_final=psi_final,
        u_osc=u_osc,
        R_uosc=r_uosc,
        dx=case["dx"],
        seed=case["seed"],
        shape=np.array(case["shape"], dtype=int),
    )
    return {
        "initial_theta": hist["snapshots"][0],
        "final_theta": hist["final_theta"],
        "Psi_final": psi_final,
        "u_osc": u_osc,
        "R_uosc": r_uosc,
    }


def load_or_build_case(case: dict, config: dict, data_dir: Path, force_rerun: bool) -> dict:
    cache_path = data_dir / f"representative_volume_cache_dx{dx_tag(case['dx'])}_seed{case['seed']}.npz"
    if cache_path.exists() and not force_rerun:
        with np.load(cache_path) as cached:
            payload = {
                "initial_theta": cached["initial_theta"],
                "final_theta": cached["final_theta"],
                "Psi_final": float(cached["Psi_final"]),
                "u_osc": float(cached["u_osc"]),
                "R_uosc": float(cached["R_uosc"]),
            }
    else:
        print(
            f"Generating representative volume cache for dx={case['dx']:.1f}, seed={case['seed']} -> {cache_path.name}"
        )
        payload = regenerate_case_volume(case, config, cache_path)

    residual = wrap_angle(payload["final_theta"] - payload["Psi_final"])
    return {
        **case,
        **payload,
        "residual": residual,
        "cache_path": cache_path,
    }


def make_residual_voxel_plot(
    case: dict,
    threshold: float,
    figures_dir: Path,
    dpi: int,
    elev: float,
    azim: float,
) -> list[Path]:
    residual = case["residual"]
    positive = residual >= threshold
    negative = residual <= -threshold
    filled = positive | negative
    if not np.any(filled):
        raise RuntimeError(f"No voxels survived thresholding for dx={case['dx']}, seed={case['seed']}.")

    colors = np.zeros(filled.shape + (4,), dtype=float)
    colors[positive] = (0.79, 0.24, 0.29, 0.85)
    colors[negative] = (0.18, 0.44, 0.70, 0.85)

    fig = plt.figure(figsize=(7.2, 6.7), constrained_layout=True)
    ax = fig.add_subplot(111, projection="3d")
    ax.voxels(filled, facecolors=colors, edgecolor=None, shade=False)
    set_clean_3d_axes(ax, residual.shape, elev=elev, azim=azim)
    ax.set_title(
        f"Residual voxel view, dx={case['dx']:.1f}, seed={case['seed']}\n"
        f"|delta_theta| >= {threshold:.3f}",
        pad=12,
    )
    ax.text2D(0.03, 0.95, "red: positive, blue: negative", transform=ax.transAxes, fontsize=10)

    stem = figures_dir / f"representative_3d_residual_voxel_dx{dx_tag(case['dx'])}_seed{case['seed']}"
    return save_figure_pair(fig, stem, dpi=dpi)


def add_isosurface(ax: plt.Axes, volume: np.ndarray, level: float, color: str, alpha: float) -> None:
    verts, faces, _, _ = marching_cubes(volume, level=level, spacing=(1.0, 1.0, 1.0))
    mesh = Poly3DCollection(verts[faces], facecolor=color, edgecolor="none", alpha=alpha)
    ax.add_collection3d(mesh)


def make_residual_isosurface_plot(
    case: dict,
    level: float,
    figures_dir: Path,
    dpi: int,
    elev: float,
    azim: float,
) -> list[Path]:
    residual = case["residual"]
    if float(np.max(residual)) <= level or float(np.min(residual)) >= -level:
        raise RuntimeError(f"Isosurface level {level:.3f} is out of range for dx={case['dx']}, seed={case['seed']}.")

    fig = plt.figure(figsize=(7.2, 6.7), constrained_layout=True)
    ax = fig.add_subplot(111, projection="3d")
    add_isosurface(ax, residual, level=level, color=POSITIVE_COLOR, alpha=0.62)
    add_isosurface(ax, residual, level=-level, color=NEGATIVE_COLOR, alpha=0.62)
    set_clean_3d_axes(ax, residual.shape, elev=elev, azim=azim)
    ax.set_title(
        f"Residual isosurfaces, dx={case['dx']:.1f}, seed={case['seed']}\n"
        f"red: +c, blue: -c, c={level:.3f}",
        pad=12,
    )

    stem = figures_dir / f"representative_3d_residual_isosurface_dx{dx_tag(case['dx'])}_seed{case['seed']}"
    return save_figure_pair(fig, stem, dpi=dpi)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate true 3D residual visualizations for representative runs.")
    parser.add_argument("--config-path", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--cases-path", type=Path, default=DEFAULT_CASES_PATH)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--case",
        action="append",
        default=[],
        help="Representative case as dx:seed, e.g. 1.0:0. Defaults to dx=1.0,seed=0 and dx=4.0,seed=2.",
    )
    parser.add_argument("--voxel-quantile", type=float, default=0.95)
    parser.add_argument("--iso-quantile", type=float, default=0.85)
    parser.add_argument("--voxel-threshold", type=float, default=None)
    parser.add_argument("--iso-level", type=float, default=None)
    parser.add_argument("--min-threshold", type=float, default=0.05)
    parser.add_argument("--dpi", type=int, default=280)
    parser.add_argument("--elev", type=float, default=DEFAULT_VIEW[0])
    parser.add_argument("--azim", type=float, default=DEFAULT_VIEW[1])
    parser.add_argument("--force-rerun", action="store_true")
    return parser


def parse_case_spec(text: str) -> tuple[float, int]:
    try:
        dx_text, seed_text = text.split(":")
        return float(dx_text), int(seed_text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid case spec '{text}', expected dx:seed.") from exc


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    apply_style()

    config = load_json(args.config_path)
    available_cases = load_representative_cases(args.cases_path)
    case_specs = [parse_case_spec(text) for text in args.case] if args.case else list(DEFAULT_CASE_SPECS)
    representative_cases = select_cases(available_cases, case_specs)
    data_dir = args.output_root / "data"
    figures_dir = args.output_root / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    cases = [load_or_build_case(case, config, data_dir, args.force_rerun) for case in representative_cases]
    residuals = [case["residual"] for case in cases]

    voxel_threshold = (
        args.voxel_threshold
        if args.voxel_threshold is not None
        else compute_shared_level(residuals, args.voxel_quantile, args.min_threshold)
    )
    iso_level = (
        args.iso_level
        if args.iso_level is not None
        else compute_shared_level(residuals, args.iso_quantile, args.min_threshold)
    )

    created_files: List[Path] = []
    for case in cases:
        created_files.extend(
            make_residual_voxel_plot(
                case,
                threshold=voxel_threshold,
                figures_dir=figures_dir,
                dpi=args.dpi,
                elev=args.elev,
                azim=args.azim,
            )
        )
        created_files.extend(
            make_residual_isosurface_plot(
                case,
                level=iso_level,
                figures_dir=figures_dir,
                dpi=args.dpi,
                elev=args.elev,
                azim=args.azim,
            )
        )

    summary = {
        "config_path": str(args.config_path),
        "cases_path": str(args.cases_path),
        "selected_cases": [{"dx": float(case["dx"]), "seed": int(case["seed"])} for case in representative_cases],
        "voxel_threshold": float(voxel_threshold),
        "iso_level": float(iso_level),
        "camera": {"elev": float(args.elev), "azim": float(args.azim)},
        "created_files": [str(path) for path in created_files],
        "cache_files": [str(case["cache_path"]) for case in cases],
        "raw_theta_plot": {
            "created": False,
            "reason": (
                "Skipped raw theta 3D plotting because the wrapped phase field is branch-cut dependent; "
                "the residual field around Psi_final is the physically interpretable 3D structure."
            ),
        },
        "method": {
            "voxel": "matplotlib 3D voxels with shared thresholded positive/negative residual regions",
            "isosurface": "scikit-image marching_cubes rendered with matplotlib Poly3DCollection",
        },
    }
    summary_path = data_dir / "representative_3d_volume_plot_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")

    print("Representative 3D volume plotting summary")
    print(f"  voxel threshold = {voxel_threshold:.4f}")
    print(f"  isosurface level = {iso_level:.4f}")
    print("  raw theta 3D plot skipped: wrapped phase is less interpretable than residual around Psi_final")
    print("Created files:")
    for path in created_files:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
