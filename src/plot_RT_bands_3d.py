from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from axion_core import AxionModel, run_simulation
from axion_study import DEFAULT_OUTPUT_ROOT, apply_paper_style, save_figure_pair


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "outputs" / "data"
SUPPLEMENTAL_HISTORY_FILENAME = "3d_RT_bands_3d_supplemental_histories.csv"

DEFAULT_DX_VALUES = (1.0, 4.0)
HISTORY_FILES = (
    DATA_DIR / SUPPLEMENTAL_HISTORY_FILENAME,
    DATA_DIR / "3d_size_dependence_dx1p0_histories.csv",
    DATA_DIR / "3d_study_histories.csv",
    DATA_DIR / "3d_size_dependence_dx4p0_histories.csv",
)
RUN_SUMMARY_FILES = (
    DATA_DIR / "3d_size_dependence_dx1p0_run_summary.csv",
    DATA_DIR / "3d_study_run_summary.csv",
    DATA_DIR / "3d_size_dependence_dx4p0_run_summary.csv",
)
CONFIG_FILES_BY_DX = {
    1.0: DATA_DIR / "3d_size_dependence_dx1p0_config.json",
    4.0: DATA_DIR / "3d_size_dependence_dx4p0_config.json",
}
FALLBACK_CONFIG_PATH = DATA_DIR / "3d_study_config.json"
COLORS = {1.0: "#1f77b4", 4.0: "#d62728"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot paper-ready R(T) bands for the saved 3D full-dynamics study."
    )
    parser.add_argument("--dx-values", nargs="+", type=float, default=list(DEFAULT_DX_VALUES))
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-stem", default="3d_full_dynamics_RT_bands_dx1_dx4")
    parser.add_argument("--sigma-multiplier", type=float, default=1.0)
    parser.add_argument("--linear-x", action="store_true")
    parser.add_argument("--log-y", action="store_true")
    parser.add_argument(
        "--allow-rerun-missing",
        dest="allow_rerun_missing",
        action="store_true",
        default=True,
        help="Rerun only missing histories if full time series are not saved yet.",
    )
    parser.add_argument(
        "--no-rerun-missing",
        dest="allow_rerun_missing",
        action="store_false",
        help="Fail instead of rerunning missing histories.",
    )
    return parser


def dx_tag(dx: float) -> str:
    return f"{dx:g}".replace(".", "p")


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _spec_key(dx: float, L: int, seed: int) -> Tuple[float, int, int]:
    return float(dx), int(L), int(seed)


def _sorted_rows(rows: Iterable[dict]) -> List[dict]:
    return sorted(rows, key=lambda row: float(row["u"]))


def load_history_records(
    history_paths: Sequence[Path],
    dx_values: Sequence[float],
) -> Tuple[Dict[Tuple[float, int, int], dict], List[Path]]:
    selected_dx = {float(dx) for dx in dx_values}
    per_spec_rows: Dict[Tuple[float, int, int], List[dict]] = {}
    source_by_spec: Dict[Tuple[float, int, int], Path] = {}
    files_read: List[Path] = []

    for path in history_paths:
        if not path.exists():
            continue
        files_read.append(path)
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                dx = float(row["dx"])
                if dx not in selected_dx:
                    continue
                spec = _spec_key(dx, int(row["L"]), int(row["seed"]))
                if spec not in per_spec_rows:
                    per_spec_rows[spec] = [row]
                    source_by_spec[spec] = path
                elif source_by_spec[spec] == path:
                    per_spec_rows[spec].append(row)

    records: Dict[Tuple[float, int, int], dict] = {}
    for spec, rows in per_spec_rows.items():
        ordered = _sorted_rows(rows)
        records[spec] = {
            "dx": spec[0],
            "L": spec[1],
            "seed": spec[2],
            "shape_label": ordered[0]["shape_label"],
            "study_tags": ordered[0]["study_tags"],
            "u": np.array([float(row["u"]) for row in ordered], dtype=float),
            "T": np.array([float(row["T"]) for row in ordered], dtype=float),
            "mu": np.array([float(row["mu"]) for row in ordered], dtype=float),
            "R": np.array([float(row["R"]) for row in ordered], dtype=float),
            "Psi": np.array([float(row["Psi"]) for row in ordered], dtype=float),
        }
    return records, files_read


def load_expected_run_specs(
    summary_paths: Sequence[Path],
    dx_values: Sequence[float],
) -> Tuple[Dict[float, List[Tuple[float, int, int]]], List[Path]]:
    selected_dx = {float(dx) for dx in dx_values}
    seen: set[Tuple[float, int, int]] = set()
    specs_by_dx: Dict[float, List[Tuple[float, int, int]]] = {float(dx): [] for dx in selected_dx}
    files_read: List[Path] = []

    for path in summary_paths:
        if not path.exists():
            continue
        files_read.append(path)
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                dx = float(row["dx"])
                if dx not in selected_dx:
                    continue
                spec = _spec_key(dx, int(row["L"]), int(row["seed"]))
                if spec in seen:
                    continue
                seen.add(spec)
                specs_by_dx[dx].append(spec)

    for dx in specs_by_dx:
        specs_by_dx[dx].sort(key=lambda spec: (spec[1], spec[2]))
    return specs_by_dx, files_read


def missing_specs(
    records: Dict[Tuple[float, int, int], dict],
    expected_specs_by_dx: Dict[float, List[Tuple[float, int, int]]],
) -> Dict[float, List[Tuple[float, int, int]]]:
    missing: Dict[float, List[Tuple[float, int, int]]] = {}
    for dx, specs in expected_specs_by_dx.items():
        absent = [spec for spec in specs if spec not in records]
        if absent:
            missing[dx] = absent
    return missing


def build_model_from_config(config: dict, dx: float) -> AxionModel:
    return AxionModel(
        Ti=float(config["Ti"]),
        T0=float(config["T0"]),
        m0=float(config["m0"]),
        n=float(config["n"]),
        H_ref=float(config["H_ref"]),
        T_ref=float(config["T_ref"]),
        dx=float(dx),
    )


def history_rows_from_run(hist: dict, dx: float, L: int, seed: int) -> List[dict]:
    shape_text = f"{L}x{L}x{L}"
    rows: List[dict] = []
    for index, u in enumerate(hist["u"]):
        rows.append(
            {
                "shape_label": shape_text,
                "L": L,
                "dx": dx,
                "seed": seed,
                "study_tags": "rt_bands_reconstructed",
                "u": float(u),
                "T": float(hist["T"][index]),
                "mu": float(hist["mu"][index]),
                "R": float(hist["R"][index]),
                "Psi": float(hist["Psi"][index]),
                "Egrad": float(hist["Egrad"][index]),
                "Ekin": float(hist["Ekin"][index]),
            }
        )
    return rows


def append_supplemental_history_rows(path: Path, rows: Sequence[dict]) -> None:
    fieldnames = ["shape_label", "L", "dx", "seed", "study_tags", "u", "T", "mu", "R", "Psi", "Egrad", "Ekin"]
    existing_rows: Dict[Tuple[float, int, int, float], dict] = {}

    if path.exists():
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                key = (float(row["dx"]), int(row["L"]), int(row["seed"]), float(row["u"]))
                existing_rows[key] = row

    for row in rows:
        key = (float(row["dx"]), int(row["L"]), int(row["seed"]), float(row["u"]))
        existing_rows[key] = row

    ordered_rows = sorted(existing_rows.values(), key=lambda row: (float(row["dx"]), int(row["L"]), int(row["seed"]), float(row["u"])))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(ordered_rows)


def rerun_missing_histories(
    missing_by_dx: Dict[float, List[Tuple[float, int, int]]],
    supplemental_history_path: Path,
) -> Tuple[List[dict], List[Path]]:
    new_rows: List[dict] = []
    files_read: List[Path] = []

    for dx in sorted(missing_by_dx):
        config_path = CONFIG_FILES_BY_DX.get(dx, FALLBACK_CONFIG_PATH)
        config = load_json(config_path)
        files_read.append(config_path)
        model = build_model_from_config(config, dx)

        for _, L, seed in missing_by_dx[dx]:
            shape = (L, L, L)
            print(f"Reconstructing missing history: dx={dx:g}, L={L}, seed={seed}")
            hist = run_simulation(
                shape=shape,
                model=model,
                u_max=float(config["u_max"]),
                du=float(config["du"]),
                seed=seed,
                overdamped=False,
                store_every=int(config["store_every"]),
                snapshot_every=int(config["snapshot_every"]),
                compute_correlator=False,
                correlator_max_r=None,
            )
            new_rows.extend(history_rows_from_run(hist, dx=dx, L=L, seed=seed))

    if new_rows:
        append_supplemental_history_rows(supplemental_history_path, new_rows)
    return new_rows, files_read


def crossing_temperature(u: np.ndarray, mu: np.ndarray, T: np.ndarray, target: float = 3.0) -> float:
    above = np.where(mu >= target)[0]
    if above.size == 0:
        return np.nan
    index = int(above[0])
    if index == 0:
        return float(T[0])
    u0, u1 = float(u[index - 1]), float(u[index])
    mu0, mu1 = float(mu[index - 1]), float(mu[index])
    if mu1 == mu0:
        u_cross = u1
    else:
        frac = (target - mu0) / (mu1 - mu0)
        u_cross = u0 + frac * (u1 - u0)
    logT = np.interp(u_cross, u, np.log(T))
    return float(np.exp(logT))


def common_u_grid(records: Sequence[dict]) -> np.ndarray:
    u_start = max(float(record["u"][0]) for record in records)
    u_stop = min(float(record["u"][-1]) for record in records)
    npoints = max(len(record["u"]) for record in records)
    return np.linspace(u_start, u_stop, npoints)


def interpolate_group(records: Sequence[dict]) -> dict:
    grid = common_u_grid(records)
    interpolated = np.array([np.interp(grid, record["u"], record["R"]) for record in records], dtype=float)
    logT = np.interp(grid, records[0]["u"], np.log(records[0]["T"]))
    T_grid = np.exp(logT)
    T_osc_values = np.array([crossing_temperature(record["u"], record["mu"], record["T"]) for record in records], dtype=float)
    return {
        "u": grid,
        "T": T_grid,
        "R_mean": np.mean(interpolated, axis=0),
        "R_std": np.std(interpolated, axis=0),
        "T_osc": float(np.nanmean(T_osc_values)),
        "nruns": len(records),
        "L_values": sorted({record["L"] for record in records}),
        "seeds": sorted({record["seed"] for record in records}),
    }


def make_plot(
    group_stats: Dict[float, dict],
    stem: Path,
    sigma_multiplier: float,
    log_y: bool = False,
    linear_x: bool = False,
) -> List[Path]:
    fig, ax = plt.subplots(figsize=(8.0, 5.4))
    log_floor = None

    if log_y:
        positive_values = []
        for stats in group_stats.values():
            mean = stats["R_mean"]
            std = stats["R_std"]
            lower = mean - sigma_multiplier * std
            positive_values.extend(mean[mean > 0.0].tolist())
            positive_values.extend(lower[lower > 0.0].tolist())
        min_positive = min(positive_values) if positive_values else 1e-4
        log_floor = max(1e-4, 10.0 ** np.floor(np.log10(min_positive)))

    for dx in sorted(group_stats):
        stats = group_stats[dx]
        T_plot = stats["T"][::-1]
        mean_plot = stats["R_mean"][::-1]
        std_plot = stats["R_std"][::-1]
        color = COLORS.get(dx)
        band = sigma_multiplier * std_plot
        lower_bound = log_floor if log_y and log_floor is not None else 0.0
        lower = np.clip(mean_plot - band, lower_bound, 1.0)
        upper = np.clip(mean_plot + band, 0.0, 1.0)
        ax.fill_between(T_plot, lower, upper, color=color, alpha=0.30, linewidth=0.0, zorder=1)
        ax.plot(T_plot, lower, color=color, alpha=0.55, linewidth=1.0, zorder=2)
        ax.plot(T_plot, upper, color=color, alpha=0.55, linewidth=1.0, zorder=2)
        ax.plot(T_plot, mean_plot, color=color, label=rf"$\Delta x={dx:g}$", linewidth=2.4, zorder=3)

    T_osc = float(np.nanmean([stats["T_osc"] for stats in group_stats.values()]))
    ax.axvline(T_osc, color="0.25", linestyle="--", linewidth=1.6, label=r"$T_{\rm osc}$")

    if not linear_x:
        ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel(r"$T$")
    ax.set_ylabel(r"$R(T)$")
    if log_y:
        ax.set_yscale("log")
        ax.set_ylim(log_floor, 1.02)
    else:
        ax.set_ylim(0.0, 1.02)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    return save_figure_pair(fig, stem)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    apply_paper_style()

    data_dir = args.output_root / "data"
    figures_dir = args.output_root / "figures"
    supplemental_history_path = data_dir / SUPPLEMENTAL_HISTORY_FILENAME
    data_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    history_paths = [
        supplemental_history_path if path.name == SUPPLEMENTAL_HISTORY_FILENAME else data_dir / path.name
        for path in HISTORY_FILES
    ]
    summary_paths = [
        data_dir / path.name if path.parent == DATA_DIR else path
        for path in RUN_SUMMARY_FILES
    ]

    records, history_files_read = load_history_records(history_paths, args.dx_values)
    expected_specs_by_dx, summary_files_read = load_expected_run_specs(summary_paths, args.dx_values)
    missing_by_dx = missing_specs(records, expected_specs_by_dx)
    rerun_rows: List[dict] = []
    config_files_read: List[Path] = []

    if missing_by_dx:
        if not args.allow_rerun_missing:
            pieces = []
            for dx, specs in sorted(missing_by_dx.items()):
                pieces.append(f"dx={dx:g}: {len(specs)} missing histories")
            raise SystemExit("Missing histories required for R(T) plot: " + ", ".join(pieces))
        rerun_rows, config_files_read = rerun_missing_histories(missing_by_dx, supplemental_history_path)
        records, history_files_read = load_history_records(history_paths, args.dx_values)

    group_stats: Dict[float, dict] = {}
    for dx in sorted({float(dx) for dx in args.dx_values}):
        specs = expected_specs_by_dx.get(dx, [])
        group_records = [records[spec] for spec in specs if spec in records]
        if len(group_records) != len(specs):
            raise SystemExit(f"Incomplete histories remain for dx={dx:g}: found {len(group_records)} of {len(specs)} runs.")
        if not group_records:
            raise SystemExit(f"No histories available for dx={dx:g}.")
        group_stats[dx] = interpolate_group(group_records)

    created_paths = make_plot(
        group_stats,
        figures_dir / args.output_stem,
        sigma_multiplier=args.sigma_multiplier,
        log_y=args.log_y,
        linear_x=args.linear_x,
    )

    print("\nFiles read:")
    for path in history_files_read + summary_files_read + config_files_read:
        print(f"  {path}")

    for dx in sorted(group_stats):
        stats = group_stats[dx]
        L_text = ", ".join(str(value) for value in stats["L_values"])
        print(f"\nDelta x={dx:g}:")
        print(f"  runs used: {stats['nruns']}")
        print(f"  L values: {L_text}")

    if rerun_rows:
        regenerated = sorted({(float(row['dx']), int(row['L']), int(row['seed'])) for row in rerun_rows})
        print(f"\nReconstructed {len(regenerated)} missing run histories and cached them in:")
        print(f"  {supplemental_history_path}")

    print("\nSaved figure files:")
    for path in created_paths:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
