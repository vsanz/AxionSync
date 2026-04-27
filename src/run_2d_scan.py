from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from axion_core import AxionModel, run_simulation


DEFAULT_SIZES = ("64x64", "128x128")
DEFAULT_DX_VALUES = (1.0, 2.0, 4.0, 8.0)
DEFAULT_SEEDS = tuple(range(8))
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "figures"


def parse_shape(text: str) -> Tuple[int, int]:
    parts = tuple(int(piece) for piece in text.lower().split("x"))
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("2D sizes must look like 64x64.")
    return parts[0], parts[1]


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


def shape_label(shape: Tuple[int, int]) -> str:
    return f"{shape[0]}x{shape[1]}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Reproduce the notebook 2D dx scan and save PNG figures.")
    parser.add_argument("--sizes", nargs="+", default=list(DEFAULT_SIZES), help="2D sizes like 64x64 128x128.")
    parser.add_argument("--dx-values", nargs="+", type=float, default=list(DEFAULT_DX_VALUES))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--Ti", type=float, default=5.0)
    parser.add_argument("--T0", type=float, default=0.15)
    parser.add_argument("--m0", type=float, default=5e-2)
    parser.add_argument("--n", type=float, default=4.0)
    parser.add_argument("--H-ref", dest="H_ref", type=float, default=1.0)
    parser.add_argument("--T-ref", dest="T_ref", type=float, default=1.0)
    parser.add_argument("--u-max", type=float, default=4.2)
    parser.add_argument("--du", type=float, default=2e-3)
    parser.add_argument("--store-every", type=int, default=20)
    parser.add_argument("--snapshot-every", type=int, default=1_000_000)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def run_dx_scan(args: argparse.Namespace) -> Dict[Tuple[float, Tuple[int, int]], List[dict]]:
    grouped_runs: Dict[Tuple[float, Tuple[int, int]], List[dict]] = defaultdict(list)
    sizes = [parse_shape(text) for text in args.sizes]

    for dx in args.dx_values:
        print(f"\n================ dx = {dx} ================\n")
        model = AxionModel(
            Ti=args.Ti,
            T0=args.T0,
            m0=args.m0,
            n=args.n,
            H_ref=args.H_ref,
            T_ref=args.T_ref,
            dx=dx,
        )

        for shape in sizes:
            correlator_max_r = shape[0] // 2
            print(f"--- size {shape} ---")

            for seed in args.seeds:
                print(f"  seed {seed} ...", end="", flush=True)
                hist = run_simulation(
                    shape=shape,
                    model=model,
                    u_max=args.u_max,
                    du=args.du,
                    seed=seed,
                    overdamped=False,
                    store_every=args.store_every,
                    snapshot_every=args.snapshot_every,
                    compute_correlator=True,
                    correlator_max_r=correlator_max_r,
                )

                u_osc = find_u_osc(hist["u"], hist["mu"], target=3.0)
                grouped_runs[(dx, shape)].append(
                    {
                        "dx": dx,
                        "shape": shape,
                        "seed": seed,
                        "hist": hist,
                        "u_osc": u_osc,
                        "R_uosc": value_at_u(hist["u"], hist["R"], u_osc),
                    }
                )
                print(" done.")

    return grouped_runs


def save_mean_r_u_plot(
    grouped_runs: Dict[Tuple[float, Tuple[int, int]], List[dict]],
    shape: Tuple[int, int],
    dx_values: List[float],
    output_dir: Path,
) -> Path:
    plt.figure(figsize=(8, 5))

    for dx in dx_values:
        runs = grouped_runs[(dx, shape)]
        u_ref = runs[0]["hist"]["u"]
        r_stack = np.array([run["hist"]["R"] for run in runs], dtype=float)
        r_mean = np.mean(r_stack, axis=0)
        r_std = np.std(r_stack, axis=0)

        plt.plot(u_ref, r_mean, label=f"dx={dx:g}")
        plt.fill_between(u_ref, r_mean - r_std, r_mean + r_std, alpha=0.2)

    plt.xlabel("u = ln(Ti/T)")
    plt.ylabel("R(u)")
    plt.title(f"2D full dynamics: ensemble mean R(u), size={shape_label(shape)}")
    plt.legend()

    output_path = output_dir / f"2d_dx_scan_{shape_label(shape)}_mean_R_u.png"
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()
    return output_path


def save_r_uosc_vs_dx_plot(
    grouped_runs: Dict[Tuple[float, Tuple[int, int]], List[dict]],
    shape: Tuple[int, int],
    dx_values: List[float],
    output_dir: Path,
) -> Path:
    dx_plot = []
    mean_plot = []
    std_plot = []

    for dx in dx_values:
        runs = grouped_runs[(dx, shape)]
        values = np.array([run["R_uosc"] for run in runs], dtype=float)
        dx_plot.append(dx)
        mean_plot.append(np.nanmean(values))
        std_plot.append(np.nanstd(values))

    plt.figure(figsize=(7, 5))
    plt.errorbar(dx_plot, mean_plot, yerr=std_plot, marker="o", capsize=4)
    plt.xscale("log")
    plt.xlabel("dx")
    plt.ylabel("R(u_osc)")
    plt.title(f"2D full dynamics: order at oscillation onset, size={shape_label(shape)}")

    output_path = output_dir / f"2d_dx_scan_{shape_label(shape)}_R_uosc_vs_dx.png"
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()
    return output_path


def save_per_seed_r_uosc_plot(
    grouped_runs: Dict[Tuple[float, Tuple[int, int]], List[dict]],
    shape: Tuple[int, int],
    dx_values: List[float],
    output_dir: Path,
) -> Path:
    plt.figure(figsize=(9, 5))

    for index, dx in enumerate(dx_values):
        runs = grouped_runs[(dx, shape)]
        values = np.array([run["R_uosc"] for run in runs], dtype=float)
        x = np.full_like(values, fill_value=index, dtype=float)
        x = x + np.linspace(-0.10, 0.10, len(values))
        plt.scatter(x, values, s=40, label=f"dx={dx:g}")

    plt.xticks(range(len(dx_values)), [f"{dx:g}" for dx in dx_values])
    plt.ylabel("R(u_osc)")
    plt.xlabel("dx")
    plt.title(f"2D full dynamics: per-seed R(u_osc), size={shape_label(shape)}")
    plt.legend()

    output_path = output_dir / f"2d_dx_scan_{shape_label(shape)}_R_uosc_per_seed.png"
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()
    return output_path


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    grouped_runs = run_dx_scan(args)
    sizes = [parse_shape(text) for text in args.sizes]
    dx_values = list(args.dx_values)

    saved_paths = []
    for shape in sizes:
        saved_paths.append(save_mean_r_u_plot(grouped_runs, shape, dx_values, args.output_dir))
        saved_paths.append(save_r_uosc_vs_dx_plot(grouped_runs, shape, dx_values, args.output_dir))
        saved_paths.append(save_per_seed_r_uosc_plot(grouped_runs, shape, dx_values, args.output_dir))

    print("\nSaved figures:")
    for path in saved_paths:
        print(f"  {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
