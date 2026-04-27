from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from axion_core import wrap_angle
from axion_study import DEFAULT_OUTPUT_ROOT, apply_paper_style, save_figure_pair


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot representative 3D central slices with a shared residual color scale."
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--output-stem",
        default="3d_study_representative_slices_common_residual_scale",
    )
    return parser


def central_slice(theta: np.ndarray) -> tuple[np.ndarray, int]:
    kz = theta.shape[2] // 2
    return theta[:, :, kz], kz


def load_case(path: Path) -> dict:
    with np.load(path) as data:
        initial_theta = data["initial_theta"]
        final_theta = data["final_theta"]
        psi_final = float(data["Psi_final"])
        r_uosc = float(data["R_uosc"])
        dx = float(data["dx"])
        seed = int(data["seed"])

    initial_slice, kz = central_slice(initial_theta)
    final_slice, _ = central_slice(final_theta)
    residual = wrap_angle(final_slice - psi_final)
    return {
        "dx": dx,
        "seed": seed,
        "kz": kz,
        "R_uosc": r_uosc,
        "initial_slice": initial_slice,
        "final_slice": final_slice,
        "residual": residual,
    }


def copy_to_top_level(paths: Sequence[Path], output_root: Path) -> None:
    top_level = output_root.parent / "figures"
    top_level.mkdir(parents=True, exist_ok=True)
    for path in paths:
        target = top_level / path.name
        target.write_bytes(path.read_bytes())


def make_figure(cases: list[dict], stem: Path) -> list[Path]:
    residual_vmax = max(0.05, max(float(np.max(np.abs(case["residual"]))) for case in cases))

    fig, axes = plt.subplots(2, 3, figsize=(11.0, 7.2), constrained_layout=True)
    theta_image = None
    residual_image = None

    for row, case in enumerate(cases):
        dx_label = rf"$\Delta x={case['dx']:g}$"

        ax = axes[row, 0]
        theta_image = ax.imshow(case["initial_slice"], origin="lower", vmin=-np.pi, vmax=np.pi, cmap="twilight")
        ax.set_title(f"{dx_label}, initial", fontsize=12)
        ax.set_xlabel("x")
        ax.set_ylabel("y")

        ax = axes[row, 1]
        theta_image = ax.imshow(case["final_slice"], origin="lower", vmin=-np.pi, vmax=np.pi, cmap="twilight")
        ax.set_title(
            f"{dx_label}, final\nseed={case['seed']}, z={case['kz']}, R(u_osc)={case['R_uosc']:.4f}",
            fontsize=11,
        )
        ax.set_xlabel("x")
        ax.set_ylabel("y")

        ax = axes[row, 2]
        residual_image = ax.imshow(case["residual"], origin="lower", vmin=-residual_vmax, vmax=residual_vmax, cmap="RdBu_r")
        ax.set_title(
            f"{dx_label}, final residual\nseed={case['seed']}, z={case['kz']}",
            fontsize=11,
        )
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    cbar_theta = fig.colorbar(theta_image, ax=axes[:, :2], shrink=0.92)
    cbar_theta.set_label(r"$\theta$")
    cbar_residual = fig.colorbar(residual_image, ax=axes[:, 2], shrink=0.92)
    cbar_residual.set_label(r"$\delta\theta = \mathrm{wrap}(\theta-\Psi_{\rm final})$")
    fig.suptitle("Representative 3D central slices with common residual scale")
    return save_figure_pair(fig, stem)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    apply_paper_style()

    data_dir = args.output_root / "data"
    figures_dir = args.output_root / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    case_paths = [
        data_dir / "representative_volume_cache_dx1p0_seed0.npz",
        data_dir / "representative_volume_cache_dx4p0_seed2.npz",
    ]
    cases = [load_case(path) for path in case_paths]
    created_paths = make_figure(cases, figures_dir / args.output_stem)
    copy_to_top_level(created_paths, args.output_root)

    print("\nFiles read:")
    for path in case_paths:
        print(f"  {path}")

    residual_vmax = max(float(np.max(np.abs(case["residual"]))) for case in cases)
    print(f"\nShared residual color scale max: {residual_vmax:.4f}")

    print("\nSaved figure files:")
    for path in created_paths:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
