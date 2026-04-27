from __future__ import annotations

import argparse
from pathlib import Path

from axion_study import DEFAULT_OUTPUT_ROOT, StudyConfig, run_study


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the 3D axion phase-ordering robustness study.")
    parser.add_argument("--u-max", type=float, default=4.2)
    parser.add_argument("--du", type=float, default=2e-3)
    parser.add_argument("--store-every", type=int, default=20)
    parser.add_argument("--snapshot-every", type=int, default=1_000_000)
    parser.add_argument("--baseline-seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--size-seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--dx-seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--dx-values", nargs="+", type=float, default=[1.0, 2.0, 4.0, 8.0])
    parser.add_argument("--size-scan-shapes", nargs="+", default=["24x24x24", "32x32x32", "40x40x40"])
    parser.add_argument("--include-size-48", action="store_true")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-prefix", default="3d_study")
    parser.add_argument("--Ti", type=float, default=5.0)
    parser.add_argument("--T0", type=float, default=0.15)
    parser.add_argument("--m0", type=float, default=5e-2)
    parser.add_argument("--n", type=float, default=4.0)
    parser.add_argument("--H-ref", dest="H_ref", type=float, default=1.0)
    parser.add_argument("--T-ref", dest="T_ref", type=float, default=1.0)
    parser.add_argument("--coherence-threshold", type=float, default=0.5)
    return parser


def parse_shape(text: str) -> tuple[int, int, int]:
    pieces = tuple(int(piece) for piece in text.lower().split("x"))
    if len(pieces) != 3:
        raise argparse.ArgumentTypeError("3D sizes must look like 32x32x32.")
    return pieces


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    config = StudyConfig(
        Ti=args.Ti,
        T0=args.T0,
        m0=args.m0,
        n=args.n,
        H_ref=args.H_ref,
        T_ref=args.T_ref,
        u_max=args.u_max,
        du=args.du,
        store_every=args.store_every,
        snapshot_every=args.snapshot_every,
        coherence_threshold=args.coherence_threshold,
        baseline_seeds=tuple(args.baseline_seeds),
        size_scan_shapes=tuple(parse_shape(text) for text in args.size_scan_shapes),
        size_scan_seeds=tuple(args.size_seeds),
        dx_scan_seeds=tuple(args.dx_seeds),
        dx_scan_values=tuple(args.dx_values),
        output_root=args.output_root,
        output_prefix=args.output_prefix,
        include_size_48=args.include_size_48,
    )

    result = run_study(config)

    print("\nSaved data files under:")
    print(f"  {result['data_dir']}")
    print("\nSaved figure files under:")
    print(f"  {result['figures_dir']}")

    print("\n3D dx scan summary:")
    for row in result["dx_summary_rows"]:
        print(
            f"  dx={row['dx']:>4g}: "
            f"R(u_osc)={row['R_uosc_mean']:.4f} +/- {row['R_uosc_std']:.4f}, "
            f"u_coh={row['u_coh_mean']:.4f} +/- {row['u_coh_std']:.4f}, "
            f"R_final={row['R_final_mean']:.4f} +/- {row['R_final_std']:.4f}"
        )

    print("\n3D size scan summary:")
    for row in result["size_summary_rows"]:
        print(
            f"  L={row['L']:>2d}: "
            f"R(u_osc)={row['R_uosc_mean']:.4f} +/- {row['R_uosc_std']:.4f}, "
            f"u_coh={row['u_coh_mean']:.4f} +/- {row['u_coh_std']:.4f}, "
            f"R_final={row['R_final_mean']:.4f} +/- {row['R_final_std']:.4f}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
