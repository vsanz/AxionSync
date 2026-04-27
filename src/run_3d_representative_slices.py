from __future__ import annotations

import argparse
from pathlib import Path

from axion_study import DEFAULT_OUTPUT_ROOT, StudyConfig, run_study


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate the representative 3D slice and residual figures.")
    parser.add_argument("--u-max", type=float, default=4.2)
    parser.add_argument("--du", type=float, default=2e-3)
    parser.add_argument("--store-every", type=int, default=20)
    parser.add_argument("--snapshot-every", type=int, default=1_000_000)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-prefix", default="3d_representative")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    config = StudyConfig(
        u_max=args.u_max,
        du=args.du,
        store_every=args.store_every,
        snapshot_every=args.snapshot_every,
        output_root=args.output_root,
        output_prefix=args.output_prefix,
        baseline_seeds=(0,),
        size_scan_shapes=((32, 32, 32),),
        size_scan_seeds=(0,),
        dx_scan_values=(1.0, 4.0),
        dx_scan_seeds=(0, 2),
        representative_cases=((1.0, 0, "dx=1.0"), (4.0, 2, "dx=4.0")),
    )

    result = run_study(config)
    print("\nRepresentative figures saved under:")
    print(f"  {result['figures_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
