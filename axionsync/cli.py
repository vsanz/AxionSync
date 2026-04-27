from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence, Tuple

from .scans import ScanConfig, run_scan, save_scan_outputs


DEFAULTS = {
    2: {
        "sizes": ("64x64", "96x96", "128x128"),
        "dx_values": (1.0,),
        "seeds": tuple(range(8)),
        "compute_correlator": True,
        "correlator_max_r": 40,
        "output_tag": "scan_2d",
    },
    3: {
        "sizes": ("24x24x24", "32x32x32"),
        "dx_values": (1.0, 4.0),
        "seeds": (0, 1, 2),
        "compute_correlator": False,
        "correlator_max_r": None,
        "output_tag": "scan_3d",
    },
}


def _parse_shape(text: str, dimension: int) -> Tuple[int, ...]:
    parts = tuple(int(piece) for piece in text.lower().split("x"))
    if len(parts) != dimension:
        raise argparse.ArgumentTypeError(f"Expected a {dimension}D shape like {'x'.join(['64'] * dimension)}.")
    return parts


def build_parser(dimension: int) -> argparse.ArgumentParser:
    defaults = DEFAULTS[dimension]
    parser = argparse.ArgumentParser(description=f"Run a {dimension}D axion scan.")
    parser.add_argument(
        "--sizes",
        nargs="+",
        default=list(defaults["sizes"]),
        help="Box sizes like 64x64 or 32x32x32.",
    )
    parser.add_argument("--dx-values", nargs="+", type=float, default=list(defaults["dx_values"]))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(defaults["seeds"]))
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
    parser.add_argument("--oscillation-target", type=float, default=3.0)
    parser.add_argument("--order-threshold", type=float, default=0.5)
    parser.add_argument("--correlator-max-r", type=int, default=defaults["correlator_max_r"])
    parser.add_argument("--compute-correlator", action="store_true", default=defaults["compute_correlator"])
    parser.add_argument("--no-correlator", action="store_true", help="Disable correlator evaluation.")
    parser.add_argument("--overdamped", action="store_true")
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--output-tag", default=defaults["output_tag"])
    return parser


def config_from_args(args: argparse.Namespace, dimension: int) -> ScanConfig:
    sizes = tuple(_parse_shape(text, dimension) for text in args.sizes)
    compute_correlator = args.compute_correlator and not args.no_correlator
    return ScanConfig(
        dimension=dimension,
        sizes=sizes,
        dx_values=tuple(args.dx_values),
        seeds=tuple(args.seeds),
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
        compute_correlator=compute_correlator,
        correlator_max_r=args.correlator_max_r,
        oscillation_target=args.oscillation_target,
        order_threshold=args.order_threshold,
        overdamped=args.overdamped,
        output_root=args.output_root,
        output_tag=args.output_tag,
    )


def run_from_argv(dimension: int, argv: Sequence[str] | None = None) -> int:
    parser = build_parser(dimension)
    args = parser.parse_args(argv)
    config = config_from_args(args, dimension)
    result = run_scan(config)
    result = save_scan_outputs(result)

    print("\nSaved data files:")
    for path in result.saved_data_paths or []:
        print(f"  {path}")

    print("\nSaved figure files:")
    for path in result.saved_figure_paths or []:
        print(f"  {path}")

    return 0
