from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .core import AxionModel, find_u_coh_from_R, find_u_osc, run_simulation, value_at_u
from .io_utils import ensure_output_dirs, shape_to_label, write_csv, write_json
from .plotting import save_scan_figures


@dataclass
class ScanConfig:
    dimension: int
    sizes: Tuple[Tuple[int, ...], ...]
    dx_values: Tuple[float, ...]
    seeds: Tuple[int, ...]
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
    compute_correlator: bool = False
    correlator_max_r: Optional[int] = None
    oscillation_target: float = 3.0
    order_threshold: float = 0.5
    overdamped: bool = False
    output_root: Path = Path("outputs")
    output_tag: str = "scan"


@dataclass
class ScanResult:
    config: ScanConfig
    records: List[dict]
    grouped: Dict[Tuple[float, Tuple[int, ...]], List[dict]]
    per_run_rows: List[dict]
    summary_rows: List[dict]
    representative_rows: List[dict]
    representative_records: List[dict]
    data_dir: Optional[Path] = None
    figures_dir: Optional[Path] = None
    saved_data_paths: Optional[List[Path]] = None
    saved_figure_paths: Optional[List[Path]] = None

    @property
    def unique_sizes(self) -> Tuple[Tuple[int, ...], ...]:
        return tuple(sorted({record["shape"] for record in self.records}))

    @property
    def unique_dx_values(self) -> Tuple[float, ...]:
        return tuple(sorted({record["dx"] for record in self.records}))


def _safe_mean_std(values: Sequence[float]) -> tuple[float, float]:
    array = np.array(values, dtype=float)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return np.nan, np.nan
    return float(np.mean(finite)), float(np.std(finite))


def _model_from_config(config: ScanConfig, dx: float) -> AxionModel:
    return AxionModel(
        Ti=config.Ti,
        T0=config.T0,
        m0=config.m0,
        n=config.n,
        H_ref=config.H_ref,
        T_ref=config.T_ref,
        dx=dx,
    )


def _build_record(config: ScanConfig, dx: float, shape: Tuple[int, ...], seed: int, hist: dict) -> dict:
    u = hist["u"]
    R = hist["R"]
    mu = hist["mu"]
    xi = hist["xi"]

    u_osc = find_u_osc(u, mu, target=config.oscillation_target)
    record = {
        "dimension": config.dimension,
        "dx": float(dx),
        "shape": tuple(shape),
        "shape_label": shape_to_label(shape),
        "L": int(shape[0]),
        "Nsites": int(np.prod(shape)),
        "seed": int(seed),
        "u_osc": u_osc,
        "R_uosc": value_at_u(u, R, u_osc),
        "u_coh": find_u_coh_from_R(u, R, threshold=config.order_threshold),
        "R_final": float(R[-1]),
        "Psi_final": float(hist["Psi"][-1]),
        "Egrad_final": float(hist["Egrad"][-1]),
        "Ekin_final": float(hist["Ekin"][-1]),
        "xi_uosc": value_at_u(u, xi, u_osc),
        "xi_final": float(xi[-1]) if np.isfinite(xi[-1]) else np.nan,
        "hist": hist,
    }
    return record


def _summary_row(dx: float, shape: Tuple[int, ...], records: Sequence[dict]) -> dict:
    row = {
        "dx": float(dx),
        "shape_label": shape_to_label(shape),
        "L": int(shape[0]),
        "Nsites": int(np.prod(shape)),
        "nruns": len(records),
    }
    for metric in [
        "u_osc",
        "R_uosc",
        "u_coh",
        "R_final",
        "Psi_final",
        "Egrad_final",
        "Ekin_final",
        "xi_uosc",
        "xi_final",
    ]:
        mean_value, std_value = _safe_mean_std([record[metric] for record in records])
        row[f"{metric}_mean"] = mean_value
        row[f"{metric}_std"] = std_value
    return row


def _representative_record(records: Sequence[dict]) -> dict:
    values = np.array([record["R_uosc"] for record in records], dtype=float)
    finite = np.where(np.isfinite(values))[0]
    if finite.size == 0:
        return records[0]
    mean_value = np.mean(values[finite])
    index = finite[np.argmin(np.abs(values[finite] - mean_value))]
    return records[int(index)]


def _flatten_record(record: dict) -> dict:
    return {
        "dimension": record["dimension"],
        "dx": record["dx"],
        "shape_label": record["shape_label"],
        "L": record["L"],
        "Nsites": record["Nsites"],
        "seed": record["seed"],
        "u_osc": record["u_osc"],
        "R_uosc": record["R_uosc"],
        "u_coh": record["u_coh"],
        "R_final": record["R_final"],
        "Psi_final": record["Psi_final"],
        "Egrad_final": record["Egrad_final"],
        "Ekin_final": record["Ekin_final"],
        "xi_uosc": record["xi_uosc"],
        "xi_final": record["xi_final"],
    }


def run_scan(config: ScanConfig) -> ScanResult:
    records: List[dict] = []
    grouped: Dict[Tuple[float, Tuple[int, ...]], List[dict]] = {}

    for dx in config.dx_values:
        model = _model_from_config(config, dx)
        print(f"\n=== dx = {dx:g} ===")
        for shape in config.sizes:
            print(f"--- size {shape} ---")
            group_key = (float(dx), tuple(shape))
            grouped[group_key] = []
            for seed in config.seeds:
                print(f"  seed {seed} ...", end="", flush=True)
                hist = run_simulation(
                    shape=shape,
                    model=model,
                    u_max=config.u_max,
                    du=config.du,
                    seed=seed,
                    overdamped=config.overdamped,
                    store_every=config.store_every,
                    snapshot_every=config.snapshot_every,
                    compute_correlator=config.compute_correlator,
                    correlator_max_r=config.correlator_max_r,
                )
                record = _build_record(config, dx, shape, seed, hist)
                grouped[group_key].append(record)
                records.append(record)
                print(" done.")

    per_run_rows = [_flatten_record(record) for record in records]
    per_run_rows.sort(key=lambda row: (row["dx"], row["L"], row["seed"]))

    summary_rows: List[dict] = []
    representative_rows: List[dict] = []
    representative_records: List[dict] = []

    for key in sorted(grouped, key=lambda item: (item[0], item[1][0], item[1])):
        dx, shape = key
        group_records = grouped[key]
        summary_rows.append(_summary_row(dx, shape, group_records))

        representative = _representative_record(group_records)
        representative_records.append(representative)
        representative_rows.append(
            {
                "dx": dx,
                "shape_label": shape_to_label(shape),
                "seed": representative["seed"],
                "R_uosc": representative["R_uosc"],
                "u_coh": representative["u_coh"],
                "R_final": representative["R_final"],
                "xi_uosc": representative["xi_uosc"],
                "xi_final": representative["xi_final"],
            }
        )

    return ScanResult(
        config=config,
        records=records,
        grouped=grouped,
        per_run_rows=per_run_rows,
        summary_rows=summary_rows,
        representative_rows=representative_rows,
        representative_records=representative_records,
    )


def save_scan_outputs(result: ScanResult) -> ScanResult:
    data_dir, figures_dir = ensure_output_dirs(result.config.output_root)
    result.data_dir = data_dir
    result.figures_dir = figures_dir

    config_path = data_dir / f"{result.config.output_tag}_config.json"
    per_run_path = data_dir / f"{result.config.output_tag}_per_run.csv"
    summary_path = data_dir / f"{result.config.output_tag}_summary.csv"
    representatives_path = data_dir / f"{result.config.output_tag}_representatives.csv"

    config_payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dimension": result.config.dimension,
        "sizes": [list(shape) for shape in result.config.sizes],
        "dx_values": list(result.config.dx_values),
        "seeds": list(result.config.seeds),
        "Ti": result.config.Ti,
        "T0": result.config.T0,
        "m0": result.config.m0,
        "n": result.config.n,
        "H_ref": result.config.H_ref,
        "T_ref": result.config.T_ref,
        "u_max": result.config.u_max,
        "du": result.config.du,
        "store_every": result.config.store_every,
        "snapshot_every": result.config.snapshot_every,
        "compute_correlator": result.config.compute_correlator,
        "correlator_max_r": result.config.correlator_max_r,
        "oscillation_target": result.config.oscillation_target,
        "order_threshold": result.config.order_threshold,
        "overdamped": result.config.overdamped,
        "output_root": str(result.config.output_root),
        "output_tag": result.config.output_tag,
    }

    write_json(config_path, config_payload)
    write_csv(
        per_run_path,
        result.per_run_rows,
        [
            "dimension",
            "dx",
            "shape_label",
            "L",
            "Nsites",
            "seed",
            "u_osc",
            "R_uosc",
            "u_coh",
            "R_final",
            "Psi_final",
            "Egrad_final",
            "Ekin_final",
            "xi_uosc",
            "xi_final",
        ],
    )
    write_csv(
        summary_path,
        result.summary_rows,
        [
            "dx",
            "shape_label",
            "L",
            "Nsites",
            "nruns",
            "u_osc_mean",
            "u_osc_std",
            "R_uosc_mean",
            "R_uosc_std",
            "u_coh_mean",
            "u_coh_std",
            "R_final_mean",
            "R_final_std",
            "Psi_final_mean",
            "Psi_final_std",
            "Egrad_final_mean",
            "Egrad_final_std",
            "Ekin_final_mean",
            "Ekin_final_std",
            "xi_uosc_mean",
            "xi_uosc_std",
            "xi_final_mean",
            "xi_final_std",
        ],
    )
    write_csv(
        representatives_path,
        result.representative_rows,
        [
            "dx",
            "shape_label",
            "seed",
            "R_uosc",
            "u_coh",
            "R_final",
            "xi_uosc",
            "xi_final",
        ],
    )

    figure_paths = save_scan_figures(result, figures_dir)
    result.saved_data_paths = [config_path, per_run_path, summary_path, representatives_path]
    result.saved_figure_paths = figure_paths
    return result
