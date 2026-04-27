# 3D Axion Phase-Ordering Study

This repository contains a compact local Python project for a three-dimensional robustness study of emergent collective coherence in the axion phase-ordering prototype. The focus is a paper-level 3D full-dynamics study rather than the earlier 1D toy-model illustration.

## Canonical layout

- `src/`
  Canonical analysis and plotting code used for the 3D study.
- `outputs/data/`
  Saved CSV, JSON, and small cache files needed to reproduce the paper plots without rerunning the full study.
- `outputs/figures/`
  Canonical PNG and PDF outputs for the study.
- `AxionSync2D.ipynb`
  Archived notebook prototype.
- `axionsync/`
  Earlier lightweight package-style wrapper retained for reference.

Top-level `figures/` copies are local convenience files only and are intentionally ignored by git; the tracked figure archive lives in `outputs/figures/`.

## Main source files

- `src/axion_core.py`
  Core equations, lattice operators, full second-order RK4 stepper, and simulation driver.
- `src/axion_study.py`
  Shared 3D study utilities, summary metrics, CSV/JSON export, and paper-ready matplotlib figures.
- `src/run_3d_study.py`
  Main entry point for the executed 3D study.
- `src/run_3d_representative_slices.py`
  Focused runner for the representative 3D slice and residual figures.
- `src/run_representative_3d_volume_plots.py`
  True 3D residual voxel and isosurface visualizations for the representative runs.

## Study that was run

The default executed study uses full second-order 3D dynamics throughout.

- Baseline:
  `32^3`, `\Delta x=1`, seeds `0..4`
- Size scan:
  `24^3`, `32^3`, `40^3`, and follow-up `48^3` runs for selected comparisons
- Ordering-strength scan:
  `32^3`, `\Delta x = 1, 2, 4, 8`, seeds `0..2`
- Representative cases:
  `32^3`, `\Delta x=1, seed=0` and `\Delta x=4, seed=2`

Overlapping cases are reused, so the full run is a compact set of unique 3D simulations rather than duplicated reruns.

## Main outputs

Representative examples of the saved analysis products are:

- `outputs/data/3d_study_histories.csv`
- `outputs/data/3d_study_run_summary.csv`
- `outputs/data/3d_study_dx_scan_summary.csv`
- `outputs/data/3d_study_size_scan_summary.csv`
- `outputs/data/3d_full_dynamics_R_Tosc_vs_dx_allruns_summary.csv`
- `outputs/data/3d_full_dynamics_Psi_Tosc_summary.csv`

- `outputs/figures/3d_study_dx_scan_mean_R_u.(png|pdf)`
- `outputs/figures/3d_study_dx_scan_R_uosc_vs_dx.(png|pdf)`
- `outputs/figures/3d_study_size_scan_R_uosc_vs_box_size.(png|pdf)`
- `outputs/figures/3d_study_representative_slices.(png|pdf)`
- `outputs/figures/3d_study_representative_residuals.(png|pdf)`
- `outputs/figures/representative_3d_residual_voxel_dx1p0_seed0.(png|pdf)`
- `outputs/figures/representative_3d_residual_isosurface_dx4p0_seed2.(png|pdf)`

## Notes on interpretation

- This is a three-dimensional robustness study, not a precision cosmology pipeline.
- The equations and conventions were kept aligned with the current prototype.
- Full second-order dynamics are the default everywhere in the 3D study.
- Some auxiliary figure variants are included because they were used to compare presentation options during paper preparation.

## Running locally

The main study runner is:

```bash
python src/run_3d_study.py
```

Representative slices:

```bash
python src/run_3d_representative_slices.py
```

Representative 3D volume plots:

```bash
python src/run_representative_3d_volume_plots.py
```

In this Codex session, the study was already run and the saved outputs above were written into `outputs/`.
