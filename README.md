# Hydro-Shortfall-OCSC

Open-source Python software package and reproducibility archive for:

> **Dual-Budget Online Conformal Shortfall Control for Daily Streamflow Post-Processing Across Hydro-Climatic Regimes**  
> Qingsong Shan, Qianning Liu*  
> School of Statistics and Data Science; Key Laboratory of Data Science in Finance and Economics, Jiangxi University of Finance and Economics, Nanchang, China  
> (*Corresponding author: `liuqianning@jxufe.edu.cn`)

`Hydro-Shortfall-OCSC` (v1.0) provides a constant-memory $O(1)$ post-processing controller (**DB-OCSC**) that wraps deterministic daily streamflow point forecasts with distribution-free upper flood-safety bounds. It separates an unconditional baseline budget from a discharge-and-precipitation-gated high-flow budget while embedding non-negative state projection, max-coupling, continuous piecewise log-linear tail scaling, and zero-snow forcing auto-silencing as operational numerical safeguards.

## 1. Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install .
```

- **Core controller (`hydro_shortfall_ocsc` / `src/ocsc/`)**: requires only Python >= 3.10 (tested on Python 3.11) and the Python standard library.
- **Benchmark evaluation, bootstrap inference, and figure reproduction (`requirements.txt`)**: `numpy>=1.24.0`, `scipy>=1.10.0`, `matplotlib>=3.6.0`, and `pyyaml>=6.0`.
- **Optional raw-archive replay from upstream NeuralHydrology outputs (`pip install ".[upstream]"`)**: `pandas>=1.5.0`, `xarray>=2023.1.0`, and `neuralhydrology>=1.10.0`.

## 2. Quickstart: Post-Processing a Watershed Streamflow Series

To wrap daily deterministic streamflow predictions (`q_pred`, in $\text{mm d}^{-1}$) and daily meteorological forcings (`prcp`, `tmax`, `swe`) on any gauged watershed:

```python
from hydro_shortfall_ocsc import (
    C0_SCALE,
    build_hydro_gates,
    calibrate_offline_crc,
    compute_causal_proxies,
    run_db_ocsc_basin,
)
from hydro_shortfall_ocsc.gates import quantile_unsorted

# 1. Compute causal 3-day precipitation/snowmelt proxies and active-flow regime gates
p3, m3 = compute_causal_proxies(prcp, tmax, swe)
gates = build_hydro_gates(
    q_tilde_cal=q_pred[:n_cal], p3_cal=p3[:n_cal], m3_cal=m3[:n_cal],
    q_tilde_eval=q_pred[n_cal:], p3_eval=p3[n_cal:], m3_eval=m3[n_cal:],
)

# 2. Extract calibration high-flow scale S_b and warm-start thresholds
scale = quantile_unsorted(q_obs[:n_cal], 0.95) + C0_SCALE
q_obs_gate = [q for q, w in zip(q_obs[:n_cal], gates["wc_bin"]) if w > 0.0]
q_pred_gate = [q for q, w in zip(q_pred[:n_cal], gates["wc_bin"]) if w > 0.0]

lam_b1 = max(0.0, calibrate_offline_crc(q_obs[:n_cal], q_pred[:n_cal], scale, alpha_target=0.02))
lam_g1 = max(lam_b1, calibrate_offline_crc(q_obs_gate, q_pred_gate, scale, alpha_target=0.03)) if q_obs_gate else lam_b1

# 3. Run online dual-budget shortfall control across the evaluation period
u_bound, diagnostics = run_db_ocsc_basin(
    q_obs=q_obs[n_cal:], q_tilde=q_pred[n_cal:], w_val=gates["we_bin"],
    scale=scale, lam_b1=lam_b1, lam_g1=lam_g1,
)
```

A self-contained runnable example and unit test suite are provided in:

```bash
python examples/quickstart_single_basin.py
python -m unittest discover -s tests -v
```

## 3. Reproducing Manuscript Tables and Figures (Without Raw Upstream Archives)

All frozen summary JSON tables from the 671-basin CAMELS-US benchmark are bundled in `experiments/exp001..005/results/` and `paper/data/`, allowing full verification and figure/table regeneration in seconds without downloading external multi-gigabyte forcing archives.

### Verify checksums, unit tests, and controller invariants

```bash
python verify_bundle.py
```

This checks:
1. File-level SHA-256 integrity across `SHA256SUMS.txt` and `calibration_token.json`.
2. Execution of the `tests/test_ocsc.py` unit test suite, `examples/quickstart_single_basin.py`, and synthetic hydrograph invariants confirming exact pathwise shortfall ledger closure (`< 1e-12`), non-negative projected states, missing-day state freezing, and piecewise log-linear continuity and tail slope at hinge $\kappa = 1.0$.

### Rebuild all 10 CSV tables and 8 figures

```bash
python paper/scripts/generate_figures.py
```

or run verification and figure rebuilding together:

```bash
python verify_bundle.py --rebuild-figures
```

This deterministically generates:
- All **10 reference CSV tables** in `paper/data/tables/` (main Tables 1-2 and Supplementary Tables S1-S8), and
- All **6 main figures** (`fig1_study_map` to `fig6_loro_delay`), **Supplementary Figure S1** (`figS1_humid_snow_hydrographs`), and the **Graphical Abstract** (`graphical_abstract`) as vector PDF and 300 dpi PNG in `paper/figures/`.

## 4. Repository Structure

```text
Hydro-Shortfall-OCSC/
├── README.md                        # Package documentation and reproduction guide
├── CITATION.cff                     # Citation File Format metadata (GitHub / Zenodo)
├── LICENSE                          # MIT License
├── pyproject.toml                   # Python package metadata (`hydro_shortfall_ocsc`)
├── requirements.txt                 # Benchmark and plotting dependencies
├── SHA256SUMS.txt                   # SHA-256 manifest for bundled files
├── verify_bundle.py                 # Integrity verification and test runner
├── examples/
│   └── quickstart_single_basin.py   # Standalone single-watershed DB-OCSC API example
├── tests/
│   └── test_ocsc.py                 # Standard-library `unittest` suite for DB-OCSC & baselines
├── src/
│   ├── ocsc/                        # Core DB-OCSC module (`db_ocsc.py`, `envelope.py`, `gates.py`)
│   ├── baselines/                   # Literature-faithful and architecture-matched conformal baselines
│   └── evaluation/                  # Shortfall/volume metrics and dual-dimension block bootstrap engine
├── experiments/
│   ├── exp001_theory_and_dev48_freeze/             # 48-basin design calibration and null diagnostics
│   ├── exp002_blind623_main_confirmation/          # 623-basin blind evaluation (38 configurations)
│   ├── exp003_drought_windup_and_dualmiss_audit/   # 2,135 drought transitions & Q99 excess-volume audit
│   ├── exp004_loro18_spatial_extrapolation/        # 18-fold HUC-02 LORO spatial transfer (671 basins)
│   └── exp005_multiseed_and_sensitivity_robustness/# Sensitivity grid, finite-window bounds, 1-3d lags, 5 seeds
├── scripts/
│   └── reproduce_exp009_4seeds.py   # Helper to retrain multi-seed NeuralHydrology LSTM hindcasts
└── paper/
    ├── data/                        # Summary JSONs, hydrograph slices, and CSV tables (`tables/`)
    └── scripts/
        ├── generate_figures.py          # Deterministic builder for all tables and figures
        └── extract_hydro_diagnostics.py # Hydrological skill (NSE/KGE/FHV) and Q99 quantile extractor
```

## 5. Full End-to-End Replay From Public Upstream Datasets

To re-run `experiments/exp001` through `exp005` directly from raw daily hydrographs (`pip install ".[upstream]"`):

1. **CAMELS-US v1.2** (Newman et al., 2015; Addor et al., 2017):  
   Place `basin_timeseries_v1p2_metForcing_obsFlow.zip`, `camels_clim.txt`, `camels_topo.txt`, and `camels_name.txt` under `data/external/camels_us/`.
2. **Regional NeuralHydrology LSTM Hindcasts** (Kratzert et al., 2022; Klotz et al., 2022):  
   - Place the 48-basin design slice `hydro_shortfall_dev48_seed42.csv` in `data/raw/dev_slices/`;
   - Place the WY1991-2000 calibration and WY2001-2014 evaluation prediction pickles (`validation_results_exp002_seed42.p`, `test_results_exp002_seed42.p`) and basin split manifest `vault_manifest_and_holdout623.json` in `data/raw/camels_us_hindcasts/`;
   - Place the 18-fold HUC-02 LORO basin lists in `data/external/loro18_basin_lists/` and fold pickles in `data/external/loro18_upstream/`;
   - Place the 5-seed LSTM manifest and pickles in `data/external/exp009_upstream/` and `.cache/exp009_4seeds/` (reproducible via `scripts/reproduce_exp009_4seeds.py`).
3. **Execute the full benchmark pipeline** (`run_exp002.py` automatically populates `.cache/exp002_shared_trajectories.npz` for `run_exp003.py` and `run_exp005.py`):
   ```bash
   python experiments/exp001_theory_and_dev48_freeze/run_exp001.py
   python experiments/exp002_blind623_main_confirmation/run_exp002.py
   python experiments/exp003_drought_windup_and_dualmiss_audit/run_exp003.py
   python experiments/exp004_loro18_spatial_extrapolation/run_exp004.py
   python experiments/exp005_multiseed_and_sensitivity_robustness/run_exp005.py --out-dir experiments/exp005_multiseed_and_sensitivity_robustness/results
   python paper/scripts/extract_hydro_diagnostics.py
   python paper/scripts/generate_figures.py
   ```

## 6. Citation and License

Machine-readable citation metadata is provided in [`CITATION.cff`](CITATION.cff). Released under the MIT License ([`LICENSE`](LICENSE)).
