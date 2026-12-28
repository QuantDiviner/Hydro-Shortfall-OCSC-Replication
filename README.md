# Hydro-Shortfall-OCSC (v1.1)

Open-source Python software package and reproducibility archive for:

> **Dual-Budget Online Conformal Shortfall Control for Daily Streamflow Post-Processing Across Hydro-Climatic Regimes**  
> Qingsong Shan, Qianning Liu*  
> School of Statistics and Data Science; Key Laboratory of Data Science in Finance and Economics, Jiangxi University of Finance and Economics, Nanchang, China  
> (*Corresponding author: `liuqianning@jxufe.edu.cn`)

`Hydro-Shortfall-OCSC` (v1.1) provides a constant-memory streaming post-processing and decision-support software suite (**DB-OCSC**) that wraps deterministic daily streamflow and multi-day reservoir inflow point forecasts with distribution-free upper flood-safety bounds. It pairs an unconditional baseline budget with a discharge-and-precipitation-gated high-flow budget, hardened by non-negative state projection, max-coupling, continuous piecewise log-linear tail scaling, zero-snow forcing auto-silencing, an $O(d+1)$ delayed-feedback circular ring buffer, SHA-256-verified JSON state checkpointing, all 41 methods of the CSDMS Basic Model Interface (BMI v2.0), CF-1.8 `xarray`/`pandas`/`NeuralHydrology`/CLI wrappers, and a coupled multipurpose reservoir simulator.

## 1. Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install .
```

- **Core streaming & reservoir module (`hydro_shortfall_ocsc` / `src/ocsc/`)**: requires only Python >= 3.10 (tested on Python 3.11) and the Python standard library.
- **CSDMS BMI v2.0 coupling, benchmark evaluation, bootstrap inference, and figure reproduction (`requirements.txt`)**: `numpy>=1.24.0`, `scipy>=1.10.0`, `matplotlib>=3.6.0`, and `pyyaml>=6.0`.
- **Optional CF-1.8 NetCDF & raw upstream archive replay (`pip install ".[upstream]"`)**: `pandas>=1.5.0`, `xarray>=2023.1.0`, and `neuralhydrology>=1.10.0`.

## 2. Quickstart: Stateful Streaming, Checkpointing, and BMI v2.0 Coupling

```python
from hydro_shortfall_ocsc import BmiDbOcsc, OnlineShortfallController

# 1. Calibrate streaming controller (with optional d-day telemetry/forecast lead lag)
ctrl = OnlineShortfallController.from_calibration(
    q_obs[:n_cal], q_pred[:n_cal],
    prcp_cal=prcp[:n_cal], tmax_cal=tmax[:n_cal], swe_cal=swe[:n_cal],
    basin_id="02111500", delay_days=0,
)

# 2. Operational daily step: issue bound prior to observation, assimilate, and checkpoint
pred = ctrl.predict_bound(
    q_pred[n_cal], prcp_t=prcp[n_cal], tmax_t=tmax[n_cal], swe_t=swe[n_cal]
)
u_t, w_t = pred["upper_bound"], pred["w_gate"]
ctrl.assimilate(q_obs[n_cal])
ctrl.save_checkpoint("state_ckpt.json")
restored = OnlineShortfallController.load_checkpoint("state_ckpt.json")
```

Run the standalone quickstart and complete unit test suites (core operator + v1.1 streaming, BMI v2.0, `xarray`/`pandas`, CLI, and coupled reservoir operations):

```bash
python examples/quickstart_single_basin.py
python -m unittest discover -s tests -v
```

## 3. Reproducing All 11 CSV Tables and 9 Figures (Without External Raw Archives)

All frozen summary JSON tables from the 671-basin CAMELS-US benchmark and 50-reservoir ResOpsUS benchmark are bundled in `experiments/exp001..006/results/` and `paper/data/`:

```bash
python verify_bundle.py --rebuild-figures
```

This verifies all SHA-256 digests, executes both `tests/test_ocsc.py` and `tests/test_ocsc_v11_software.py`, and deterministically regenerates all **11 reference CSV tables** (`paper/data/tables/`) and **9 figures** (`fig1_study_map` through `fig7_software_reservoir_edss`, `figS1_humid_snow_hydrographs`, and `graphical_abstract` in PDF and 300 dpi PNG).

## 4. Citation and License

Machine-readable citation metadata is provided in [`CITATION.cff`](CITATION.cff). Released under the MIT License ([`LICENSE`](LICENSE)).
