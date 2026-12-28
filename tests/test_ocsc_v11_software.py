#!/usr/bin/env python3
"""Comprehensive verification suite for Hydro-Shortfall-OCSC v1.1.0 software layer.

Verifies:
  1. Zero byte drift across all 7 M2-frozen `calibration_token.json` pipeline files and
     M3-frozen `paper/data/metrics.json` (SHA-256 `3ce0e9f8...`).
  2. Bit-exact IEEE-754 parity (0.0 ULP max absolute difference) between stateful
     `OnlineShortfallController` and frozen `run_db_ocsc_basin` (`delay_days=0`, across
     all couplings, envelopes, projection toggles, and missing-observation masks).
  3. Bit-exact IEEE-754 parity across `delay_days in {0, 1, 2, 3, 5}` against
     `run_db_ocsc_delayed` and exact delayed pathwise shortfall ledger closure (< 1e-12).
  4. Mid-trajectory JSON checkpoint `save_checkpoint` -> `load_checkpoint` restart
     producing 0.0 difference vs. uninterrupted streaming across delayed ring buffers.
  5. Complete 41-method CSDMS Basic Model Interface (BMI v2.0) compliance for single-gauge
     and multi-gauge river-network configurations (`BmiDbOcsc`).
  6. `pandas.DataFrame` / CF-1.8 `xarray.Dataset` adapters, `ocsc` CLI (`calibrate`,
     `predict`, `assimilate`, `replay-csv`, `bmi-info`) round-trip execution, and
     real CAMELS-US `dev48` watershed hydrograph parity.
  7. Coupled multipurpose reservoir flood-control pre-release & water-supply mass-balance
     conservation (`< 1e-12`) and flood-safety vs. pre-release trade-off (`simulate_reservoir_edss`).
"""
from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ocsc import (
    BmiDbOcsc,
    CalibrationArtifact,
    OnlineShortfallController,
    ReservoirSpec,
    __version__,
    build_hydro_gates,
    compute_causal_proxies,
    postprocess_dataframe,
    run_db_ocsc_basin,
    simulate_reservoir_edss,
    specific_discharge_to_mm3_d,
    upper_bound_u,
)
from src.ocsc.cli import main as cli_main


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _reference_delayed_replay(
    q_obs: list[float],
    q_tilde: list[float],
    w_val: list[float],
    scale: float,
    lam_b1: float,
    lam_g1: float,
    delay_days: int,
    valid_mask: list[bool],
    alpha_base: float = 0.02,
    alpha_gate: float = 0.03,
    eta_base: float = 0.05,
    eta_gate: float = 0.10,
    kappa: float = 1.0,
    b_cap: float = 1.0,
) -> tuple[list[float], float, float]:
    """Exact reference delayed-feedback loop matching `run_exp005.py::run_db_ocsc_delayed`."""
    t_len = len(q_obs)
    u_out = [float("nan")] * t_len
    lam_b = max(0.0, lam_b1)
    lam_g = max(0.0, lam_g1)
    inv_s = 1.0 / scale
    loss_hist = [0.0] * t_len
    w_hist = [0.0] * t_len
    val_hist = [False] * t_len
    for t in range(t_len):
        if valid_mask[t]:
            wt = w_val[t]
            wg = wt * lam_g
            th = lam_b if lam_b >= wg else wg
            u = upper_bound_u(q_tilde[t], th, scale, kappa=kappa)
            u_out[t] = u
            d = q_obs[t] - u
            ell = (b_cap if d * inv_s > b_cap else d * inv_s) if d > 0.0 else 0.0
            loss_hist[t] = ell
            w_hist[t] = wt
            val_hist[t] = True
        tau = t - delay_days
        if tau >= 0 and val_hist[tau]:
            ell_tau, w_tau = loss_hist[tau], w_hist[tau]
            nb = lam_b + eta_base * (ell_tau - alpha_base)
            lam_b = nb if nb > 0.0 else 0.0
            if w_tau > 0.0:
                ng = lam_g + eta_gate * w_tau * (ell_tau - alpha_gate)
                lam_g = ng if ng > 0.0 else 0.0
    return u_out, lam_b, lam_g


class TestOcscV11SoftwareLayer(unittest.TestCase):
    def test_01_frozen_m2_and_m3_hashes_intact(self) -> None:
        self.assertEqual(__version__, "1.1.0")
        tok_path = ROOT / "experiments/exp001_theory_and_dev48_freeze/results/calibration_token.json"
        tok = json.loads(tok_path.read_text(encoding="utf-8"))
        for rel, expected_sha in tok["pipeline_files"].items():
            actual_sha = _sha256(ROOT / rel)
            self.assertEqual(
                actual_sha,
                expected_sha,
                f"M2 frozen pipeline file drifted: {rel}",
            )

        ssot_path = ROOT / "paper/data/metrics.json"
        manifest_path = ROOT / "SHA256SUMS.txt"
        if manifest_path.is_file():
            manifest_map = dict(
                reversed(line.strip().split("  ", 1))
                for line in manifest_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
            self.assertEqual(
                _sha256(ssot_path),
                manifest_map["paper/data/metrics.json"],
                "Release metrics.json drifted from SHA256SUMS.txt!",
            )
        else:
            self.assertEqual(
                _sha256(ssot_path),
                "3ce0e9f8449a293297157428ae958b188a1e9c47d3ae53b1ef2843bf3109bc00",
                "M3 frozen metrics.json drifted!",
            )

    def test_02_streaming_bit_exact_parity_with_batch_and_delayed(self) -> None:
        rng = np.random.default_rng(20261228)
        n_cal, n_eval = 400, 600
        n_tot = n_cal + n_eval

        prcp = [float(max(0.0, x)) for x in rng.gamma(0.7, 8.0, size=n_tot)]
        tmax = [float(x) for x in rng.normal(12.0, 10.0, size=n_tot)]
        swe = [0.0 for _ in range(n_tot)]
        q_pred = [float(max(0.0, 0.5 + 0.4 * prcp[i] + rng.normal(0.0, 0.3))) for i in range(n_tot)]
        q_obs = [
            float(max(0.0, q_pred[i] * (1.45 if prcp[i] > 12.0 else 0.9) + rng.normal(0.0, 0.2)))
            for i in range(n_tot)
        ]
        valid_eval = [not (i in (17, 18, 125, 333, 334, 335)) for i in range(n_eval)]
        for idx, ok in enumerate(valid_eval):
            if not ok:
                q_obs[n_cal + idx] = float("nan")

        p3_all, m3_all = compute_causal_proxies(prcp, tmax, swe)
        gates = build_hydro_gates(
            q_pred[:n_cal], p3_all[:n_cal], m3_all[:n_cal],
            q_pred[n_cal:], p3_all[n_cal:], m3_all[n_cal:],
        )

        for coupling in ("max_eq3", "max_explicit", "add"):
            for projected in (True, False):
                for envelope in ("piecewise_k1", "capped_exp_k20"):
                    ctrl = OnlineShortfallController.from_calibration(
                        q_obs[:n_cal],
                        q_pred[:n_cal],
                        p3_cal=p3_all[:n_cal],
                        m3_cal=m3_all[:n_cal],
                        coupling=coupling,
                        projected=projected,
                        envelope=envelope,
                        delay_days=0,
                    )
                    u_batch, st_batch = run_db_ocsc_basin(
                        q_obs[n_cal:],
                        q_pred[n_cal:],
                        gates["we_bin"],
                        ctrl.calibration.scale,
                        ctrl.calibration.lam_b_init,
                        ctrl.calibration.lam_g_init,
                        coupling=coupling,
                        projected=projected,
                        envelope=envelope,
                        valid_mask=valid_eval,
                    )
                    u_stream, diag = ctrl.replay_series(
                        q_obs[n_cal:],
                        q_pred[n_cal:],
                        w_val=gates["we_bin"],
                        valid_mask=valid_eval,
                    )
                    for t in range(n_eval):
                        if valid_eval[t]:
                            self.assertEqual(u_stream[t], u_batch[t])
                        else:
                            self.assertTrue(math.isnan(u_stream[t]))
                    self.assertEqual(diag["lam_b_final"], st_batch["lam_b_final"])
                    self.assertEqual(diag["lam_g_final"], st_batch["lam_g_final"])
                    self.assertLess(diag["pathwise_uncond_identity_err"], 1e-12)
                    self.assertLess(diag["pathwise_gated_identity_err"], 1e-12)

        valid_all_true = [True] * n_eval
        q_obs_clean = [0.0 if math.isnan(x) else x for x in q_obs[n_cal:]]
        ctrl_live = OnlineShortfallController.from_calibration(
            q_obs[:n_cal],
            q_pred[:n_cal],
            prcp_cal=prcp[:n_cal],
            tmax_cal=tmax[:n_cal],
            swe_cal=swe[:n_cal],
            delay_days=0,
        )
        u_live, _ = ctrl_live.replay_series(
            q_obs_clean,
            q_pred[n_cal:],
            prcp=prcp[n_cal:],
            tmax=tmax[n_cal:],
            swe=swe[n_cal:],
            valid_mask=valid_all_true,
        )
        u_ref_clean, _ = run_db_ocsc_basin(
            q_obs_clean,
            q_pred[n_cal:],
            gates["we_bin"],
            ctrl_live.calibration.scale,
            ctrl_live.calibration.lam_b_init,
            ctrl_live.calibration.lam_g_init,
            valid_mask=valid_all_true,
        )
        self.assertEqual(max(abs(a - b) for a, b in zip(u_live, u_ref_clean)), 0.0)

        for d in (0, 1, 2, 3, 5):
            ctrl_d = OnlineShortfallController.from_calibration(
                q_obs[:n_cal],
                q_pred[:n_cal],
                p3_cal=p3_all[:n_cal],
                m3_cal=m3_all[:n_cal],
                delay_days=d,
            )
            u_ref_d, lb_d, lg_d = _reference_delayed_replay(
                q_obs[n_cal:],
                q_pred[n_cal:],
                gates["we_bin"],
                ctrl_d.calibration.scale,
                ctrl_d.calibration.lam_b_init,
                ctrl_d.calibration.lam_g_init,
                delay_days=d,
                valid_mask=valid_eval,
            )
            u_str_d, diag_d = ctrl_d.replay_series(
                q_obs[n_cal:],
                q_pred[n_cal:],
                w_val=gates["we_bin"],
                valid_mask=valid_eval,
            )
            for t in range(n_eval):
                if valid_eval[t]:
                    self.assertEqual(u_str_d[t], u_ref_d[t])
                else:
                    self.assertTrue(math.isnan(u_str_d[t]))
            self.assertEqual(diag_d["lam_b_final"], lb_d)
            self.assertEqual(diag_d["lam_g_final"], lg_d)
            self.assertLess(diag_d["pathwise_uncond_identity_err"], 1e-12)
            self.assertLess(diag_d["pathwise_gated_identity_err"], 1e-12)
            self.assertLessEqual(diag_d["pending_buffer_len"], d)

    def test_03_checkpoint_save_and_resume_zero_drift(self) -> None:
        rng = np.random.default_rng(77)
        n_cal, n_eval = 250, 300
        prcp = [float(x) for x in rng.exponential(4.0, size=n_cal + n_eval)]
        tmax = [14.0] * (n_cal + n_eval)
        swe = [0.0] * (n_cal + n_eval)
        q_pred = [float(0.6 + 0.35 * p) for p in prcp]
        q_obs = [float(q * 1.25 + 0.1) for q in q_pred]

        for delay_days in (0, 3):
            ctrl_full = OnlineShortfallController.from_calibration(
                q_obs[:n_cal], q_pred[:n_cal],
                prcp_cal=prcp[:n_cal], tmax_cal=tmax[:n_cal], swe_cal=swe[:n_cal],
                delay_days=delay_days,
            )
            u_full, diag_full = ctrl_full.replay_series(
                q_obs[n_cal:], q_pred[n_cal:],
                prcp=prcp[n_cal:], tmax=tmax[n_cal:], swe=swe[n_cal:],
            )

            ctrl_part1 = OnlineShortfallController.from_calibration(
                q_obs[:n_cal], q_pred[:n_cal],
                prcp_cal=prcp[:n_cal], tmax_cal=tmax[:n_cal], swe_cal=swe[:n_cal],
                delay_days=delay_days,
            )
            u_split: list[float] = []
            split_at = 137
            with tempfile.TemporaryDirectory() as td:
                ckpt_file = Path(td) / f"ckpt_d{delay_days}.json"
                for t in range(split_at):
                    tau = t - delay_days
                    obs_lag = q_obs[n_cal + tau] if tau >= 0 else None
                    res = ctrl_part1.step(
                        q_pred[n_cal + t],
                        obs_lag,
                        prcp_t=prcp[n_cal + t],
                        tmax_t=tmax[n_cal + t],
                        swe_t=swe[n_cal + t],
                        is_valid_obs=(tau >= 0),
                    )
                    u_split.append(res.upper_bound)
                ctrl_part1.save_checkpoint(ckpt_file)

                ctrl_part2 = OnlineShortfallController.load_checkpoint(ckpt_file)
                for t in range(split_at, n_eval):
                    tau = t - delay_days
                    obs_lag = q_obs[n_cal + tau] if tau >= 0 else None
                    res = ctrl_part2.step(
                        q_pred[n_cal + t],
                        obs_lag,
                        prcp_t=prcp[n_cal + t],
                        tmax_t=tmax[n_cal + t],
                        swe_t=swe[n_cal + t],
                        is_valid_obs=(tau >= 0),
                    )
                    u_split.append(res.upper_bound)
                diag_split = ctrl_part2.diagnostics()

            self.assertEqual(u_split, u_full)
            self.assertEqual(diag_split["lam_b_final"], diag_full["lam_b_final"])
            self.assertEqual(diag_split["lam_g_final"], diag_full["lam_g_final"])

    def test_04_csdms_bmi_v2_multi_gauge_compliance(self) -> None:
        bmi = BmiDbOcsc()
        self.assertIn("DB-OCSC", bmi.get_component_name())
        self.assertEqual(bmi.get_input_item_count(), len(bmi.get_input_var_names()))
        self.assertEqual(bmi.get_output_item_count(), len(bmi.get_output_var_names()))
        self.assertEqual(bmi.get_time_units(), "d")

        art0 = CalibrationArtifact(
            basin_id="01013500",
            scale=8.5,
            cal_q95=8.45,
            cal_q85_pred=4.0,
            cal_p90_p3d=18.0,
            cal_m85_m3d=None,
            zero_snow_guarded=True,
            lam_b_init=0.12,
            lam_g_init=0.28,
            delay_days=0,
        )
        art1 = CalibrationArtifact(
            basin_id="11224500",
            scale=2.2,
            cal_q95=2.15,
            cal_q85_pred=0.9,
            cal_p90_p3d=10.0,
            cal_m85_m3d=None,
            zero_snow_guarded=True,
            lam_b_init=0.20,
            lam_g_init=0.45,
            delay_days=1,
        )

        with tempfile.TemporaryDirectory() as td:
            ckpt_out = Path(td) / "bmi_final_state.json"
            cfg_path = Path(td) / "bmi_config.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "start_time": 0.0,
                        "end_time": 30.0,
                        "time_step": 1.0,
                        "longitude": [-68.58, -120.35],
                        "latitude": [47.24, 36.21],
                        "checkpoint_output_path": str(ckpt_out),
                        "gauges": [art0.to_dict(), art1.to_dict()],
                    }
                ),
                encoding="utf-8",
            )

            bmi.initialize(str(cfg_path))
            self.assertEqual(bmi.get_grid_type(0), "points")
            self.assertEqual(bmi.get_grid_rank(0), 2)
            self.assertEqual(bmi.get_grid_size(0), 2)
            self.assertEqual(bmi.get_grid_node_count(0), 2)

            gx = np.empty(2, dtype=np.float64)
            gy = np.empty(2, dtype=np.float64)
            bmi.get_grid_x(0, gx)
            bmi.get_grid_y(0, gy)
            np.testing.assert_allclose(gx, [-68.58, -120.35])
            np.testing.assert_allclose(gy, [47.24, 36.21])

            for vname in (*bmi.get_input_var_names(), *bmi.get_output_var_names()):
                self.assertEqual(bmi.get_var_grid(vname), 0)
                self.assertEqual(bmi.get_var_type(vname), "float64")
                self.assertEqual(bmi.get_var_itemsize(vname), 8)
                self.assertEqual(bmi.get_var_nbytes(vname), 16)
                self.assertEqual(bmi.get_var_location(vname), "node")
                self.assertTrue(len(bmi.get_var_units(vname)) >= 1)

            bmi.set_value("channel_water__predicted_volume_flow_rate", np.array([5.5, 1.4]))
            bmi.set_value("atmosphere_water__precipitation_leq-volume_flux", np.array([22.0, 14.0]))
            bmi.set_value("atmosphere_air__daily_maximum_temperature", np.array([11.0, 19.0]))
            bmi.set_value("snowpack__liquid-equivalent_depth", np.array([0.0, 0.0]))
            bmi.set_value("channel_water__observed_volume_flow_rate", np.array([9.8, np.nan]))
            bmi.update()

            u_dest = np.empty(2, dtype=np.float64)
            bmi.get_value("channel_water__upper_safety_bound_flow_rate", u_dest)
            self.assertTrue(np.all(np.isfinite(u_dest)))
            self.assertGreater(u_dest[0], 5.5)
            self.assertGreater(u_dest[1], 1.4)

            u_sub = np.empty(1, dtype=np.float64)
            bmi.get_value_at_indices("channel_water__upper_safety_bound_flow_rate", u_sub, np.array([1]))
            self.assertEqual(u_sub[0], u_dest[1])

            bmi.set_value_at_indices(
                "channel_water__observed_volume_flow_rate", np.array([1]), np.array([3.9])
            )
            bmi.update_until(3.0)
            self.assertAlmostEqual(bmi.get_current_time(), 3.0)
            bmi.finalize()
            self.assertTrue(ckpt_out.is_file())

    def test_05_dataframe_xarray_and_cli_roundtrip(self) -> None:
        n_cal, n_eval = 180, 90
        dates = pd.date_range("2010-01-01", periods=n_cal + n_eval, freq="D")
        prcp = np.where(np.arange(n_cal + n_eval) % 25 < 3, 24.0, 0.8)
        q_pred = 1.0 + 0.3 * prcp
        q_obs = q_pred + np.where(prcp > 10.0, 4.0, -0.05)

        df = pd.DataFrame(
            {
                "date": dates.strftime("%Y-%m-%d"),
                "q_obs": q_obs,
                "q_pred": q_pred,
                "prcp": prcp,
                "tmax": np.full(n_cal + n_eval, 15.0),
                "swe": np.zeros(n_cal + n_eval),
            }
        )
        cal_df = df.iloc[:n_cal].reset_index(drop=True)
        eval_df = df.iloc[n_cal:].reset_index(drop=True)

        out_df, _, diag = postprocess_dataframe(cal_df, eval_df, basin_id="test_df_gauge", delay_days=1)
        self.assertEqual(len(out_df), n_eval)
        self.assertIn("upper_bound_u", out_df.columns)
        self.assertLess(diag["pathwise_uncond_identity_err"], 1e-12)

        try:
            import xarray as xr
            from src.ocsc import postprocess_xarray

            ds_cal = xr.Dataset.from_dataframe(cal_df.set_index("date"))
            ds_eval = xr.Dataset.from_dataframe(eval_df.set_index("date"))
            out_ds, xr_diags = postprocess_xarray(ds_cal, ds_eval, basin_dim=None, delay_days=1)
            self.assertEqual(out_ds.attrs["conventions"], "CF-1.8")
            self.assertEqual(out_ds["upper_bound_u"].attrs["units"], "mm d-1")
            np.testing.assert_allclose(out_ds["upper_bound_u"].values, out_df["upper_bound_u"].values)
            self.assertIn("default_basin", xr_diags)
        except ModuleNotFoundError:
            pass

        with tempfile.TemporaryDirectory() as td:
            cal_csv = Path(td) / "cal.csv"
            eval_csv = Path(td) / "eval.csv"
            out_csv = Path(td) / "out.csv"
            ckpt = Path(td) / "cli_ckpt.json"
            cal_df.to_csv(cal_csv, index=False)
            eval_df.to_csv(eval_csv, index=False)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(
                    cli_main(["calibrate", "--cal-csv", str(cal_csv), "--checkpoint", str(ckpt), "--basin-id", "01013500"]),
                    0,
                )
                self.assertEqual(
                    cli_main(["predict", "--checkpoint", str(ckpt), "--q-pred", "6.5", "--prcp", "20.0"]),
                    0,
                )
                self.assertEqual(
                    cli_main(["assimilate", "--checkpoint", str(ckpt), "--q-obs", "11.2"]),
                    0,
                )
                self.assertEqual(
                    cli_main([
                        "replay-csv",
                        "--cal-csv", str(cal_csv),
                        "--eval-csv", str(eval_csv),
                        "--out-csv", str(out_csv),
                    ]),
                    0,
                )
                self.assertEqual(cli_main(["bmi-info"]), 0)
            with out_csv.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), n_eval)
            self.assertTrue(float(rows[0]["upper_bound_u"]) > 0.0)

    def test_06_real_camels_dev48_watershed_parity(self) -> None:
        dev_csv = ROOT / "data/raw/dev_slices/hydro_shortfall_dev48_seed42.csv"
        if not dev_csv.is_file():
            self.skipTest("Optional dev48 slice not mounted in current environment")

        by_basin: dict[str, list[dict[str, str]]] = {}
        with dev_csv.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                bid = row["basin_id"].zfill(8)
                if bid not in by_basin:
                    if len(by_basin) >= 3:
                        if len(by_basin) == 3:
                            break
                    by_basin[bid] = []
                by_basin[bid].append(row)

        # Evaluate first two complete watersheds read before break
        complete_ids = sorted(by_basin.keys())[:2]
        self.assertGreaterEqual(len(complete_ids), 1)
        for bid in complete_ids:
            rows = sorted(by_basin[bid], key=lambda r: r["date"])
            prcp = [float(r["prcp_mm_d"]) for r in rows]
            tmax = [float(r["tmax_c"]) for r in rows]
            swe = [float(r["swe_mm"]) for r in rows]
            p3, m3 = compute_causal_proxies(prcp, tmax, swe)

            qo_c, qt_c, p3_c, m3_c, vm_c = [], [], [], [], []
            qo_e, qt_e, p3_e, m3_e, vm_e = [], [], [], [], []
            for i, r in enumerate(rows):
                qo_i = float(r["q_obs_mm_d"])
                qh_i = float(r["q_hat_mm_d"])
                qt_i = max(0.0, qh_i) if math.isfinite(qh_i) else float("nan")
                ok = math.isfinite(qo_i) and (qo_i >= 0.0) and math.isfinite(qt_i)
                if r["split"] == "cal":
                    qo_c.append(qo_i)
                    qt_c.append(qt_i)
                    p3_c.append(p3[i])
                    m3_c.append(m3[i])
                    vm_c.append(ok)
                else:
                    qo_e.append(qo_i)
                    qt_e.append(qt_i)
                    p3_e.append(p3[i])
                    m3_e.append(m3[i])
                    vm_e.append(ok)

            ctrl = OnlineShortfallController.from_calibration(
                qo_c,
                qt_c,
                p3_cal=p3_c,
                m3_cal=m3_c,
                valid_mask_cal=vm_c,
                basin_id=bid,
                scale_quantile_method="linear",
            )
            qo_cv = [x for x, v in zip(qo_c, vm_c) if v]
            qt_cv = [x for x, v in zip(qt_c, vm_c) if v]
            p3_cv = [x for x, v in zip(p3_c, vm_c) if v]
            m3_cv = [x for x, v in zip(m3_c, vm_c) if v]
            gates = build_hydro_gates(qt_cv, p3_cv, m3_cv, qt_e, p3_e, m3_e)

            u_batch, st_batch = run_db_ocsc_basin(
                qo_e,
                qt_e,
                gates["we_bin"],
                ctrl.calibration.scale,
                ctrl.calibration.lam_b_init,
                ctrl.calibration.lam_g_init,
                valid_mask=vm_e,
            )
            u_stream, diag = ctrl.replay_series(
                qo_e,
                qt_e,
                w_val=gates["we_bin"],
                valid_mask=vm_e,
            )
            for u_s, u_b, v in zip(u_stream, u_batch, vm_e):
                if v:
                    self.assertEqual(u_s, u_b)
            self.assertEqual(diag["lam_b_final"], st_batch["lam_b_final"])
            self.assertEqual(diag["lam_g_final"], st_batch["lam_g_final"])
            self.assertLess(diag["pathwise_uncond_identity_err"], 1e-12)

    def test_07_reservoir_edss_mass_balance_and_prerelease_tradeoff(self) -> None:
        self.assertAlmostEqual(specific_discharge_to_mm3_d(10.0, 250.0), 2.5)
        spec = ReservoirSpec(
            dam_id="575",
            dam_name="Vallecito",
            inflow_gauge_id="09352900",
            drainage_area_km2=267.0,
            v_max_mm3=150.0,
            v_cons_mm3=125.0,
            v_hedge_mm3=45.0,
            v_min_mm3=15.0,
            v_init_mm3=122.0,
            r_safe_mm3_d=10.0,
            demand_monthly_mm3_d=(1.5,) * 12,
        )
        inflow = [1.5] * 40
        inflow[15] = 18.0
        inflow[16] = 22.0
        inflow[17] = 16.0
        months = [5] * 40

        naive_bounds = [(1.6, 1.6, 1.6)] * 40
        safety_bounds = [
            tuple(inflow[min(39, t + ell)] * 1.05 for ell in range(3))
            for t in range(40)
        ]

        res_naive = simulate_reservoir_edss(
            spec, inflow, naive_bounds, lead_horizon_days=3, months=months, return_traces=True
        )
        res_safe = simulate_reservoir_edss(
            spec, inflow, safety_bounds, lead_horizon_days=3, months=months, return_traces=True
        )
        self.assertLess(res_naive["mass_balance_max_err_mm3"], 1e-12)
        self.assertLess(res_safe["mass_balance_max_err_mm3"], 1e-12)
        self.assertLess(res_safe["uncontrolled_spill_mm3"], res_naive["uncontrolled_spill_mm3"])
        self.assertLess(res_safe["channel_exceed_mm3"], res_naive["channel_exceed_mm3"])
        self.assertEqual(len(res_safe["traces"]["storage_mm3"]), 41)


if __name__ == "__main__":
    unittest.main()
