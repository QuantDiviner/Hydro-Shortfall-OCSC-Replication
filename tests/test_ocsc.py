#!/usr/bin/env python3
"""Unit test suite for Hydro-Shortfall-OCSC (`python -m unittest discover -s tests -v`)."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines.runners import (
    run_gated_pid,
    run_offline_dual_crc,
    run_pid_risk,
    run_sb_ocsc,
)
from src.evaluation.metrics import eval_basin
from src.ocsc import (
    C0_SCALE,
    EPS_LOG,
    bounded_shortfall_loss,
    build_hydro_gates,
    calibrate_offline_crc,
    compute_causal_proxies,
    run_db_ocsc_basin,
    untruncated_decomposition,
    upper_bound_u,
)
from src.ocsc.gates import quantile_unsorted


class TestHydroShortfallOCSC(unittest.TestCase):
    def test_envelope_continuity_monotonicity_and_tail_slope(self) -> None:
        scale = 12.5
        q_tilde = 4.0
        left = upper_bound_u(q_tilde, 1.0 - 1e-12, scale, kappa=1.0, eps=EPS_LOG)
        hinge = upper_bound_u(q_tilde, 1.0, scale, kappa=1.0, eps=EPS_LOG)
        right = upper_bound_u(q_tilde, 1.0 + 1e-12, scale, kappa=1.0, eps=EPS_LOG)
        self.assertAlmostEqual(left, hinge, places=8)
        self.assertAlmostEqual(right, hinge, places=8)

        # Strict monotonicity across low and high threshold regimes
        thetas = [0.0, 0.25, 0.5, 1.0, 1.5, 2.5]
        vals = [upper_bound_u(q_tilde, th, scale) for th in thetas]
        for a, b in zip(vals, vals[1:]):
            self.assertLess(a, b)

        # Exact linear asymptotic slope == scale above kappa=1.0
        slope = upper_bound_u(q_tilde, 3.2, scale) - upper_bound_u(q_tilde, 2.2, scale)
        self.assertAlmostEqual(slope, scale, places=12)

    def test_bounded_shortfall_and_untruncated_decomposition(self) -> None:
        scale = 10.0
        for q_obs, u_val in ((2.0, 5.0), (14.0, 9.0), (35.0, 10.0)):
            loss = bounded_shortfall_loss(q_obs, u_val, scale)
            z_raw, ell_t, tail_res, sat_flag = untruncated_decomposition(q_obs, u_val, scale)
            self.assertGreaterEqual(loss, 0.0)
            self.assertLessEqual(loss, 1.0)
            self.assertAlmostEqual(loss, ell_t, places=12)
            self.assertAlmostEqual(z_raw, ell_t + tail_res, places=12)
            self.assertEqual(sat_flag, 1 if z_raw > 1.0 else 0)

    def test_causal_gate_and_zero_snow_autoguard(self) -> None:
        n = 240
        prcp = [25.0 if (i % 60 in (10, 11, 12)) else 0.5 for i in range(n)]
        tmax = [15.0 for _ in range(n)]
        swe_zero = [0.0 for _ in range(n)]
        q_pred = [8.0 if (i % 60 in (11, 12, 13)) else 0.6 for i in range(n)]

        p3, m3 = compute_causal_proxies(prcp, tmax, swe_zero)
        self.assertTrue(all(x == 0.0 for x in m3))
        gates = build_hydro_gates(
            q_tilde_cal=q_pred[:120],
            p3_cal=p3[:120],
            m3_cal=m3[:120],
            q_tilde_eval=q_pred[120:],
            p3_eval=p3[120:],
            m3_eval=m3[120:],
        )
        self.assertTrue(gates["thresholds"]["zero_snow_guarded"])
        self.assertIsNone(gates["thresholds"]["m85"])
        self.assertEqual(len(gates["we_bin"]), 120)
        self.assertGreater(sum(gates["we_bin"]), 0.0)

    def test_anti_windup_projection_and_pathwise_ledger(self) -> None:
        # 500 dry zero-error steps followed by an abrupt 10-day flood under-prediction burst
        q_tilde = [0.8] * 500 + [4.0] * 10
        q_obs = [0.4] * 500 + [19.0] * 10
        w_val = [0.0] * 500 + [1.0] * 10
        scale = 8.0 + C0_SCALE

        u_proj, st_proj = run_db_ocsc_basin(
            q_obs=q_obs,
            q_tilde=q_tilde,
            w_val=w_val,
            scale=scale,
            lam_b1=0.15,
            lam_g1=0.35,
            projected=True,
            coupling="max_eq3",
        )
        u_unproj, st_unproj = run_db_ocsc_basin(
            q_obs=q_obs,
            q_tilde=q_tilde,
            w_val=w_val,
            scale=scale,
            lam_b1=0.15,
            lam_g1=0.35,
            projected=False,
            coupling="max_eq3",
        )
        self.assertGreaterEqual(st_proj["lam_b_min"], 0.0)
        self.assertGreaterEqual(st_proj["lam_g_min"], 0.0)
        # Unprojected state winds down linearly by 500 * eta_b * alpha_b = 500 * 0.05 * 0.02 = 0.50 -> -0.35
        self.assertAlmostEqual(st_unproj["lam_b_min"], -0.35, places=12)
        # Under ungated steps, projected state recovers on the very next flood step (index 501: +0.049 > 0),
        # whereas unprojected state remains negative (-0.301 < 0) due to accumulated dry-period debt
        u_unproj_ungated, _ = run_db_ocsc_basin(
            q_obs=q_obs,
            q_tilde=q_tilde,
            w_val=[0.0] * 510,
            scale=scale,
            lam_b1=0.15,
            lam_g1=0.35,
            projected=False,
            coupling="max_explicit",
        )
        u_proj_ungated, _ = run_db_ocsc_basin(
            q_obs=q_obs,
            q_tilde=q_tilde,
            w_val=[0.0] * 510,
            scale=scale,
            lam_b1=0.15,
            lam_g1=0.35,
            projected=True,
            coupling="max_eq3",
        )
        self.assertGreater(u_proj_ungated[500], u_unproj_ungated[500])
        self.assertGreater(u_proj_ungated[501], u_unproj_ungated[501])
        # Exact discrete pathwise shortfall ledger closure (< 1e-12)
        self.assertLess(st_proj["layer_a_uncond_identity_err"], 1e-12)
        self.assertLess(st_proj["layer_a_gated_identity_err"], 1e-12)

    def test_missing_day_valid_mask_freezes_state(self) -> None:
        q_tilde = [2.0, 2.5, 3.0, 2.2, 5.0]
        q_obs = [1.8, float("nan"), 12.0, 2.0, 9.0]
        w_val = [0.0, 1.0, 1.0, 0.0, 1.0]
        valid_mask = [True, False, False, True, True]

        u_out, st = run_db_ocsc_basin(
            q_obs=q_obs,
            q_tilde=q_tilde,
            w_val=w_val,
            scale=5.0,
            lam_b1=0.2,
            lam_g1=0.4,
            valid_mask=valid_mask,
            return_traces=True,
        )
        self.assertEqual(st["n_valid_days"], 3)
        self.assertTrue(math.isnan(u_out[1]))
        self.assertTrue(math.isnan(u_out[2]))
        # State stays frozen across invalid indices 1 and 2
        self.assertEqual(st["lam_b_trace"][1], st["lam_b_trace"][2])
        self.assertEqual(st["lam_b_trace"][2], st["lam_b_trace"][3])
        self.assertLess(st["layer_a_uncond_identity_err"], 1e-12)
        self.assertLess(st["layer_a_gated_identity_err"], 1e-12)

    def test_calibration_baselines_and_empty_support_metrics(self) -> None:
        q_obs = [1.0 + (4.0 if i % 15 == 0 else 0.0) for i in range(120)]
        q_tilde = [1.0 + (1.5 if i % 15 == 0 else 0.1) for i in range(120)]
        w_val = [1.0 if i % 15 == 0 else 0.0 for i in range(120)]
        scale = quantile_unsorted(q_obs[:60], 0.95) + C0_SCALE

        lam0 = max(0.0, calibrate_offline_crc(q_obs[:60], q_tilde[:60], scale, 0.02))
        self.assertGreaterEqual(lam0, 0.0)

        u_sb = run_sb_ocsc(q_obs[60:], q_tilde[60:], scale, lam0, 0.02)
        u_pid = run_pid_risk(q_obs[60:], q_tilde[60:], scale, lam0, 0.02)
        u_gpid = run_gated_pid(q_obs[60:], q_tilde[60:], w_val[60:], scale, lam0, lam0 + 0.1, 0.02)
        u_off = run_offline_dual_crc(q_tilde[60:], w_val[60:], scale, lam0, lam0 + 0.1)
        self.assertEqual(len(u_sb), 60)
        self.assertEqual(len(u_pid), 60)
        self.assertEqual(len(u_gpid), 60)
        self.assertEqual(len(u_off), 60)

        # Empty high-flow support returns None rather than zero-filling
        ev_empty = eval_basin(
            q_obs=[1.0, 1.5, 2.0],
            q_tilde=[1.0, 1.4, 1.9],
            u_out=[1.5, 2.0, 2.5],
            w_val=[0.0, 0.0, 0.0],
            scale=5.0,
            cal_q95=50.0,
            cal_q99=80.0,
        )
        self.assertIsNone(ev_empty["hf95"])
        self.assertIsNone(ev_empty["gated"])


if __name__ == "__main__":
    unittest.main()
