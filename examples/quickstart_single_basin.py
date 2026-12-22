#!/usr/bin/env python3
"""Minimal single-watershed quickstart for Hydro-Shortfall-OCSC.

Demonstrates how to wrap any daily deterministic streamflow point forecast with
Dual-Budget Online Conformal Shortfall Control (DB-OCSC) upper safety bounds.
Runs on the Python standard library alone (no external packages required).
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / "src" / "ocsc").is_dir():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.ocsc import (
        C0_SCALE,
        build_hydro_gates,
        calibrate_offline_crc,
        compute_causal_proxies,
        run_db_ocsc_basin,
    )
    from src.ocsc.gates import quantile_unsorted
else:
    from hydro_shortfall_ocsc import (  # type: ignore[no-redef]
        C0_SCALE,
        build_hydro_gates,
        calibrate_offline_crc,
        compute_causal_proxies,
        run_db_ocsc_basin,
    )
    from hydro_shortfall_ocsc.gates import quantile_unsorted  # type: ignore[no-redef]


def main() -> int:
    # Synthetic 2-year daily catchment record (Year 1: calibration, Year 2: online evaluation)
    n_cal, n_eval = 365, 365
    n_total = n_cal + n_eval

    prcp = [28.0 if (t % 120 in range(4)) else 1.2 for t in range(n_total)]
    tmax = [12.0 for _ in range(n_total)]
    swe = [0.0 for _ in range(n_total)]  # Snow-free forcing activates zero-snow auto-guard
    q_pred = [
        max(0.0, 0.8 + 0.3 * math.sin(t / 20.0) + (9.5 if (t % 120 in range(1, 5)) else 0.0))
        for t in range(n_total)
    ]
    # Simulate peak under-prediction during storms following prolonged dry baseflow
    q_obs = [
        max(0.0, q_pred[t] + (4.5 if (t % 120 in range(1, 5)) else -0.05))
        for t in range(n_total)
    ]

    # 1. Causal 3-day precipitation & snowmelt proxies and active-flow regime gate
    p3, m3 = compute_causal_proxies(prcp, tmax, swe)
    gates = build_hydro_gates(
        q_tilde_cal=q_pred[:n_cal],
        p3_cal=p3[:n_cal],
        m3_cal=m3[:n_cal],
        q_tilde_eval=q_pred[n_cal:],
        p3_eval=p3[n_cal:],
        m3_eval=m3[n_cal:],
    )

    # 2. Calibration-period high-flow scale S_b = q95_cal + c0 and CRC warm-starts
    scale = quantile_unsorted(q_obs[:n_cal], 0.95) + C0_SCALE
    q_obs_gate = [q for q, w in zip(q_obs[:n_cal], gates["wc_bin"]) if w > 0.0]
    q_pred_gate = [q for q, w in zip(q_pred[:n_cal], gates["wc_bin"]) if w > 0.0]

    lam_b1 = max(0.0, calibrate_offline_crc(q_obs[:n_cal], q_pred[:n_cal], scale, alpha_target=0.02))
    lam_g1 = (
        max(lam_b1, calibrate_offline_crc(q_obs_gate, q_pred_gate, scale, alpha_target=0.03))
        if q_obs_gate
        else lam_b1
    )

    # 3. Online post-processing across the evaluation period (O(1) memory per gauge)
    u_bound, diagnostics = run_db_ocsc_basin(
        q_obs=q_obs[n_cal:],
        q_tilde=q_pred[n_cal:],
        w_val=gates["we_bin"],
        scale=scale,
        lam_b1=lam_b1,
        lam_g1=lam_g1,
    )

    mean_width = sum(max(0.0, u - q) for u, q in zip(u_bound, q_pred[n_cal:])) / n_eval
    print(f"Evaluated {diagnostics['n_valid_days']} days | scale S_b = {scale:.2f} mm/d")
    print(f"Active high-flow gate fraction : {diagnostics['active_frac']:.1%}")
    print(f"Mean safety-margin width       : {mean_width:.3f} mm/d")
    print(
        f"Pathwise ledger max residual   : "
        f"{max(diagnostics['layer_a_uncond_identity_err'], diagnostics['layer_a_gated_identity_err']):.2e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
