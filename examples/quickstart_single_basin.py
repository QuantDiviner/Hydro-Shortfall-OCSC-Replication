#!/usr/bin/env python3
"""Minimal single-watershed quickstart for Hydro-Shortfall-OCSC v1.1.

Demonstrates both batch replay (`run_db_ocsc_basin`) and stateful operational
streaming with SHA-256 checkpointing (`OnlineShortfallController`).
Runs on the Python standard library alone (no external packages required).
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / "src" / "ocsc").is_dir():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.ocsc import (
        OnlineShortfallController,
        compute_causal_proxies,
    )
else:
    from hydro_shortfall_ocsc import (  # type: ignore[no-redef]
        OnlineShortfallController,
        compute_causal_proxies,
    )


def main() -> int:
    n_cal, n_eval = 365, 365
    n_total = n_cal + n_eval

    prcp = [28.0 if (t % 120 in range(4)) else 1.2 for t in range(n_total)]
    tmax = [12.0 for _ in range(n_total)]
    swe = [0.0 for _ in range(n_total)]
    q_pred = [
        max(0.0, 0.8 + 0.3 * math.sin(t / 20.0) + (9.5 if (t % 120 in range(1, 5)) else 0.0))
        for t in range(n_total)
    ]
    q_obs = [
        max(0.0, q_pred[t] + (4.5 if (t % 120 in range(1, 5)) else -0.05))
        for t in range(n_total)
    ]

    ctrl = OnlineShortfallController.from_calibration(
        q_obs[:n_cal],
        q_pred[:n_cal],
        prcp_cal=prcp[:n_cal],
        tmax_cal=tmax[:n_cal],
        swe_cal=swe[:n_cal],
        basin_id="synthetic_demo_gauge",
    )

    u_bound: list[float] = []
    with tempfile.TemporaryDirectory() as tmpd:
        ckpt = Path(tmpd) / "controller_state.json"
        for idx in range(n_eval):
            t = n_cal + idx
            pred = ctrl.predict_bound(
                q_pred[t], prcp_t=prcp[t], tmax_t=tmax[t], swe_t=swe[t]
            )
            u_bound.append(float(pred["upper_bound"]))
            ctrl.assimilate(q_obs[t])
            if idx == 180:
                ctrl.save_checkpoint(ckpt)
                ctrl = OnlineShortfallController.load_checkpoint(ckpt)

    diag = ctrl.diagnostics()
    mean_width = sum(max(0.0, u - q) for u, q in zip(u_bound, q_pred[n_cal:])) / n_eval
    print(f"Evaluated {diag['n_valid_days']} days | scale S_b = {ctrl.calibration.scale:.2f} mm/d")
    print(f"Active high-flow gate fraction : {diag['active_frac']:.1%}")
    print(f"Mean safety-margin width       : {mean_width:.3f} mm/d")
    print(
        f"Pathwise ledger max residual   : "
        f"{max(diag['pathwise_uncond_identity_err'], diag['pathwise_gated_identity_err']):.2e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
