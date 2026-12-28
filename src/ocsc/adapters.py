"""Ecosystem adapters for pandas DataFrames, CF-1.8 xarray Datasets, and NeuralHydrology archives.

Optional third-party dependencies (`pandas`, `xarray`) are imported lazily inside each adapter
so that importing `src.ocsc` or `OnlineShortfallController` continues to require only the
Python standard library.
"""
from __future__ import annotations

import math
from pathlib import Path
import pickle
from typing import Any, Callable, Mapping

from .gates import build_hydro_gates, compute_causal_proxies
from .streaming import OnlineShortfallController


def postprocess_dataframe(
    cal_df: Any,
    eval_df: Any,
    *,
    q_obs_col: str = "q_obs",
    q_pred_col: str = "q_pred",
    prcp_col: str | None = "prcp",
    tmax_col: str | None = "tmax",
    swe_col: str | None = "swe",
    basin_id: str = "default_basin",
    delay_days: int = 0,
    alpha_base: float = 0.02,
    alpha_gate: float = 0.03,
    eta_base: float = 0.05,
    eta_gate: float = 0.10,
    kappa: float = 1.0,
    b_cap: float = 1.0,
) -> tuple[Any, OnlineShortfallController, dict[str, Any]]:
    """Calibrate DB-OCSC on `cal_df` and return an enriched copy of `eval_df` with safety bounds."""
    n_cal = len(cal_df)
    n_eval = len(eval_df)
    if n_cal == 0 or n_eval == 0:
        raise ValueError("cal_df and eval_df must be non-empty")

    qo_cal = [float(x) for x in cal_df[q_obs_col].tolist()]
    qh_cal = [float(x) for x in cal_df[q_pred_col].tolist()]
    qo_eval = [float(x) for x in eval_df[q_obs_col].tolist()]
    qh_eval = [float(x) for x in eval_df[q_pred_col].tolist()]

    pr_all = (
        [float(x) for x in cal_df[prcp_col].tolist()] + [float(x) for x in eval_df[prcp_col].tolist()]
        if (prcp_col is not None and prcp_col in cal_df and prcp_col in eval_df)
        else [0.0] * (n_cal + n_eval)
    )
    tm_all = (
        [float(x) for x in cal_df[tmax_col].tolist()] + [float(x) for x in eval_df[tmax_col].tolist()]
        if (tmax_col is not None and tmax_col in cal_df and tmax_col in eval_df)
        else [0.0] * (n_cal + n_eval)
    )
    sw_all = (
        [float(x) for x in cal_df[swe_col].tolist()] + [float(x) for x in eval_df[swe_col].tolist()]
        if (swe_col is not None and swe_col in cal_df and swe_col in eval_df)
        else [0.0] * (n_cal + n_eval)
    )
    p3_all, m3_all = compute_causal_proxies(pr_all, tm_all, sw_all)

    def _mask(qo_seq: list[float], qh_seq: list[float], p3_seq: list[float], m3_seq: list[float], offset: int) -> tuple[list[bool], list[float]]:
        vm: list[bool] = []
        qt: list[float] = []
        for idx, (qo_i, qh_i, p3_i, m3_i) in enumerate(zip(qo_seq, qh_seq, p3_seq, m3_seq)):
            g_idx = offset + idx
            sw_prev = sw_all[g_idx - 3] if g_idx >= 3 else sw_all[0]
            f_ok = (
                math.isfinite(p3_i)
                and math.isfinite(m3_i)
                and math.isfinite(tm_all[g_idx])
                and math.isfinite(sw_all[g_idx])
                and math.isfinite(sw_prev)
            )
            ok = math.isfinite(qo_i) and (qo_i >= 0.0) and math.isfinite(qh_i) and f_ok
            vm.append(ok)
            qt.append((qh_i if qh_i > 0.0 else 0.0) if math.isfinite(qh_i) else float("nan"))
        return vm, qt

    vm_cal, qt_cal = _mask(qo_cal, qh_cal, p3_all[:n_cal], m3_all[:n_cal], 0)
    vm_eval, qt_eval = _mask(qo_eval, qh_eval, p3_all[n_cal:], m3_all[n_cal:], n_cal)

    ctrl = OnlineShortfallController.from_calibration(
        qo_cal,
        qt_cal,
        p3_cal=p3_all[:n_cal],
        m3_cal=m3_all[:n_cal],
        valid_mask_cal=vm_cal,
        basin_id=basin_id,
        delay_days=delay_days,
        alpha_base=alpha_base,
        alpha_gate=alpha_gate,
        eta_base=eta_base,
        eta_gate=eta_gate,
        kappa=kappa,
        b_cap=b_cap,
    )

    qo_cal_v = [x for x, v in zip(qo_cal, vm_cal) if v]
    qt_cal_v = [x for x, v in zip(qt_cal, vm_cal) if v]
    p3_cal_v = [x for x, v in zip(p3_all[:n_cal], vm_cal) if v]
    m3_cal_v = [x for x, v in zip(m3_all[:n_cal], vm_cal) if v]
    gates = build_hydro_gates(qt_cal_v, p3_cal_v, m3_cal_v, qt_eval, p3_all[n_cal:], m3_all[n_cal:])

    u_bounds: list[float] = []
    widths: list[float] = []
    lam_b_seq: list[float] = []
    lam_g_seq: list[float] = []
    for t in range(n_eval):
        ctrl.predict_bound(qt_eval[t], w_t=gates["we_bin"][t], is_valid=vm_eval[t])
        tau = t - delay_days
        if tau >= 0:
            res = ctrl.assimilate(qo_eval[tau] if vm_eval[tau] else None, is_valid_obs=vm_eval[tau])
        else:
            res = ctrl.assimilate(None, is_valid_obs=False)
        u_bounds.append(res.upper_bound)
        widths.append(res.margin_width)
        lam_b_seq.append(res.lam_b_issued)
        lam_g_seq.append(res.lam_g_issued)

    out_df = eval_df.copy()
    out_df["q_tilde"] = qt_eval
    out_df["upper_bound_u"] = u_bounds
    out_df["margin_width_w"] = widths
    out_df["active_gate_w"] = gates["we_bin"]
    out_df["lam_b_state"] = lam_b_seq
    out_df["lam_g_state"] = lam_g_seq
    return out_df, ctrl, ctrl.diagnostics()


def postprocess_xarray(
    ds_cal: Any,
    ds_eval: Any,
    *,
    q_obs_var: str = "q_obs",
    q_pred_var: str = "q_pred",
    prcp_var: str | None = "prcp",
    tmax_var: str | None = "tmax",
    swe_var: str | None = "swe",
    time_dim: str = "date",
    basin_dim: str | None = "basin",
    delay_days: int = 0,
    alpha_base: float = 0.02,
    alpha_gate: float = 0.03,
    eta_base: float = 0.05,
    eta_gate: float = 0.10,
    kappa: float = 1.0,
    b_cap: float = 1.0,
) -> tuple[Any, dict[str, Any]]:
    """Post-process single-basin or multi-basin `xarray.Dataset` objects with CF-1.8 metadata."""
    import numpy as np
    import xarray as xr

    has_basin = basin_dim is not None and (basin_dim in ds_eval.dims)
    if not has_basin:
        df_cal = ds_cal.to_dataframe()
        df_eval = ds_eval.to_dataframe()
        bid = str(ds_eval.attrs.get("basin_id", "default_basin"))
        out_df, _, diag = postprocess_dataframe(
            df_cal,
            df_eval,
            q_obs_col=q_obs_var,
            q_pred_col=q_pred_var,
            prcp_col=prcp_var,
            tmax_col=tmax_var,
            swe_col=swe_var,
            basin_id=bid,
            delay_days=delay_days,
            alpha_base=alpha_base,
            alpha_gate=alpha_gate,
            eta_base=eta_base,
            eta_gate=eta_gate,
            kappa=kappa,
            b_cap=b_cap,
        )
        out_ds = ds_eval.copy()
        out_ds["upper_bound_u"] = (time_dim, np.asarray(out_df["upper_bound_u"], dtype=np.float64))
        out_ds["margin_width_w"] = (time_dim, np.asarray(out_df["margin_width_w"], dtype=np.float64))
        out_ds["active_gate_w"] = (time_dim, np.asarray(out_df["active_gate_w"], dtype=np.float64))
        _attach_cf_metadata(out_ds, delay_days=delay_days)
        return out_ds, {bid: diag}

    assert basin_dim is not None
    basins = [str(b) for b in ds_eval[basin_dim].values]
    n_b = len(basins)
    n_t = ds_eval.sizes[time_dim]
    u_mat = np.full((n_b, n_t), np.nan, dtype=np.float64)
    w_mat = np.full((n_b, n_t), np.nan, dtype=np.float64)
    g_mat = np.zeros((n_b, n_t), dtype=np.float64)
    diags: dict[str, Any] = {}

    for i, bid in enumerate(basins):
        sub_cal = ds_cal.sel({basin_dim: ds_cal[basin_dim].values[i]}).to_dataframe()
        sub_eval = ds_eval.sel({basin_dim: ds_eval[basin_dim].values[i]}).to_dataframe()
        out_df, _, diag = postprocess_dataframe(
            sub_cal,
            sub_eval,
            q_obs_col=q_obs_var,
            q_pred_col=q_pred_var,
            prcp_col=prcp_var,
            tmax_col=tmax_var,
            swe_col=swe_var,
            basin_id=bid,
            delay_days=delay_days,
            alpha_base=alpha_base,
            alpha_gate=alpha_gate,
            eta_base=eta_base,
            eta_gate=eta_gate,
            kappa=kappa,
            b_cap=b_cap,
        )
        u_mat[i, :] = np.asarray(out_df["upper_bound_u"], dtype=np.float64)
        w_mat[i, :] = np.asarray(out_df["margin_width_w"], dtype=np.float64)
        g_mat[i, :] = np.asarray(out_df["active_gate_w"], dtype=np.float64)
        diags[bid] = diag

    out_ds = ds_eval.copy()
    out_ds["upper_bound_u"] = ((basin_dim, time_dim), u_mat)
    out_ds["margin_width_w"] = ((basin_dim, time_dim), w_mat)
    out_ds["active_gate_w"] = ((basin_dim, time_dim), g_mat)
    _attach_cf_metadata(out_ds, delay_days=delay_days)
    assert isinstance(out_ds, xr.Dataset)
    return out_ds, diags


def _attach_cf_metadata(ds: Any, *, delay_days: int) -> None:
    ds["upper_bound_u"].attrs.update(
        {
            "units": "mm d-1",
            "long_name": "DB-OCSC upper flood-safety streamflow bound",
            "standard_name": "water_volume_transport_in_river_channel_upper_bound",
            "telemetry_delay_days": int(delay_days),
        }
    )
    ds["margin_width_w"].attrs.update(
        {
            "units": "mm d-1",
            "long_name": "DB-OCSC non-negative safety-margin width above point forecast",
        }
    )
    ds["active_gate_w"].attrs.update(
        {
            "units": "1",
            "long_name": "Causal hydrometeorological active high-flow regime indicator",
        }
    )
    ds.attrs["postprocessor"] = "Hydro-Shortfall-OCSC v1.1.0 (DB-OCSC)"
    ds.attrs["conventions"] = "CF-1.8"


def postprocess_neuralhydrology_results(
    cal_results: Mapping[str, Any] | str | Path,
    eval_results: Mapping[str, Any] | str | Path,
    *,
    forcing_lookup: Mapping[str, Mapping[str, tuple[float, float, float]]]
    | Callable[[str], Mapping[str, tuple[float, float, float]]]
    | None = None,
    basin_ids: list[str] | None = None,
    freq_key: str = "1D",
    obs_var: str = "QObs(mm/d)_obs",
    sim_var: str = "QObs(mm/d)_sim",
    delay_days: int = 0,
) -> dict[str, dict[str, Any]]:
    """Drop-in post-processor for NeuralHydrology `validation_results.p` / `test_results.p` archives.

    Parameters
    ----------
    cal_results, eval_results:
        Loaded NeuralHydrology result dictionaries (`{basin_id: {'1D': {'xr': xr.Dataset}}}`)
        or paths to `.p` pickle files.
    forcing_lookup:
        Optional mapping or callable returning `{ 'YYYY-MM-DD': (prcp_mm, tmax_c, swe_mm) }`
        for each `basin_id`. When omitted, gating uses the predicted-discharge branch cleanly.
    """
    import numpy as np
    import pandas as pd

    if isinstance(cal_results, (str, Path)):
        with Path(cal_results).open("rb") as f:
            cal_dict: Mapping[str, Any] = pickle.load(f)
    else:
        cal_dict = cal_results

    if isinstance(eval_results, (str, Path)):
        with Path(eval_results).open("rb") as f:
            eval_dict: Mapping[str, Any] = pickle.load(f)
    else:
        eval_dict = eval_results

    targets = sorted(basin_ids if basin_ids is not None else (set(cal_dict.keys()) & set(eval_dict.keys())))
    outputs: dict[str, dict[str, Any]] = {}

    for bid in targets:
        vx = cal_dict[bid][freq_key]["xr"]
        tx = eval_dict[bid][freq_key]["xr"]
        v_dates = [str(d)[:10] for d in vx["date"].values]
        t_dates = [str(d)[:10] for d in tx["date"].values]

        v_obs = np.asarray(vx[obs_var].values, dtype=np.float64).reshape(-1)
        v_sim = np.asarray(vx[sim_var].values, dtype=np.float64).reshape(-1)
        t_obs = np.asarray(tx[obs_var].values, dtype=np.float64).reshape(-1)
        t_sim = np.asarray(tx[sim_var].values, dtype=np.float64).reshape(-1)

        f_map: Mapping[str, tuple[float, float, float]] | None = None
        if callable(forcing_lookup):
            f_map = forcing_lookup(bid)
        elif forcing_lookup is not None:
            f_map = forcing_lookup.get(bid)

        def _build_df(dates: list[str], obs: Any, sim: Any) -> Any:
            if f_map is None:
                pr = [0.0] * len(dates)
                tm = [0.0] * len(dates)
                sw = [0.0] * len(dates)
            else:
                pr, tm, sw = [], [], []
                for ds in dates:
                    p_i, t_i, s_i = f_map.get(ds, (float("nan"), float("nan"), float("nan")))
                    pr.append(float(p_i))
                    tm.append(float(t_i))
                    sw.append(float(s_i))
            return pd.DataFrame(
                {"date": dates, "q_obs": obs, "q_pred": sim, "prcp": pr, "tmax": tm, "swe": sw}
            )

        df_cal = _build_df(v_dates, v_obs, v_sim)
        df_eval = _build_df(t_dates, t_obs, t_sim)
        out_df, ctrl, diag = postprocess_dataframe(
            df_cal, df_eval, basin_id=bid, delay_days=delay_days
        )
        out_xr = tx.copy()
        lead_dims = out_xr[sim_var].dims
        u_arr = np.asarray(out_df["upper_bound_u"], dtype=np.float64).reshape(out_xr[sim_var].shape)
        w_arr = np.asarray(out_df["margin_width_w"], dtype=np.float64).reshape(out_xr[sim_var].shape)
        out_xr["QObs(mm/d)_upper_bound"] = (lead_dims, u_arr)
        out_xr["QObs(mm/d)_margin_width"] = (lead_dims, w_arr)
        outputs[bid] = {
            "xr": out_xr,
            "dataframe": out_df,
            "controller": ctrl,
            "diagnostics": diag,
        }

    return outputs
