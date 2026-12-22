#!/usr/bin/env python3
"""exp005_multiseed_and_sensitivity_robustness (sensitivity, finite-window bounds, telemetry delay, asymmetric cost, and 5-seed stability):
  M1: 10x2 sensitivity grid (12,460 basin-config-regime runs, 0 pathwise ledger violations)
  M2: Pathwise terminal bound (Eq. 5) and finite-window conservative upper bound B_c (Eq. 6; Supplementary Theorem S2)
  M3: 1-3d observation-arrival delay boundary (d=0..3) + non-post-hoc operational interpretation
  M4: 11-method asymmetric cost sensitivity curves (rho in {1,2,5,10,20,50})
  M5: Complete 5-seed (exp009: seed007/042/137/1337/2024) repeated-measures DB-OCSC evaluation
  M6: Post-hoc supplementary raw-scale Z_H non-inferiority CIs (HUC-02 + WY-block) & 18-fold LOHUC

Strictly evaluation-only (zero hyperparameter re-tuning, byte-for-byte frozen src/).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import pathlib
import pickle
import random
import re
import subprocess
import sys
import time
import zipfile
from typing import Any

import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines.runners import (
    run_gated_pid,
    run_offline_dual_crc,
    run_pid_risk,
    run_sb_ocsc,
)
from src.evaluation.metrics import eval_basin, summarize_basins
from src.ocsc.db_ocsc import calibrate_offline_crc, run_db_ocsc_basin
from src.ocsc.envelope import C0_SCALE, upper_bound_u
from src.ocsc.gates import build_hydro_gates, compute_causal_proxies

EXP_DIR = pathlib.Path(__file__).resolve().parent
CAL_TOKEN_PATH = ROOT / "experiments/exp001_theory_and_dev48_freeze/results/calibration_token.json"
VAULT_MANIFEST_PATH = ROOT / "data/raw/camels_us_hindcasts/vault_manifest_and_holdout623.json"
EXP002_METRICS_PATH = ROOT / "experiments/exp002_blind623_main_confirmation/results/metrics.json"
EXP002_MAIN_TABLE_PATH = ROOT / "experiments/exp002_blind623_main_confirmation/results/main_methods_table.json"
SHARED_MANIFEST_PATH = ROOT / "experiments/exp002_blind623_main_confirmation/results/shared_trajectories_manifest.json"
VAULT_DIR = ROOT / "data/raw/camels_us_hindcasts"
VAL_P_PATH = VAULT_DIR / "validation_results_exp002_seed42.p"
TEST_P_PATH = VAULT_DIR / "test_results_exp002_seed42.p"
CAMELS_DIR = ROOT / "data/external/camels_us"
DAYMET_ZIP = CAMELS_DIR / "basin_timeseries_v1p2_metForcing_obsFlow.zip"
EXP009_UPSTREAM_DIR = ROOT / "data/external/exp009_upstream"
EXP009_SYNC_DIR = ROOT / ".cache/exp009_4seeds"

TIERS = ("dry", "semi_arid", "humid", "snow")
ALL_WYS = tuple(range(2001, 2015))

SENS_GRID: tuple[tuple[str, float, float, float, float], ...] = (
    ("kappa_0.5", 0.5, 1.0, 0.05, 0.10),
    ("kappa_1.0_default", 1.0, 1.0, 0.05, 0.10),
    ("kappa_1.5", 1.5, 1.0, 0.05, 0.10),
    ("kappa_exp_ablation", 100.0, 1.0, 0.05, 0.10),
    ("B_0.5", 1.0, 0.5, 0.05, 0.10),
    ("B_2.0", 1.0, 2.0, 0.05, 0.10),
    ("eta_b_0.025", 1.0, 1.0, 0.025, 0.10),
    ("eta_b_0.10", 1.0, 1.0, 0.10, 0.10),
    ("eta_g_0.05", 1.0, 1.0, 0.05, 0.05),
    ("eta_g_0.20", 1.0, 1.0, 0.05, 0.20),
)

DELAY_DAYS_GRID = (0, 1, 2, 3)
ASYM_RATIOS = (1, 2, 5, 10, 20, 50)
CORE_11_METHODS = (
    "db_ocsc_max",
    "db_ocsc_add",
    "sb_ocsc_0.02",
    "sb_ocsc_0.015",
    "pid_risk_0.02",
    "gpid_unclamped_0.015",
    "gpid_clamped_loose_0.020",
    "off_dual_0.020_0.030",
    "capped_exp_k20",
    "p6_eq3_unproj",
    "p6_explicit_unproj",
)
SEEDS_SPEC: tuple[tuple[str, str | None], ...] = (
    ("seed042", None),
    ("seed007", "exp009_seed007_0205_215826"),
    ("seed137", "exp009_seed137_0205_180701"),
    ("seed1337", "exp009_seed1337_0205_204444"),
    ("seed2024", "exp009_seed2024_0205_193110"),
)


def _sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_code_integrity() -> dict[str, Any]:
    tok = json.loads(CAL_TOKEN_PATH.read_text(encoding="utf-8"))
    drifted = []
    checked = {}
    for rel, expected in (tok.get("pipeline_files") or {}).items():
        actual = _sha256_file(ROOT / rel)
        checked[rel] = actual
        if actual != expected:
            drifted.append({"file": rel, "expected": expected, "actual": actual})
    if drifted:
        raise RuntimeError(f"Frozen code drift detected: {drifted}")
    return {"verified": True, "n_files": len(checked), "token_issued_at": tok.get("issued_at")}


def build_mechanism_self_check() -> dict[str, Any]:
    q_obs = [1.0, 1.1, 1.2, 1.0, 1.1, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 8.5, 9.0, 4.0]
    q_tilde = [1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.5, 1.5, 1.5]
    w_val = [0.0] * 12 + [1.0, 1.0, 1.0]
    u_proj, _ = run_db_ocsc_basin(q_obs, q_tilde, w_val, 3.0, 0.005, 0.2, projected=True, coupling="max_eq3")
    u_unproj, _ = run_db_ocsc_basin(q_obs, q_tilde, w_val, 3.0, 0.005, 0.2, projected=False, coupling="max_explicit")
    m1_diff = max(abs(a - b) for a, b in zip(u_proj, u_unproj))
    u_pw = upper_bound_u(2.0, 2.5, 3.0, kappa=1.0)
    u_exp = upper_bound_u(2.0, 2.5, 3.0, kappa=100.0)
    m2_diff = abs(u_exp - u_pw)
    return {
        "M1_dual_budget_ocsc_projection": {"sup_norm_diff": float(m1_diff), "passed": bool(m1_diff > 1e-12)},
        "M2_piecewise_log_linear_envelope": {"sup_norm_diff": float(m2_diff), "passed": bool(m2_diff > 1e-12)},
    }


def load_camels_static() -> tuple[dict[str, str], dict[str, str], dict[str, float]]:
    tier_map: dict[str, str] = {}
    with (CAMELS_DIR / "camels_clim.txt").open("r", encoding="utf-8") as f:
        hdr = f.readline().strip().split(";")
        idx_ar, idx_fs = hdr.index("aridity"), hdr.index("frac_snow")
        for ln in f:
            p = ln.strip().split(";")
            if len(p) > max(idx_ar, idx_fs):
                bid = p[0].zfill(8)
                ar, fs = float(p[idx_ar]), float(p[idx_fs])
                tier_map[bid] = "snow" if fs >= 0.4 else ("dry" if ar >= 1.5 else ("semi_arid" if ar >= 1.0 else "humid"))

    huc_map: dict[str, str] = {}
    with (CAMELS_DIR / "camels_name.txt").open("r", encoding="utf-8") as f:
        f.readline()
        for ln in f:
            p = ln.strip().split(";")
            if len(p) >= 2:
                huc_map[p[0].zfill(8)] = p[1].zfill(2)

    area_map: dict[str, float] = {}
    with (CAMELS_DIR / "camels_topo.txt").open("r", encoding="utf-8") as f:
        f.readline()
        for ln in f:
            p = ln.strip().split(";")
            if len(p) >= 6:
                area_map[p[0].zfill(8)] = float(p[5])
    return tier_map, huc_map, area_map


def _water_year(date_str: str) -> int:
    yr, mo = int(date_str[:4]), int(date_str[5:7])
    return yr + 1 if mo >= 10 else yr


def load_daymet_cache(target_basin_ids: list[str]) -> dict[str, dict[str, tuple[float, float, float]]]:
    zf = zipfile.ZipFile(DAYMET_ZIP, "r")
    daymet_entry: dict[str, str] = {}
    for n in zf.namelist():
        if "basin_mean_forcing/daymet/" in n and n.endswith("_lump_cida_forcing_leap.txt"):
            bid = n.split("/")[-1].split("_")[0].zfill(8)
            daymet_entry[bid] = n
    out: dict[str, dict[str, tuple[float, float, float]]] = {}
    for bid in sorted(target_basin_ids):
        dm: dict[str, tuple[float, float, float]] = {}
        for ln in zf.read(daymet_entry[bid]).decode("utf-8").splitlines()[4:]:
            p = ln.split()
            if len(p) >= 9:
                ds = f"{int(p[0]):04d}-{int(p[1]):02d}-{int(p[2]):02d}"
                dm[ds] = (float(p[5]), float(p[8]), float(p[7]))
        out[bid] = dm
    zf.close()
    return out


def parse_seed_basins(
    val_p: pathlib.Path,
    test_p: pathlib.Path,
    target_basin_ids: list[str],
    dm_cache: dict[str, dict[str, tuple[float, float, float]]],
    tier_map: dict[str, str],
    huc_map: dict[str, str],
    area_map: dict[str, float],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    with val_p.open("rb") as f:
        val_d = pickle.load(f)
    with test_p.open("rb") as f:
        test_d = pickle.load(f)

    parsed: dict[str, dict[str, Any]] = {}
    nse_list: list[float] = []
    cal_lens, val_lens = set(), set()

    for bid in sorted(target_basin_ids):
        dm = dm_cache[bid]
        vx = val_d[bid]["1D"]["xr"]
        tx = test_d[bid]["1D"]["xr"]
        v_dates = [str(d)[:10] for d in vx["date"].values]
        v_obs = vx["QObs(mm/d)_obs"].values.reshape(-1)
        v_sim = vx["QObs(mm/d)_sim"].values.reshape(-1)
        t_dates = [str(d)[:10] for d in tx["date"].values]
        t_obs = tx["QObs(mm/d)_obs"].values.reshape(-1)
        t_sim = tx["QObs(mm/d)_sim"].values.reshape(-1)
        cal_lens.add(len(v_dates))
        val_lens.add(len(t_dates))

        # Test-period LSTM NSE for comparability check
        fin_mask = np.isfinite(t_obs) & np.isfinite(t_sim) & (t_obs >= 0.0)
        if np.sum(fin_mask) > 10:
            oo, ss = t_obs[fin_mask], t_sim[fin_mask]
            denom = float(np.sum((oo - np.mean(oo)) ** 2))
            if denom > 1e-12:
                nse_list.append(float(1.0 - np.sum((oo - ss) ** 2) / denom))

        rows = []
        for ds, o, s in zip(v_dates, v_obs, v_sim):
            pr, tm, sw = dm.get(ds, (float("nan"), float("nan"), float("nan")))
            rows.append((ds, "cal", _water_year(ds), float(o), float(s), pr, tm, sw))
        for ds, o, s in zip(t_dates, t_obs, t_sim):
            pr, tm, sw = dm.get(ds, (float("nan"), float("nan"), float("nan")))
            rows.append((ds, "val_confirm", _water_year(ds), float(o), float(s), pr, tm, sw))
        rows.sort(key=lambda r: r[0])

        prcp = [r[5] for r in rows]
        tmax = [r[6] for r in rows]
        swe = [r[7] for r in rows]
        p3_all, m3_all = compute_causal_proxies(prcp, tmax, swe)

        q_obs_cal, q_tilde_cal, p3_cal, m3_cal, valid_cal = [], [], [], [], []
        q_obs_val, q_tilde_val, p3_val, m3_val, wy_val, valid_val = [], [], [], [], [], []

        for i, r in enumerate(rows):
            _, sp, wy, qo_raw, qh_raw, _, tm_i, sw_i = r
            p3_i, m3_i = p3_all[i], m3_all[i]
            swe_prev_i = swe[i - 3] if i >= 3 else swe[0]
            forcing_ok = (
                math.isfinite(p3_i) and math.isfinite(m3_i)
                and math.isfinite(tm_i) and math.isfinite(sw_i) and math.isfinite(swe_prev_i)
            )
            qo_nonneg = math.isfinite(qo_raw) and (qo_raw >= 0.0)
            qh_fin = math.isfinite(qh_raw)
            is_valid = qo_nonneg and qh_fin and forcing_ok
            qt = (qh_raw if qh_raw > 0.0 else 0.0) if qh_fin else float("nan")
            if sp == "cal":
                q_obs_cal.append(qo_raw)
                q_tilde_cal.append(qt)
                p3_cal.append(p3_i)
                m3_cal.append(m3_i)
                valid_cal.append(is_valid)
            else:
                q_obs_val.append(qo_raw)
                q_tilde_val.append(qt)
                p3_val.append(p3_i)
                m3_val.append(m3_i)
                wy_val.append(wy)
                valid_val.append(is_valid)

        qo_cal_v = [qo for qo, vc in zip(q_obs_cal, valid_cal) if vc]
        cal_q95 = float(np.quantile(qo_cal_v, 0.95))
        cal_q99 = float(np.quantile(qo_cal_v, 0.99))
        parsed[bid] = {
            "tier": tier_map[bid],
            "huc_02": huc_map[bid],
            "area_km2": area_map[bid],
            "cal_q95": cal_q95,
            "cal_q99": cal_q99,
            "scale": cal_q95 + C0_SCALE,
            "q_obs_cal": q_obs_cal,
            "q_tilde_cal": q_tilde_cal,
            "p3_cal": p3_cal,
            "m3_cal": m3_cal,
            "valid_cal": valid_cal,
            "q_obs_val": q_obs_val,
            "q_tilde_val": q_tilde_val,
            "p3_val": p3_val,
            "m3_val": m3_val,
            "wy_val": wy_val,
            "valid_val": valid_val,
        }

    meta = {
        "n_basins": len(parsed),
        "cal_days_set": sorted(cal_lens),
        "val_days_set": sorted(val_lens),
        "test_lstm_nse_median": float(np.median(nse_list)),
        "test_lstm_nse_mean": float(np.mean(nse_list)),
        "test_lstm_nse_p10": float(np.quantile(nse_list, 0.10)),
        "test_lstm_nse_p90": float(np.quantile(nse_list, 0.90)),
    }
    return parsed, meta


def run_db_ocsc_delayed(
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
) -> tuple[list[float], dict[str, float]]:
    T = len(q_obs)
    u_out = [float("nan")] * T
    lam_b = max(0.0, lam_b1)
    lam_g = max(0.0, lam_g1)
    inv_s = 1.0 / scale
    loss_hist = [0.0] * T
    w_hist = [0.0] * T
    val_hist = [False] * T
    for t in range(T):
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
    return u_out, {"lam_b_final": lam_b, "lam_g_final": lam_g}


def _compute_asym_components(
    q_obs: list[float], u_arr: list[float], valid_mask: list[bool], scale: float, cal_q95: float
) -> dict[str, float | None]:
    n_all = n_hf = 0
    sum_def = sum_over = sum_def_hf = sum_over_hf = 0.0
    for qo, u, v in zip(q_obs, u_arr, valid_mask):
        if not v:
            continue
        n_all += 1
        diff = qo - u
        if diff > 0.0:
            sum_def += diff
            if qo > cal_q95:
                n_hf += 1
                sum_def_hf += diff
        else:
            ov = -diff
            sum_over += ov
            if qo > cal_q95:
                n_hf += 1
                sum_over_hf += ov
    inv_s = 1.0 / scale
    return {
        "mean_def_mm_d": (sum_def / n_all) if n_all > 0 else None,
        "mean_over_mm_d": (sum_over / n_all) if n_all > 0 else None,
        "mean_def_norm": (sum_def / n_all * inv_s) if n_all > 0 else None,
        "mean_over_norm": (sum_over / n_all * inv_s) if n_all > 0 else None,
        "hf95_def_mm_d": (sum_def_hf / n_hf) if n_hf > 0 else None,
        "hf95_over_mm_d": (sum_over_hf / n_hf) if n_hf > 0 else None,
    }


def _q99_total_deficit_mm3(q_obs: list[float], u_arr: list[float], valid_mask: list[bool], cal_q99: float, area_km2: float) -> float:
    tot_mm = 0.0
    for qo, u, v in zip(q_obs, u_arr, valid_mask):
        if v and qo > cal_q99 and qo > u:
            tot_mm += qo - u
    return 1e-3 * area_km2 * tot_mm


def _compute_b1a_entry(
    rmax: float, lam_b1: float, lam_g1: float, n_valid: int, w_sum: float,
    kap: float, bc: float, eb: float, eg: float, ab: float = 0.02, ag: float = 0.03,
) -> dict[str, float | int | bool | None]:
    """Exact Theorem B1(a) conservative state-max bound B_c and non-trivial horizon N_c^nontriv."""
    th_star = kap + max(0.0, rmax - min(ab, ag))
    lam_b_max_b1 = max(lam_b1, th_star + eb * (bc - ab))
    lam_g_max_b1 = max(lam_g1, th_star + eg * (bc - ag))
    b_uncond = (ab + (lam_b_max_b1 - lam_b1) / (eb * n_valid)) if n_valid > 0 else None
    b_gated = (ag + (lam_g_max_b1 - lam_g1) / (eg * w_sum)) if w_sum > 0.0 else None
    nb_nontriv = (lam_b_max_b1 - lam_b1) / (eb * (bc - ab)) if (bc > ab) else None
    ng_nontriv = (lam_g_max_b1 - lam_g1) / (eg * (bc - ag)) if (bc > ag) else None
    return {
        "r_max_empirical": float(rmax),
        "theta_star": float(th_star),
        "Lambda_b_max": float(lam_b_max_b1),
        "Lambda_g_max": float(lam_g_max_b1),
        "B_uncond": float(b_uncond) if b_uncond is not None else None,
        "B_gated": float(b_gated) if b_gated is not None else None,
        "B_uncond_slack": float(b_uncond - ab) if b_uncond is not None else None,
        "B_gated_slack": float(b_gated - ag) if b_gated is not None else None,
        "N_b_nontriv": float(nb_nontriv) if nb_nontriv is not None else None,
        "N_g_nontriv": float(ng_nontriv) if ng_nontriv is not None else None,
        "n_valid": int(n_valid),
        "w_sum": float(w_sum),
        "uncond_meets_nontriv": bool(b_uncond is not None and b_uncond < bc),
        "gated_meets_nontriv": bool(b_gated is not None and b_gated < bc),
    }


def _wy_hf95_z_stats(q_obs: list[float], u_arr: list[float], wy_val: list[int], vm: list[bool], sc: float, q95: float) -> dict[int, tuple[float, int]]:
    inv_s = 1.0 / sc
    sums: dict[int, float] = {y: 0.0 for y in ALL_WYS}
    cnts: dict[int, int] = {y: 0 for y in ALL_WYS}
    for qo, u, y, v in zip(q_obs, u_arr, wy_val, vm):
        if v and qo > q95 and y in sums:
            cnts[y] += 1
            if qo > u:
                sums[y] += (qo - u) * inv_s
    return {y: (sums[y], cnts[y]) for y in ALL_WYS}


def _process_seed042_full(args_tuple: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    """Run M1 (10x2 sensitivity), M2 (pathwise and finite-window bounds), M3 (delay 0..3), M4 (asym), M6 (raw Z_H WY stats) on seed042."""
    bid, b = args_tuple
    vc = b["valid_cal"]
    qo_cal_v = [x for x, v in zip(b["q_obs_cal"], vc) if v]
    qt_cal_v = [x for x, v in zip(b["q_tilde_cal"], vc) if v]
    p3_cal_v = [x for x, v in zip(b["p3_cal"], vc) if v]
    m3_cal_v = [x for x, v in zip(b["m3_cal"], vc) if v]

    gi = build_hydro_gates(qt_cal_v, p3_cal_v, m3_cal_v, b["q_tilde_val"], b["p3_val"], b["m3_val"])
    wcb, wvb = gi["wc_bin"], gi["we_bin"]
    qo_g_cal = [o for o, w in zip(qo_cal_v, wcb) if w > 0.0]
    qt_g_cal = [q for q, w in zip(qt_cal_v, wcb) if w > 0.0]

    qo, qt, vm, wy_v = b["q_obs_val"], b["q_tilde_val"], b["valid_val"], b["wy_val"]
    sc, q95, q99, area = b["scale"], b["cal_q95"], b["cal_q99"], b["area_km2"]
    T = len(qo)
    half = T // 2
    q_shk = [(qt[t] + 1.35 * (qo[t] - qt[t])) if (vm[t] and t >= half and qo[t] > qt[t]) else qo[t] for t in range(T)]

    wvb_v = [w for w, v in zip(wvb, vm) if v]
    n_valid = len(wvb_v)
    w_sum = float(sum(wvb_v))
    p_t = (w_sum / n_valid) if n_valid > 0 else 0.0
    rmax_n = max(((o - q) / sc for o, q, v in zip(qo, qt, vm) if v and o > q), default=0.0)
    rmax_s = max(((o - q) / sc for o, q, v in zip(q_shk, qt, vm) if v and o > q), default=0.0)

    sens_n_b1, sens_s_b1, sens_n_own, sens_s_own = {}, {}, {}, {}
    sens_lc_n, sens_lc_s, sens_b1_n, sens_b1_s = {}, {}, {}, {}
    sens_viol_n, sens_viol_s, sens_max_err_n, sens_max_err_s = {}, {}, {}, {}
    ws_cache: dict[tuple[float, float], tuple[float, float]] = {}
    u_def_n: list[float] = []
    u_def_s: list[float] = []

    for label, kap, bc, eb, eg in SENS_GRID:
        if (kap, bc) not in ws_cache:
            t0 = max(0.0, calibrate_offline_crc(qo_cal_v, qt_cal_v, sc, 0.02, kappa=kap, b_cap=bc))
            t1 = max(t0, calibrate_offline_crc(qo_g_cal, qt_g_cal, sc, 0.03, kappa=kap, b_cap=bc)) if qo_g_cal else t0
            ws_cache[(kap, bc)] = (t0, t1)
        t0, t1 = ws_cache[(kap, bc)]

        un, stn = run_db_ocsc_basin(qo, qt, wvb, sc, t0, t1, 0.02, 0.03, eta_base=eb, eta_gate=eg, coupling="max_eq3", projected=True, kappa=kap, b_cap=bc, valid_mask=vm)
        err_n = max(stn["layer_a_uncond_identity_err"], stn["layer_a_gated_identity_err"])
        sens_max_err_n[label] = float(err_n)
        sens_viol_n[label] = 1 if (not math.isfinite(err_n) or err_n >= 1e-12) else 0
        usl_n = (stn["lam_b_final"] - stn["lam_b_init"]) / (eb * n_valid) if n_valid > 0 else 0.0
        gsl_n = (stn["lam_g_final"] - stn["lam_g_init"]) / (eg * w_sum) if w_sum > 0.0 else 0.0
        sens_lc_n[label] = {
            "uncond_slack": float(usl_n), "gated_slack": float(gsl_n),
            "uncond_bound_rhs": float(0.02 + usl_n), "gated_bound_rhs": float(0.03 + gsl_n),
            "b_cap": float(bc), "p_t": float(p_t), "gate_dominance_rate": float(stn["gate_dominance_rate"]),
            "sum_rb": float(stn["sum_rb"]), "sum_rg": float(stn["sum_rg"]),
            "lam_b_max": float(stn["lam_b_max"]), "lam_g_max": float(stn["lam_g_max"]),
        }
        sens_b1_n[label] = _compute_b1a_entry(rmax_n, stn["lam_b_init"], stn["lam_g_init"], n_valid, w_sum, kap, bc, eb, eg)
        sens_n_b1[label] = eval_basin(qo, qt, un, wvb, sc, q95, q99, b_cap=1.0, valid_mask=vm)
        sens_n_own[label] = eval_basin(qo, qt, un, wvb, sc, q95, q99, b_cap=bc, valid_mask=vm) if bc != 1.0 else sens_n_b1[label]

        us, sts = run_db_ocsc_basin(q_shk, qt, wvb, sc, t0, t1, 0.02, 0.03, eta_base=eb, eta_gate=eg, coupling="max_eq3", projected=True, kappa=kap, b_cap=bc, valid_mask=vm)
        err_s = max(sts["layer_a_uncond_identity_err"], sts["layer_a_gated_identity_err"])
        sens_max_err_s[label] = float(err_s)
        sens_viol_s[label] = 1 if (not math.isfinite(err_s) or err_s >= 1e-12) else 0
        usl_s = (sts["lam_b_final"] - sts["lam_b_init"]) / (eb * n_valid) if n_valid > 0 else 0.0
        gsl_s = (sts["lam_g_final"] - sts["lam_g_init"]) / (eg * w_sum) if w_sum > 0.0 else 0.0
        sens_lc_s[label] = {
            "uncond_slack": float(usl_s), "gated_slack": float(gsl_s),
            "uncond_bound_rhs": float(0.02 + usl_s), "gated_bound_rhs": float(0.03 + gsl_s),
            "b_cap": float(bc), "p_t": float(p_t), "gate_dominance_rate": float(sts["gate_dominance_rate"]),
            "sum_rb": float(sts["sum_rb"]), "sum_rg": float(sts["sum_rg"]),
            "lam_b_max": float(sts["lam_b_max"]), "lam_g_max": float(sts["lam_g_max"]),
        }
        sens_b1_s[label] = _compute_b1a_entry(rmax_s, sts["lam_b_init"], sts["lam_g_init"], n_valid, w_sum, kap, bc, eb, eg)
        sens_s_b1[label] = eval_basin(q_shk, qt, us, wvb, sc, q95, q99, b_cap=1.0, valid_mask=vm)
        sens_s_own[label] = eval_basin(q_shk, qt, us, wvb, sc, q95, q99, b_cap=bc, valid_mask=vm) if bc != 1.0 else sens_s_b1[label]

        if label == "kappa_1.0_default":
            u_def_n, u_def_s = un, us

    # M3: Delay 0..3
    t0_def, t1_def = ws_cache[(1.0, 1.0)]
    delay_n, delay_s, delay_q99_n, delay_q99_s = {}, {}, {}, {}
    d0_parity_err = 0.0
    for d in DELAY_DAYS_GRID:
        ud_n, _ = run_db_ocsc_delayed(qo, qt, wvb, sc, t0_def, t1_def, d, vm)
        if d == 0:
            for a_u, b_u, v in zip(ud_n, u_def_n, vm):
                if v and abs(a_u - b_u) > d0_parity_err:
                    d0_parity_err = abs(a_u - b_u)
        delay_n[d] = eval_basin(qo, qt, ud_n, wvb, sc, q95, q99, b_cap=1.0, valid_mask=vm)
        delay_q99_n[d] = _q99_total_deficit_mm3(qo, ud_n, vm, q99, area)

        ud_s, _ = run_db_ocsc_delayed(q_shk, qt, wvb, sc, t0_def, t1_def, d, vm)
        if d == 0:
            for a_u, b_u, v in zip(ud_s, u_def_s, vm):
                if v and abs(a_u - b_u) > d0_parity_err:
                    d0_parity_err = abs(a_u - b_u)
        delay_s[d] = eval_basin(q_shk, qt, ud_s, wvb, sc, q95, q99, b_cap=1.0, valid_mask=vm)
        delay_q99_s[d] = _q99_total_deficit_mm3(q_shk, ud_s, vm, q99, area)

    # M4 (asym) + M5 (seed042 11-method ev) + M6 (raw Z_H WY stats for H6 & H3.4)
    th_sb_015 = calibrate_offline_crc(qo_cal_v, qt_cal_v, sc, 0.015)
    th_sb_020 = calibrate_offline_crc(qo_cal_v, qt_cal_v, sc, 0.020)
    th1_loose = max(t0_def, calibrate_offline_crc(qo_g_cal, qt_g_cal, sc, 0.05)) if qo_g_cal else t0_def
    th0_ce = max(0.0, calibrate_offline_crc(qo_cal_v, qt_cal_v, sc, 0.02, kappa=100.0))
    th1_ce = max(th0_ce, calibrate_offline_crc(qo_g_cal, qt_g_cal, sc, 0.03, kappa=100.0)) if qo_g_cal else th0_ce

    def _run_11_suite(q_arr: list[float], u_dbm: list[float]) -> tuple[dict[str, dict], dict[str, dict], dict[str, dict[int, tuple[float, int]]]]:
        us_map: dict[str, list[float]] = {"db_ocsc_max": u_dbm}
        us_map["db_ocsc_add"], _ = run_db_ocsc_basin(q_arr, qt, wvb, sc, t0_def, max(0.0, t1_def - t0_def), 0.02, 0.03, coupling="add", projected=True, valid_mask=vm)
        us_map["sb_ocsc_0.02"] = run_sb_ocsc(q_arr, qt, sc, th_sb_020, 0.02, valid_mask=vm)
        us_map["sb_ocsc_0.015"] = run_sb_ocsc(q_arr, qt, sc, th_sb_015, 0.015, valid_mask=vm)
        us_map["pid_risk_0.02"] = run_pid_risk(q_arr, qt, sc, th_sb_020, 0.02, valid_mask=vm)
        us_map["gpid_unclamped_0.015"] = run_gated_pid(q_arr, qt, wvb, sc, t0_def, t1_def, 0.015, clamp_u_nonneg=False, valid_mask=vm)
        us_map["gpid_clamped_loose_0.020"] = run_gated_pid(q_arr, qt, wvb, sc, t0_def, th1_loose, 0.020, clamp_u_nonneg=True, valid_mask=vm)
        us_map["off_dual_0.020_0.030"] = run_offline_dual_crc(qt, wvb, sc, t0_def, t1_def, valid_mask=vm)
        us_map["capped_exp_k20"], _ = run_db_ocsc_basin(q_arr, qt, wvb, sc, th0_ce, th1_ce, 0.02, 0.03, coupling="max_eq3", projected=True, envelope="capped_exp_k20", valid_mask=vm)
        us_map["p6_eq3_unproj"], _ = run_db_ocsc_basin(q_arr, qt, wvb, sc, t0_def, t1_def, 0.02, 0.03, coupling="max_eq3", projected=False, valid_mask=vm)
        us_map["p6_explicit_unproj"], _ = run_db_ocsc_basin(q_arr, qt, wvb, sc, t0_def, t1_def, 0.02, 0.03, coupling="max_explicit", projected=False, valid_mask=vm)
        asym_out = {m: _compute_asym_components(q_arr, u, vm, sc, q95) for m, u in us_map.items()}
        ev_out = {m: eval_basin(q_arr, qt, u, wvb, sc, q95, q99, b_cap=1.0, valid_mask=vm) for m, u in us_map.items()}
        wy_z_out = {
            m: _wy_hf95_z_stats(q_arr, us_map[m], wy_v, vm, sc, q95)
            for m in ("db_ocsc_max", "capped_exp_k20", "gpid_clamped_loose_0.020", "gpid_unclamped_0.015")
        }
        return asym_out, ev_out, wy_z_out

    asym_n, ev11_n, wy_z_n = _run_11_suite(qo, u_def_n)
    asym_s, ev11_s, wy_z_s = _run_11_suite(q_shk, u_def_s)

    return {
        "bid": bid, "tier": b["tier"], "huc_02": b["huc_02"],
        "sens_n_b1": sens_n_b1, "sens_s_b1": sens_s_b1, "sens_n_own": sens_n_own, "sens_s_own": sens_s_own,
        "sens_lc_n": sens_lc_n, "sens_lc_s": sens_lc_s, "sens_b1_n": sens_b1_n, "sens_b1_s": sens_b1_s,
        "sens_viol_n": sens_viol_n, "sens_viol_s": sens_viol_s,
        "sens_max_err_n": sens_max_err_n, "sens_max_err_s": sens_max_err_s,
        "delay_n": delay_n, "delay_s": delay_s, "delay_q99_n": delay_q99_n, "delay_q99_s": delay_q99_s,
        "d0_parity_err": float(d0_parity_err),
        "asym_n": asym_n, "asym_s": asym_s,
        "ev11_n": ev11_n, "ev11_s": ev11_s,
        "wy_z_n": wy_z_n, "wy_z_s": wy_z_s,
    }


def _process_extra_seed_basin(args_tuple: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    """Run all 11 frozen methods under nominal & +35% shock for one basin of an exp009 training seed."""
    bid, b = args_tuple
    vc = b["valid_cal"]
    qo_cal_v = [x for x, v in zip(b["q_obs_cal"], vc) if v]
    qt_cal_v = [x for x, v in zip(b["q_tilde_cal"], vc) if v]
    p3_cal_v = [x for x, v in zip(b["p3_cal"], vc) if v]
    m3_cal_v = [x for x, v in zip(b["m3_cal"], vc) if v]

    gi = build_hydro_gates(qt_cal_v, p3_cal_v, m3_cal_v, b["q_tilde_val"], b["p3_val"], b["m3_val"])
    wcb, wvb = gi["wc_bin"], gi["we_bin"]
    qo_g_cal = [o for o, w in zip(qo_cal_v, wcb) if w > 0.0]
    qt_g_cal = [q for q, w in zip(qt_cal_v, wcb) if w > 0.0]

    qo, qt, vm = b["q_obs_val"], b["q_tilde_val"], b["valid_val"]
    sc, q95, q99 = b["scale"], b["cal_q95"], b["cal_q99"]
    T = len(qo)
    half = T // 2
    q_shk = [(qt[t] + 1.35 * (qo[t] - qt[t])) if (vm[t] and t >= half and qo[t] > qt[t]) else qo[t] for t in range(T)]

    th_sb_015 = calibrate_offline_crc(qo_cal_v, qt_cal_v, sc, 0.015)
    th_sb_020 = calibrate_offline_crc(qo_cal_v, qt_cal_v, sc, 0.020)
    t0 = max(0.0, th_sb_020)
    t1 = max(t0, calibrate_offline_crc(qo_g_cal, qt_g_cal, sc, 0.03)) if qo_g_cal else t0
    th1_loose = max(t0, calibrate_offline_crc(qo_g_cal, qt_g_cal, sc, 0.05)) if qo_g_cal else t0
    th0_ce = max(0.0, calibrate_offline_crc(qo_cal_v, qt_cal_v, sc, 0.02, kappa=100.0))
    th1_ce = max(th0_ce, calibrate_offline_crc(qo_g_cal, qt_g_cal, sc, 0.03, kappa=100.0)) if qo_g_cal else th0_ce

    def _eval_regime(q_arr: list[float]) -> tuple[dict[str, dict], int, float]:
        u_dbm, st = run_db_ocsc_basin(q_arr, qt, wvb, sc, t0, t1, 0.02, 0.03, coupling="max_eq3", projected=True, valid_mask=vm)
        err = max(st["layer_a_uncond_identity_err"], st["layer_a_gated_identity_err"])
        viol = 1 if (not math.isfinite(err) or err >= 1e-12) else 0
        us_map: dict[str, list[float]] = {"db_ocsc_max": u_dbm}
        us_map["db_ocsc_add"], _ = run_db_ocsc_basin(q_arr, qt, wvb, sc, t0, max(0.0, t1 - t0), 0.02, 0.03, coupling="add", projected=True, valid_mask=vm)
        us_map["sb_ocsc_0.02"] = run_sb_ocsc(q_arr, qt, sc, th_sb_020, 0.02, valid_mask=vm)
        us_map["sb_ocsc_0.015"] = run_sb_ocsc(q_arr, qt, sc, th_sb_015, 0.015, valid_mask=vm)
        us_map["pid_risk_0.02"] = run_pid_risk(q_arr, qt, sc, th_sb_020, 0.02, valid_mask=vm)
        us_map["gpid_unclamped_0.015"] = run_gated_pid(q_arr, qt, wvb, sc, t0, t1, 0.015, clamp_u_nonneg=False, valid_mask=vm)
        us_map["gpid_clamped_loose_0.020"] = run_gated_pid(q_arr, qt, wvb, sc, t0, th1_loose, 0.020, clamp_u_nonneg=True, valid_mask=vm)
        us_map["off_dual_0.020_0.030"] = run_offline_dual_crc(qt, wvb, sc, t0, t1, valid_mask=vm)
        us_map["capped_exp_k20"], _ = run_db_ocsc_basin(q_arr, qt, wvb, sc, th0_ce, th1_ce, 0.02, 0.03, coupling="max_eq3", projected=True, envelope="capped_exp_k20", valid_mask=vm)
        us_map["p6_eq3_unproj"], _ = run_db_ocsc_basin(q_arr, qt, wvb, sc, t0, t1, 0.02, 0.03, coupling="max_eq3", projected=False, valid_mask=vm)
        us_map["p6_explicit_unproj"], _ = run_db_ocsc_basin(q_arr, qt, wvb, sc, t0, t1, 0.02, 0.03, coupling="max_explicit", projected=False, valid_mask=vm)
        ev_out = {m: eval_basin(q_arr, qt, u, wvb, sc, q95, q99, b_cap=1.0, valid_mask=vm) for m, u in us_map.items()}
        return ev_out, viol, float(err)

    ev_n, viol_n, err_n = _eval_regime(qo)
    ev_s, viol_s, err_s = _eval_regime(q_shk)
    return {
        "bid": bid, "tier": b["tier"], "huc_02": b["huc_02"],
        "ev11_n": ev_n, "ev11_s": ev_s,
        "viol": viol_n + viol_s, "max_err": max(err_n, err_s),
    }


def _dist_summary(vals: list[float]) -> dict[str, float | int]:
    if not vals:
        return {"n": 0, "min": None, "p10": None, "p25": None, "median": None, "mean": None, "p75": None, "p90": None, "p95": None, "max": None}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size), "min": float(np.min(arr)), "p10": float(np.quantile(arr, 0.10)),
        "p25": float(np.quantile(arr, 0.25)), "median": float(np.quantile(arr, 0.50)),
        "mean": float(np.mean(arr)), "p75": float(np.quantile(arr, 0.75)),
        "p90": float(np.quantile(arr, 0.90)), "p95": float(np.quantile(arr, 0.95)), "max": float(np.max(arr)),
    }


def _summarize_layer_c_and_b1a(
    lc_by_basin: dict[str, dict], b1_by_basin: dict[str, dict], tiers: dict[str, str], b_cap: float
) -> dict[str, Any]:
    bids = sorted(lc_by_basin.keys())
    n = len(bids)
    us = [lc_by_basin[b]["uncond_slack"] for b in bids]
    gs = [lc_by_basin[b]["gated_slack"] for b in bids]
    ub = [lc_by_basin[b]["uncond_bound_rhs"] for b in bids]
    gb = [lc_by_basin[b]["gated_bound_rhs"] for b in bids]
    pt = [lc_by_basin[b]["p_t"] for b in bids]
    gd = [lc_by_basin[b]["gate_dominance_rate"] for b in bids]

    bb_vals = [b1_by_basin[b]["B_uncond"] for b in bids if b1_by_basin[b]["B_uncond"] is not None]
    bg_vals = [b1_by_basin[b]["B_gated"] for b in bids if b1_by_basin[b]["B_gated"] is not None]
    nb_min = [b1_by_basin[b]["N_b_nontriv"] for b in bids if b1_by_basin[b]["N_b_nontriv"] is not None]
    ng_min = [b1_by_basin[b]["N_g_nontriv"] for b in bids if b1_by_basin[b]["N_g_nontriv"] is not None]
    bb_ge = [
        {"basin_id": b, "tier": tiers[b], "B_uncond": b1_by_basin[b]["B_uncond"], "r_max_empirical": b1_by_basin[b]["r_max_empirical"], "N_b_nontriv": b1_by_basin[b]["N_b_nontriv"], "n_valid": b1_by_basin[b]["n_valid"]}
        for b in bids if not b1_by_basin[b]["uncond_meets_nontriv"]
    ]
    bg_ge = [
        {"basin_id": b, "tier": tiers[b], "B_gated": b1_by_basin[b]["B_gated"], "r_max_empirical": b1_by_basin[b]["r_max_empirical"], "N_g_nontriv": b1_by_basin[b]["N_g_nontriv"], "w_sum": b1_by_basin[b]["w_sum"]}
        for b in bids if not b1_by_basin[b]["gated_meets_nontriv"]
    ]

    per_tier: dict[str, Any] = {}
    b1_per_tier: dict[str, Any] = {}
    for t in TIERS:
        tb = [b for b in bids if tiers[b] == t]
        nt = len(tb)
        per_tier[t] = {
            "n_basins": nt,
            "uncond_slack": _dist_summary([lc_by_basin[b]["uncond_slack"] for b in tb]),
            "gated_slack": _dist_summary([lc_by_basin[b]["gated_slack"] for b in tb]),
            "uncond_bound_lt_b_frac": sum(1 for b in tb if lc_by_basin[b]["uncond_bound_rhs"] < b_cap) / nt,
            "gated_bound_lt_b_frac": sum(1 for b in tb if lc_by_basin[b]["gated_bound_rhs"] < b_cap) / nt,
            "uncond_slack_le_001_frac": sum(1 for b in tb if lc_by_basin[b]["uncond_slack"] <= 0.01) / nt,
            "gated_slack_le_001_frac": sum(1 for b in tb if lc_by_basin[b]["gated_slack"] <= 0.01) / nt,
            "gated_slack_le_002_frac": sum(1 for b in tb if lc_by_basin[b]["gated_slack"] <= 0.02) / nt,
            "gate_dominance_mean": float(np.mean([lc_by_basin[b]["gate_dominance_rate"] for b in tb])),
        }
        b1_per_tier[t] = {
            "n_basins": nt,
            "B_uncond": _dist_summary([b1_by_basin[b]["B_uncond"] for b in tb if b1_by_basin[b]["B_uncond"] is not None]),
            "B_gated": _dist_summary([b1_by_basin[b]["B_gated"] for b in tb if b1_by_basin[b]["B_gated"] is not None]),
            "N_b_nontriv": _dist_summary([b1_by_basin[b]["N_b_nontriv"] for b in tb if b1_by_basin[b]["N_b_nontriv"] is not None]),
            "N_g_nontriv": _dist_summary([b1_by_basin[b]["N_g_nontriv"] for b in tb if b1_by_basin[b]["N_g_nontriv"] is not None]),
            "B_uncond_lt_b_count": sum(1 for b in tb if b1_by_basin[b]["uncond_meets_nontriv"]),
            "B_uncond_lt_b_frac": sum(1 for b in tb if b1_by_basin[b]["uncond_meets_nontriv"]) / nt,
            "B_gated_lt_b_count": sum(1 for b in tb if b1_by_basin[b]["gated_meets_nontriv"]),
            "B_gated_lt_b_frac": sum(1 for b in tb if b1_by_basin[b]["gated_meets_nontriv"]) / nt,
        }

    return {
        "n_basins": n, "b_cap": b_cap,
        "uncond_slack": _dist_summary(us), "gated_slack": _dist_summary(gs),
        "uncond_bound_rhs": _dist_summary(ub), "gated_bound_rhs": _dist_summary(gb),
        "p_t": _dist_summary(pt), "gate_dominance_rate": _dist_summary(gd),
        "uncond_bound_lt_b_frac": sum(1 for x in ub if x < b_cap) / n,
        "gated_bound_lt_b_frac": sum(1 for x in gb if x < b_cap) / n,
        "uncond_slack_le_001_frac": sum(1 for x in us if x <= 0.01) / n,
        "uncond_slack_le_002_frac": sum(1 for x in us if x <= 0.02) / n,
        "gated_slack_le_001_frac": sum(1 for x in gs if x <= 0.01) / n,
        "gated_slack_le_002_frac": sum(1 for x in gs if x <= 0.02) / n,
        "p_t_lt_two_thirds_frac": sum(1 for x in pt if x < (2.0 / 3.0)) / n,
        "uncond_slack_negative_frac": sum(1 for x in us if x < 0.0) / n,
        "gated_slack_negative_frac": sum(1 for x in gs if x < 0.0) / n,
        "per_tier": per_tier,
        "layer_b1a_conservative_bound": {
            "definition": "Supplementary Theorem S2 (Supplementary Section S1.3): B_c = alpha_c + (Lambda_c^max(T) - lam_{c,1})/(eta_c N_c), N_c^nontriv = (Lambda_c^max(T) - lam_{c,1})/(eta_c (B - alpha_c)). Strictly separated from terminal path bound A_c.",
            "n_basins_total": n,
            "n_uncond_finite": len(bb_vals),
            "n_gated_finite": len(bg_vals),
            "n_uncond_inestimable_or_inf": n - len(bb_vals),
            "n_gated_inestimable_or_inf": n - len(bg_vals),
            "B_uncond": _dist_summary(bb_vals),
            "B_gated": _dist_summary(bg_vals),
            "B_uncond_slack": _dist_summary([b1_by_basin[b]["B_uncond_slack"] for b in bids if b1_by_basin[b]["B_uncond_slack"] is not None]),
            "B_gated_slack": _dist_summary([b1_by_basin[b]["B_gated_slack"] for b in bids if b1_by_basin[b]["B_gated_slack"] is not None]),
            "N_b_nontriv": _dist_summary(nb_min),
            "N_g_nontriv": _dist_summary(ng_min),
            "B_uncond_lt_b_count": n - len(bb_ge),
            "B_uncond_lt_b_frac": (n - len(bb_ge)) / n,
            "B_gated_lt_b_count": n - len(bg_ge),
            "B_gated_lt_b_frac": (n - len(bg_ge)) / n,
            "uncond_exceeding_or_trivial_basins": bb_ge,
            "gated_exceeding_or_trivial_basins": bg_ge,
            "per_tier": b1_per_tier,
        },
    }


def _summarize_with_per_tier(pb: dict[str, dict], tiers: dict[str, str]) -> dict[str, Any]:
    s = summarize_basins(pb, tiers)
    hf_vals = [pb[b]["hf95"] for b in pb if pb[b]["hf95"] is not None]
    s["hf95_valid_n"] = len(hf_vals)
    s["hf95_null_basins"] = sorted(b for b in pb if pb[b]["hf95"] is None)
    per_tier: dict[str, Any] = {}
    for t in TIERS:
        sub = {b: r for b, r in pb.items() if tiers[b] == t}
        st = summarize_basins(sub, tiers)
        per_tier[t] = {
            "n_basins": len(sub),
            "hf95_valid_n": sum(1 for r in sub.values() if r["hf95"] is not None),
            "hf95": st["hf95"], "hf95_untruncated": st["hf95_untruncated"],
            "hf95_sat_freq": st["hf95_sat_freq"], "hf95_tail_residual": st["hf95_tail_residual"],
            "uncond": st["uncond"], "gated": st["gated"],
            "mean_w": st["mean_w"], "p95_w_mean": st["p95_w_mean"],
            "p95_w_p95": st["p95_w_p95"], "p99_w_p95": st["p99_w_p95"],
            "single_day_max_w": st["single_day_max_w"],
        }
    s["per_tier"] = per_tier
    return s


def _huc_cluster_bootstrap_paired(
    vals_by_basin: dict[str, float], huc_map: dict[str, str], b_boot: int = 1000, seed: int = 42
) -> dict[str, Any]:
    bids = sorted(vals_by_basin.keys())
    huc_groups: dict[str, list[float]] = {}
    for b in bids:
        huc_groups.setdefault(huc_map[b], []).append(vals_by_basin[b])
    hucs = sorted(huc_groups.keys())
    h_arrs = [np.asarray(huc_groups[h], dtype=np.float64) for h in hucs]
    h_sums = np.asarray([float(np.sum(a)) for a in h_arrs], dtype=np.float64)
    h_cnts = np.asarray([float(a.size) for a in h_arrs], dtype=np.float64)
    pt = float(np.sum(h_sums) / np.sum(h_cnts))
    rng = np.random.default_rng(seed)
    draws = np.empty(b_boot, dtype=np.float64)
    k = len(hucs)
    for i in range(b_boot):
        idx = rng.integers(0, k, size=k)
        draws[i] = float(np.sum(h_sums[idx]) / np.sum(h_cnts[idx]))
    return {
        "n_basins": len(bids), "n_clusters": k, "B_boot": b_boot,
        "point_estimate": pt,
        "ci95_two_sided": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
        "ci95_one_sided_upper": float(np.quantile(draws, 0.95)),
        "ci95_one_sided_lower": float(np.quantile(draws, 0.05)),
        "boot_se": float(np.std(draws, ddof=1)),
    }


def compute_raw_scale_zh_audit(
    s42_results: list[dict[str, Any]],
    basins_s42: dict[str, dict[str, Any]],
    npz_path: pathlib.Path,
    shared_npz_sha256: str,
    exp002_main_table: dict[str, Any],
    huc_map: dict[str, str],
    b_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """M6: Post-hoc supplementary raw-scale arithmetic mean Z_H non-inferiority CIs & 18-fold LOHUC.

    Split provenance (strictly auditable):
      - H6_nominal_vs_capped_exp_k20: computed DIRECTLY from SHA-256-verified sealed exp002 archive
        `.cache/exp002_shared_trajectories.npz` (zero method re-execution; float32/float64 parity
        verified <1e-6 against exp002/results/main_methods_table.json).
      - H6_shock_vs_capped_exp_k20, H3_4_shock_vs_gpid_clamped_loose_0.020, H3_4_shock_vs_gpid_unclamped_0.015:
        `exp002` shared_trajectories.npz did not archive shock_35pct arrays for db_ocsc_max / capped_exp_k20 /
        gpid_unclamped_0.015; therefore these 3 shock comparisons consume M5's deterministic frozen-src seed042
        reproduction trajectories with automated <1e-12 parity verification against sealed
        exp002/results/main_methods_table.json.
    """
    # Direct read-only extraction of nominal Z_H and WY stats from sealed exp002 shared_trajectories.npz
    sealed_nom_z: dict[str, dict[str, float]] = {"db_ocsc_max": {}, "capped_exp_k20": {}}
    sealed_nom_wy: dict[str, dict[str, dict[int, tuple[float, int]]]] = {"db_ocsc_max": {}, "capped_exp_k20": {}}
    bids_all = sorted(basins_s42.keys())
    with np.load(npz_path, allow_pickle=False) as zf:
        for bid in bids_all:
            b = basins_s42[bid]
            sc = float(b["scale"])
            q95 = float(b["cal_q95"])
            qo = zf[f"qo_val_{bid}"].astype(np.float64).tolist()
            vm = [bool(x) for x in zf[f"valid_val_{bid}"].tolist()]
            wy = [int(x) for x in zf[f"wy_val_{bid}"].tolist()]
            for m, prefix in (("db_ocsc_max", "u_db_ocsc_max"), ("capped_exp_k20", "u_capped_exp_k20")):
                u_arr = zf[f"{prefix}_{bid}"].astype(np.float64).tolist()
                wy_st = _wy_hf95_z_stats(qo, u_arr, wy, vm, sc, q95)
                sealed_nom_wy[m][bid] = wy_st
                tot_s = sum(v[0] for v in wy_st.values())
                tot_c = sum(v[1] for v in wy_st.values())
                if tot_c > 0:
                    sealed_nom_z[m][bid] = float(tot_s / tot_c)

    main_tbl = exp002_main_table.get("main_table") or {}
    shk_tbl = exp002_main_table.get("subperiod_and_shock") or {}

    comps_spec = (
        ("H6_nominal_vs_capped_exp_k20", "sealed_npz", None, None, "db_ocsc_max", "capped_exp_k20", 1.05,
         main_tbl["db_ocsc_max"]["hf95_untruncated"], main_tbl["capped_exp_k20"]["hf95_untruncated"], 1e-6),
        ("H6_shock_vs_capped_exp_k20", "m5_s42_parity", "ev11_s", "wy_z_s", "db_ocsc_max", "capped_exp_k20", 1.05,
         shk_tbl["db_ocsc_max_shock"]["hf95_untruncated"], shk_tbl["capped_exp_k20_shock"]["hf95_untruncated"], 1e-12),
        ("H3_4_shock_vs_gpid_clamped_loose_0.020", "m5_s42_parity", "ev11_s", "wy_z_s", "db_ocsc_max", "gpid_clamped_loose_0.020", 1.05,
         shk_tbl["db_ocsc_max_shock"]["hf95_untruncated"], shk_tbl["gpid_clamped_loose_0.020_shock"]["hf95_untruncated"], 1e-12),
        ("H3_4_shock_vs_gpid_unclamped_0.015", "m5_s42_parity", "ev11_s", "wy_z_s", "db_ocsc_max", "gpid_unclamped_0.015", 1.05,
         shk_tbl["db_ocsc_max_shock"]["hf95_untruncated"], shk_tbl["gpid_unclamped_0.015_shock"]["hf95_untruncated"], 1e-12),
    )
    out_comps: dict[str, Any] = {}
    rng_huc = np.random.default_rng(seed)
    rng_wy = np.random.default_rng(seed + 100)
    hucs_all = sorted(set(huc_map.values()))
    n_h = len(hucs_all)
    n_y = len(ALL_WYS)
    huc_draws_idx = rng_huc.integers(0, n_h, size=(b_boot, n_h))
    wy_draws_idx = rng_wy.integers(0, n_y, size=(b_boot, n_y))

    for cname, src_mode, ev_key, wy_key, m_db, m_ref, mult, exp002_db_ref, exp002_rf_ref, parity_tol in comps_spec:
        # Per-basin valid pairs
        z_db: dict[str, float] = {}
        z_ref: dict[str, float] = {}
        d_ni: dict[str, float] = {}
        if src_mode == "sealed_npz":
            for bid in bids_all:
                a = sealed_nom_z[m_db].get(bid)
                b = sealed_nom_z[m_ref].get(bid)
                if a is not None and b is not None and math.isfinite(a) and math.isfinite(b):
                    z_db[bid] = float(a)
                    z_ref[bid] = float(b)
                    d_ni[bid] = float(a - mult * b)
        else:
            for r in s42_results:
                bid = r["bid"]
                a = r[ev_key][m_db]["hf95_untruncated"]
                b = r[ev_key][m_ref]["hf95_untruncated"]
                if a is not None and b is not None and math.isfinite(a) and math.isfinite(b):
                    z_db[bid] = float(a)
                    z_ref[bid] = float(b)
                    d_ni[bid] = float(a - mult * b)

        bids = sorted(d_ni.keys())
        mean_db = float(np.mean([z_db[b] for b in bids]))
        mean_ref = float(np.mean([z_ref[b] for b in bids]))
        mean_d = float(np.mean([d_ni[b] for b in bids]))
        rel_pct = float(100.0 * (mean_db / mean_ref - 1.0))

        parity_db = abs(mean_db - float(exp002_db_ref))
        parity_rf = abs(mean_ref - float(exp002_rf_ref))
        max_parity = max(parity_db, parity_rf)
        if max_parity > parity_tol:
            raise RuntimeError(
                f"M6 parity check failed for {cname} ({src_mode}): max_parity={max_parity} > tol={parity_tol}"
            )

        # HUC-02 cluster bootstrap
        h_db_sums = np.zeros(n_h); h_ref_sums = np.zeros(n_h); h_d_sums = np.zeros(n_h); h_cnts = np.zeros(n_h)
        h_idx_map = {h: i for i, h in enumerate(hucs_all)}
        for b in bids:
            hi = h_idx_map[huc_map[b]]
            h_db_sums[hi] += z_db[b]; h_ref_sums[hi] += z_ref[b]; h_d_sums[hi] += d_ni[b]; h_cnts[hi] += 1.0
        huc_d_draws = np.empty(b_boot); huc_rel_draws = np.empty(b_boot)
        for i in range(b_boot):
            idx = huc_draws_idx[i]
            tot_n = float(np.sum(h_cnts[idx]))
            huc_d_draws[i] = float(np.sum(h_d_sums[idx]) / tot_n)
            huc_rel_draws[i] = float(100.0 * (np.sum(h_db_sums[idx]) / np.sum(h_ref_sums[idx]) - 1.0))

        # Synchronous WY-block concatenated bootstrap
        nb_tot = len(bids_all)
        db_s_mat = np.zeros((nb_tot, n_y)); db_c_mat = np.zeros((nb_tot, n_y))
        rf_s_mat = np.zeros((nb_tot, n_y)); rf_c_mat = np.zeros((nb_tot, n_y))
        if src_mode == "sealed_npz":
            for bi, bid in enumerate(bids_all):
                for yi, y in enumerate(ALL_WYS):
                    ds, dc = sealed_nom_wy[m_db][bid][y]
                    rs, rc = sealed_nom_wy[m_ref][bid][y]
                    db_s_mat[bi, yi] = ds; db_c_mat[bi, yi] = dc
                    rf_s_mat[bi, yi] = rs; rf_c_mat[bi, yi] = rc
        else:
            for bi, r in enumerate(s42_results):
                for yi, y in enumerate(ALL_WYS):
                    ds, dc = r[wy_key][m_db][y]
                    rs, rc = r[wy_key][m_ref][y]
                    db_s_mat[bi, yi] = ds; db_c_mat[bi, yi] = dc
                    rf_s_mat[bi, yi] = rs; rf_c_mat[bi, yi] = rc

        wy_d_draws = np.empty(b_boot); wy_rel_draws = np.empty(b_boot)
        for i in range(b_boot):
            yidx = wy_draws_idx[i]
            ds_b = np.sum(db_s_mat[:, yidx], axis=1); dc_b = np.sum(db_c_mat[:, yidx], axis=1)
            rs_b = np.sum(rf_s_mat[:, yidx], axis=1); rc_b = np.sum(rf_c_mat[:, yidx], axis=1)
            ok = (dc_b > 0) & (rc_b > 0)
            zb_db = ds_b[ok] / dc_b[ok]
            zb_rf = rs_b[ok] / rc_b[ok]
            wy_d_draws[i] = float(np.mean(zb_db - mult * zb_rf))
            wy_rel_draws[i] = float(100.0 * (np.mean(zb_db) / np.mean(zb_rf) - 1.0))

        # 18-fold Leave-One-HUC-Out (LOHUC) sensitivity
        lohuc = []
        for hi, h in enumerate(hucs_all):
            rem_n = float(np.sum(h_cnts) - h_cnts[hi])
            rem_db = float((np.sum(h_db_sums) - h_db_sums[hi]) / rem_n)
            rem_rf = float((np.sum(h_ref_sums) - h_ref_sums[hi]) / rem_n)
            rem_d = float((np.sum(h_d_sums) - h_d_sums[hi]) / rem_n)
            lohuc.append({
                "excluded_huc_02": h, "n_basins_excluded": int(h_cnts[hi]),
                "mean_D_ni_without_huc": rem_d,
                "rel_change_pct_without_huc": float(100.0 * (rem_db / rem_rf - 1.0)),
                "huc_mean_D_ni": float(h_d_sums[hi] / h_cnts[hi]) if h_cnts[hi] > 0 else None,
            })

        # Top-10 highest positive D_ni basins (most unfavorable to DB-OCSC non-inferiority)
        top10 = sorted(
            ({"basin_id": b, "huc_02": huc_map[b], "Z_H_db": z_db[b], "Z_H_ref": z_ref[b], "D_ni": d_ni[b]} for b in bids),
            key=lambda x: x["D_ni"], reverse=True,
        )[:10]

        huc_u95 = float(np.quantile(huc_d_draws, 0.95))
        wy_u95 = float(np.quantile(wy_d_draws, 0.95))
        passes_both_raw_ni = bool((huc_u95 <= 0.0) and (wy_u95 <= 0.0))

        prov_tag = (
            "sealed_exp002_shared_trajectories_npz_direct"
            if src_mode == "sealed_npz"
            else "exp005_m5_seed042_frozen_reproduction_parity_verified"
        )
        prov_detail = (
            f"Direct read-only extraction from SHA-256-verified sealed exp002 archive ({shared_npz_sha256[:16]}...); zero method re-execution; float32-vs-float64 parity vs exp002/results/main_methods_table.json verified <1e-6."
            if src_mode == "sealed_npz"
            else "exp002 sealed shared_trajectories.npz archived nominal upper-bound trajectories (plus u_gpid_clamped_loose_0020_shk) and did not export shock_35pct arrays for db_ocsc_max / capped_exp_k20 / gpid_unclamped_0.015; consumes M5 deterministic frozen-src seed042 shock trajectories with automated <1e-12 parity verified against exp002/results/main_methods_table.json (zero hyperparameter retuning, zero modification of exp002/results/*)."
        )

        out_comps[cname] = {
            "source_provenance": prov_tag,
            "source_rationale": prov_detail,
            "parity_vs_exp002_main_methods_table": {
                "exp002_table_mean_Z_H_db": float(exp002_db_ref),
                "exp002_table_mean_Z_H_ref": float(exp002_rf_ref),
                "abs_diff_db": float(parity_db),
                "abs_diff_ref": float(parity_rf),
                "max_parity_abs_diff_vs_exp002_table": float(max_parity),
                "tolerance": float(parity_tol),
                "parity_verified": True,
            },
            "estimand": f"D_b = Z_H({m_db}) - {mult}*Z_H({m_ref}); raw-scale 5% non-inferiority requires one-sided 95% upper bound <= 0.",
            "n_valid_basins": len(bids),
            "mean_Z_H_db": mean_db, "mean_Z_H_ref": mean_ref,
            "point_mean_D_ni": mean_d, "point_rel_change_pct": rel_pct,
            "huc02_cluster_bootstrap": {
                "B_boot": b_boot, "n_clusters": n_h,
                "D_ni_ci95_two_sided": [float(np.quantile(huc_d_draws, 0.025)), float(np.quantile(huc_d_draws, 0.975))],
                "D_ni_one_sided_95_upper": huc_u95,
                "rel_pct_ci95_two_sided": [float(np.quantile(huc_rel_draws, 0.025)), float(np.quantile(huc_rel_draws, 0.975))],
                "rel_pct_one_sided_95_upper": float(np.quantile(huc_rel_draws, 0.95)),
            },
            "wy_block_bootstrap": {
                "B_boot": b_boot, "n_water_years": n_y,
                "D_ni_ci95_two_sided": [float(np.quantile(wy_d_draws, 0.025)), float(np.quantile(wy_d_draws, 0.975))],
                "D_ni_one_sided_95_upper": wy_u95,
                "rel_pct_ci95_two_sided": [float(np.quantile(wy_rel_draws, 0.025)), float(np.quantile(wy_rel_draws, 0.975))],
                "rel_pct_one_sided_95_upper": float(np.quantile(wy_rel_draws, 0.95)),
            },
            "raw_scale_5pct_noninferiority_ci_supported_both_dims": passes_both_raw_ni,
            "claim_scoping_rule": (
                "Supported on raw arithmetic scale in both HUC-02 and WY dimensions (post-hoc supplementary)."
                if passes_both_raw_ni else
                "NOT supported by raw-scale one-sided 95% upper CI in at least one dimension: withdraw any claim of raw-scale CI non-inferiority; report only as point-estimate trade-off + pre-registered log1p auxiliary check."
            ),
            "leave_one_huc_out": lohuc,
            "top10_most_influential_basins": top10,
        }

    return {
        "status": "post_hoc_supplementary_inference",
        "pre_registered_exp002_verdicts_unchanged": True,
        "sealed_shared_trajectories_sha256": shared_npz_sha256,
        "note": "Post-hoc supplementary raw-scale arithmetic mean Z_H non-inferiority inference (zero modification to exp002 sealed outputs and zero hyperparameter retuning). Split provenance: H6_nominal_vs_capped_exp_k20 is computed directly from SHA-256-verified sealed exp002 shared_trajectories.npz (parity <1e-6 vs main_methods_table.json); the 3 shock_35pct comparisons consume M5 deterministic frozen-src seed042 trajectories with automated <1e-12 parity verified against exp002/results/main_methods_table.json. Reported as a supplementary sensitivity analysis alongside the primary log1p(Z_H) evaluation.",
        "comparisons": out_comps,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 8))
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    t0 = time.perf_counter()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Frozen-code integrity & controller self-checks
    code_integrity = verify_frozen_code_integrity()
    mechanism_self_check = build_mechanism_self_check()

    vault_manifest = json.loads(VAULT_MANIFEST_PATH.read_text(encoding="utf-8"))
    holdout623_ids = sorted(str(b).zfill(8) for b in vault_manifest["sealed_confirmation_623_basins"])
    exp002_metrics = json.loads(EXP002_METRICS_PATH.read_text(encoding="utf-8"))
    shared_manifest = json.loads(SHARED_MANIFEST_PATH.read_text(encoding="utf-8"))
    npz_path = ROOT / shared_manifest["storage_path"]
    shared_npz_sha_ok = npz_path.exists() and (_sha256_file(npz_path) == shared_manifest["sha256"])

    # 2. Load shared CAMELS static attributes and Daymet forcing cache
    tier_map, huc_map, area_map = load_camels_static()
    dm_cache = load_daymet_cache(holdout623_ids)

    # 3. Parse seed042 (frozen vault) and run M1/M2/M3/M4/M6 in parallel
    basins_s42, meta_s42 = parse_seed_basins(VAL_P_PATH, TEST_P_PATH, holdout623_ids, dm_cache, tier_map, huc_map, area_map)
    basin_tiers = {bid: basins_s42[bid]["tier"] for bid in holdout623_ids}
    basin_hucs = {bid: basins_s42[bid]["huc_02"] for bid in holdout623_ids}

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        s42_results = list(ex.map(_process_seed042_full, [(bid, basins_s42[bid]) for bid in holdout623_ids], chunksize=8))
    s42_results.sort(key=lambda r: r["bid"])

    # 4. Aggregate M1 (10x2 sensitivity) & M2 (pathwise and finite-window conservative bounds)
    sens_nominal, sens_shock = {}, {}
    lc_grid_nom, lc_grid_shk = {}, {}
    total_la_viol = 0
    max_la_err_all = 0.0

    for label, kap, bc, eb, eg in SENS_GRID:
        pb_n_b1 = {r["bid"]: r["sens_n_b1"][label] for r in s42_results}
        pb_s_b1 = {r["bid"]: r["sens_s_b1"][label] for r in s42_results}
        pb_n_own = {r["bid"]: r["sens_n_own"][label] for r in s42_results}
        pb_s_own = {r["bid"]: r["sens_s_own"][label] for r in s42_results}
        lc_n = {r["bid"]: r["sens_lc_n"][label] for r in s42_results}
        lc_s = {r["bid"]: r["sens_lc_s"][label] for r in s42_results}
        b1_n = {r["bid"]: r["sens_b1_n"][label] for r in s42_results}
        b1_s = {r["bid"]: r["sens_b1_s"][label] for r in s42_results}

        vn = sum(r["sens_viol_n"][label] for r in s42_results)
        vs = sum(r["sens_viol_s"][label] for r in s42_results)
        en = max(r["sens_max_err_n"][label] for r in s42_results)
        es = max(r["sens_max_err_s"][label] for r in s42_results)
        total_la_viol += vn + vs
        max_la_err_all = max(max_la_err_all, en, es)

        sn = _summarize_with_per_tier(pb_n_b1, basin_tiers)
        sn["params"] = {"kappa": kap, "b_cap": bc, "eta_base": eb, "eta_gate": eg}
        sn["layer_a_violations"] = vn
        sn["layer_a_max_err"] = float(en)
        sn["max_lam_g_across_basins"] = float(max(lc_n[b]["lam_g_max"] for b in lc_n))
        if bc != 1.0:
            sn_own = summarize_basins(pb_n_own, basin_tiers)
            sn["own_b_cap_eval"] = {k: sn_own[k] for k in ("hf95", "uncond", "gated", "hf95_sat_freq", "hf95_tail_residual")}
            sn["own_b_cap_eval"]["b_cap"] = bc
        sens_nominal[label] = sn

        ss = _summarize_with_per_tier(pb_s_b1, basin_tiers)
        ss["params"] = {"kappa": kap, "b_cap": bc, "eta_base": eb, "eta_gate": eg}
        ss["layer_a_violations"] = vs
        ss["layer_a_max_err"] = float(es)
        ss["max_lam_g_across_basins"] = float(max(lc_s[b]["lam_g_max"] for b in lc_s))
        if bc != 1.0:
            ss_own = summarize_basins(pb_s_own, basin_tiers)
            ss["own_b_cap_eval"] = {k: ss_own[k] for k in ("hf95", "uncond", "gated", "hf95_sat_freq", "hf95_tail_residual")}
            ss["own_b_cap_eval"]["b_cap"] = bc
        sens_shock[label] = ss

        lc_grid_nom[label] = _summarize_layer_c_and_b1a(lc_n, b1_n, basin_tiers, bc)
        lc_grid_shk[label] = _summarize_layer_c_and_b1a(lc_s, b1_s, basin_tiers, bc)

    total_sens_runs = len(holdout623_ids) * len(SENS_GRID) * 2
    default_hf95_diff = abs(float(sens_nominal["kappa_1.0_default"]["hf95"]) - float(exp002_metrics["dbm_hf95_nominal"]))

    (out_dir / "sensitivity_grid_10x2.json").write_text(json.dumps({
        "note": "12,460 = 623 basins x 10 configs x 2 regimes (basin-config-regime combinations, NOT independent sample count).",
        "n_basins": len(holdout623_ids), "n_configs": len(SENS_GRID), "n_regimes": 2,
        "total_basin_config_regime_runs": total_sens_runs,
        "layer_a_violations_total": total_la_viol, "layer_a_max_err_all": float(max_la_err_all),
        "default_config_exp002_hf95_abs_diff": float(default_hf95_diff),
        "nominal": sens_nominal, "shock_35pct": sens_shock,
    }, indent=2), encoding="utf-8")

    b1_ge_ac_total = 0
    b1_ge_ac_viol = 0
    b1_ge_ac_min_margin = float("inf")
    for label, _, _, _, _ in SENS_GRID:
        for r in s42_results:
            for lc_k, b1_k in (("sens_lc_n", "sens_b1_n"), ("sens_lc_s", "sens_b1_s")):
                lc_e = r[lc_k][label]
                b1_e = r[b1_k][label]
                for bk, ak in (("B_uncond", "uncond_bound_rhs"), ("B_gated", "gated_bound_rhs")):
                    bv, av = b1_e[bk], lc_e[ak]
                    b1_ge_ac_total += 1
                    if bv is None or av is None or not (math.isfinite(bv) and math.isfinite(av)):
                        b1_ge_ac_viol += 1
                    else:
                        margin = float(bv - av)
                        if margin < b1_ge_ac_min_margin:
                            b1_ge_ac_min_margin = margin
                        if margin < -1e-12:
                            b1_ge_ac_viol += 1

    (out_dir / "layer_c_slack_distribution.json").write_text(json.dumps({
        "n_basins": len(holdout623_ids),
        "all_basins_all_10x2_b1_ge_ac_verification": {
            "total_checks": b1_ge_ac_total,
            "violations": b1_ge_ac_viol,
            "min_margin_B_minus_A": float(b1_ge_ac_min_margin),
            "all_hold": bool(b1_ge_ac_viol == 0 and b1_ge_ac_total == len(holdout623_ids) * len(SENS_GRID) * 2 * 2),
        },
        "default_nominal": lc_grid_nom["kappa_1.0_default"],
        "default_shock_35pct": lc_grid_shk["kappa_1.0_default"],
        "all_10_configs_nominal": lc_grid_nom,
        "all_10_configs_shock_35pct": lc_grid_shk,
    }, indent=2), encoding="utf-8")

    # 5. Aggregate M3 (Observation delay boundary)
    d0_parity_max = max(r["d0_parity_err"] for r in s42_results)
    delay_nom_out, delay_shk_out = {}, {}
    for d in DELAY_DAYS_GRID:
        sdn = _summarize_with_per_tier({r["bid"]: r["delay_n"][d] for r in s42_results}, basin_tiers)
        sds = _summarize_with_per_tier({r["bid"]: r["delay_s"][d] for r in s42_results}, basin_tiers)
        sdn["q99_total_excess_volume_mm3"] = float(sum(r["delay_q99_n"][d] for r in s42_results))
        sds["q99_total_excess_volume_mm3"] = float(sum(r["delay_q99_s"][d] for r in s42_results))
        delay_nom_out[f"d{d}"] = sdn
        delay_shk_out[f"d{d}"] = sds
    base_n, base_s = delay_nom_out["d0"], delay_shk_out["d0"]
    for d in DELAY_DAYS_GRID:
        k = f"d{d}"
        delay_nom_out[k]["delta_vs_d0"] = {
            "hf95_abs": float(delay_nom_out[k]["hf95"] - base_n["hf95"]),
            "hf95_rel_pct": float(100.0 * (delay_nom_out[k]["hf95"] - base_n["hf95"]) / base_n["hf95"]),
            "hf95_untruncated_abs": float(delay_nom_out[k]["hf95_untruncated"] - base_n["hf95_untruncated"]),
            "mean_w_abs": float(delay_nom_out[k]["mean_w"] - base_n["mean_w"]),
            "q99_volume_abs_mm3": float(delay_nom_out[k]["q99_total_excess_volume_mm3"] - base_n["q99_total_excess_volume_mm3"]),
        }
        delay_shk_out[k]["delta_vs_d0"] = {
            "hf95_abs": float(delay_shk_out[k]["hf95"] - base_s["hf95"]),
            "hf95_rel_pct": float(100.0 * (delay_shk_out[k]["hf95"] - base_s["hf95"]) / base_s["hf95"]),
            "hf95_untruncated_abs": float(delay_shk_out[k]["hf95_untruncated"] - base_s["hf95_untruncated"]),
            "mean_w_abs": float(delay_shk_out[k]["mean_w"] - base_s["mean_w"]),
            "q99_volume_abs_mm3": float(delay_shk_out[k]["q99_total_excess_volume_mm3"] - base_s["q99_total_excess_volume_mm3"]),
        }
    (out_dir / "observation_delay_boundary.json").write_text(json.dumps({
        "n_basins": len(holdout623_ids), "delay_days_grid": list(DELAY_DAYS_GRID),
        "d0_parity_max_abs_diff_mm_d": float(d0_parity_max),
        "nominal": delay_nom_out, "shock_35pct": delay_shk_out,
        "operational_boundary_interpretation": {
            "no_post_hoc_pass_threshold_policy": "Acceptable delay d* depends on an external agency's tolerance budget; no post-hoc pass cutoff is invented.",
            "nominal_d3_hf95_rel_pct": delay_nom_out["d3"]["delta_vs_d0"]["hf95_rel_pct"],
            "nominal_d3_q99_volume_rel_pct": float(100.0 * delay_nom_out["d3"]["delta_vs_d0"]["q99_volume_abs_mm3"] / base_n["q99_total_excess_volume_mm3"]),
            "shock_d3_hf95_rel_pct": delay_shk_out["d3"]["delta_vs_d0"]["hf95_rel_pct"],
            "contrast_vs_zero_feedback_exp004_scenario_b": "1-3d delay yields +1.07% to +2.12% nominal hf95 drift (descriptive), in contrast to +43.8% degradation when removing online feedback completely (exp004 Scenario B).",
            "descriptive_inference_caveat": "Descriptive point-estimate evaluations only; no formal hypothesis testing or causal autocorrelation mechanism claimed.",
        },
    }, indent=2), encoding="utf-8")

    # 6. Aggregate M4 (Asymmetric cost curves)
    def _agg_asym(key_field: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for m in CORE_11_METHODS:
            defs = [r[key_field][m]["mean_def_mm_d"] for r in s42_results if r[key_field][m]["mean_def_mm_d"] is not None]
            overs = [r[key_field][m]["mean_over_mm_d"] for r in s42_results if r[key_field][m]["mean_over_mm_d"] is not None]
            defs_n = [r[key_field][m]["mean_def_norm"] for r in s42_results if r[key_field][m]["mean_def_norm"] is not None]
            overs_n = [r[key_field][m]["mean_over_norm"] for r in s42_results if r[key_field][m]["mean_over_norm"] is not None]
            defs_hf = [r[key_field][m]["hf95_def_mm_d"] for r in s42_results if r[key_field][m]["hf95_def_mm_d"] is not None]
            overs_hf = [r[key_field][m]["hf95_over_mm_d"] for r in s42_results if r[key_field][m]["hf95_over_mm_d"] is not None]
            md, mo = float(np.mean(defs)), float(np.mean(overs))
            mdn, mon = float(np.mean(defs_n)), float(np.mean(overs_n))
            mdh, moh = float(np.mean(defs_hf)), float(np.mean(overs_hf))
            per_tier_cost = {}
            for t in TIERS:
                sub = [r[key_field][m] for r in s42_results if r["tier"] == t]
                td = float(np.mean([x["mean_def_mm_d"] for x in sub if x["mean_def_mm_d"] is not None]))
                to = float(np.mean([x["mean_over_mm_d"] for x in sub if x["mean_over_mm_d"] is not None]))
                per_tier_cost[t] = {str(rho): float(rho * td + to) for rho in ASYM_RATIOS}
            out[m] = {
                "n_basins": len(defs), "hf95_valid_n": len(defs_hf),
                "mean_deficit_mm_d": md, "mean_over_mm_d": mo,
                "mean_cost_mm_d": {str(rho): float(rho * md + mo) for rho in ASYM_RATIOS},
                "mean_cost_norm_by_scale": {str(rho): float(rho * mdn + mon) for rho in ASYM_RATIOS},
                "hf95_cond_cost_mm_d": {str(rho): float(rho * mdh + moh) for rho in ASYM_RATIOS},
                "per_tier_mean_cost_mm_d": per_tier_cost,
            }
        return out

    asym_nom = _agg_asym("asym_n")
    asym_shk = _agg_asym("asym_s")
    (out_dir / "asymmetric_cost_curves.json").write_text(json.dumps({
        "formula": "C_t(rho) = rho * (Q_t - U_t)_+ + (U_t - Q_t)_+, descriptive evaluation-only (zero re-tuning).",
        "n_basins": len(holdout623_ids), "ratios": list(ASYM_RATIOS),
        "methods_nominal": asym_nom, "methods_shock_35pct": asym_shk,
        "rankings_nominal_mm_d": {str(r): sorted(CORE_11_METHODS, key=lambda m: asym_nom[m]["mean_cost_mm_d"][str(r)]) for r in ASYM_RATIOS},
        "rankings_nominal_norm_by_scale": {str(r): sorted(CORE_11_METHODS, key=lambda m: asym_nom[m]["mean_cost_norm_by_scale"][str(r)]) for r in ASYM_RATIOS},
    }, indent=2), encoding="utf-8")

    # 7. M6: Post-hoc supplementary raw-scale Z_H non-inferiority CIs & 18-fold LOHUC
    if not shared_npz_sha_ok:
        raise RuntimeError(f"Sealed exp002 shared_trajectories.npz SHA-256 verification failed: {npz_path}")
    exp002_main_table = json.loads(EXP002_MAIN_TABLE_PATH.read_text(encoding="utf-8"))
    raw_zh_payload = compute_raw_scale_zh_audit(
        s42_results,
        basins_s42,
        npz_path,
        shared_manifest["sha256"],
        exp002_main_table,
        basin_hucs,
        b_boot=1000,
        seed=42,
    )
    (out_dir / "raw_scale_zh_noninferiority_audit.json").write_text(json.dumps(raw_zh_payload, indent=2), encoding="utf-8")

    # 8. M5: FULL 5-SEED REPEATED-MEASURES EVALUATION (seed042 + synced seed007/137/1337/2024)
    manifest_txt = (EXP009_UPSTREAM_DIR / "sha256_manifest.txt").read_text(encoding="utf-8")
    expected_test_sha: dict[str, str] = {}
    cur_s = None
    for ln in manifest_txt.splitlines():
        mm = re.match(r"##\s*seed=(\d+)", ln.strip())
        if mm:
            cur_s = f"seed{int(mm.group(1)):03d}"
            continue
        if cur_s and "test/model_epoch030/test_results.p" in ln:
            expected_test_sha[cur_s] = ln.strip().split()[0]

    per_seed_avail: dict[str, Any] = {}
    per_seed_comp: dict[str, Any] = {}
    per_seed_ev_n: dict[str, dict[str, dict[str, dict]]] = {}  # seed -> method -> bid -> ev
    per_seed_ev_s: dict[str, dict[str, dict[str, dict]]] = {}
    per_seed_sum_n: dict[str, dict[str, Any]] = {}
    per_seed_sum_s: dict[str, dict[str, Any]] = {}
    ms_la_viol_total = 0
    ms_la_max_err = 0.0
    verified_seeds_cnt = 0

    # Register seed042 from s42_results (exact zero re-computation!)
    s42_sha = _sha256_file(TEST_P_PATH)
    s42_ok = s42_sha == expected_test_sha.get("seed042")
    if s42_ok:
        verified_seeds_cnt += 1
    per_seed_avail["seed042"] = {
        "source": "primary_seed042_archive (exp002)", "expected_sha256": expected_test_sha.get("seed042"),
        "actual_sha256": s42_sha, "sha256_verified": s42_ok,
    }
    per_seed_comp["seed042"] = {**meta_s42, "q_obs_max_abs_diff_vs_seed042": 0.0}
    per_seed_ev_n["seed042"] = {m: {r["bid"]: r["ev11_n"][m] for r in s42_results} for m in CORE_11_METHODS}
    per_seed_ev_s["seed042"] = {m: {r["bid"]: r["ev11_s"][m] for r in s42_results} for m in CORE_11_METHODS}
    per_seed_sum_n["seed042"] = {m: _summarize_with_per_tier(per_seed_ev_n["seed042"][m], basin_tiers) for m in CORE_11_METHODS}
    per_seed_sum_s["seed042"] = {m: _summarize_with_per_tier(per_seed_ev_s["seed042"][m], basin_tiers) for m in CORE_11_METHODS}
    ms_la_viol_total += sens_nominal["kappa_1.0_default"]["layer_a_violations"] + sens_shock["kappa_1.0_default"]["layer_a_violations"]
    ms_la_max_err = max(ms_la_max_err, sens_nominal["kappa_1.0_default"]["layer_a_max_err"], sens_shock["kappa_1.0_default"]["layer_a_max_err"])

    # Evaluate the 4 synced remote seeds
    for sname, sdir_name in SEEDS_SPEC:
        if sname == "seed042":
            continue
        val_p = EXP009_SYNC_DIR / sdir_name / "validation/model_epoch030/validation_results.p"
        test_p = EXP009_SYNC_DIR / sdir_name / "test/model_epoch030/test_results.p"
        if not (val_p.exists() and test_p.exists()):
            raise FileNotFoundError(f"Missing synced exp009 pickles for {sname}: {val_p}, {test_p}")
        act_sha = _sha256_file(test_p)
        ok_sha = act_sha == expected_test_sha.get(sname)
        if not ok_sha:
            raise RuntimeError(f"SHA-256 mismatch for {sname}: {act_sha} != {expected_test_sha.get(sname)}")
        verified_seeds_cnt += 1
        per_seed_avail[sname] = {
            "source": "retrained_seed_archive (.cache/exp009_4seeds)",
            "expected_sha256": expected_test_sha.get(sname),
            "actual_sha256": act_sha, "sha256_verified": ok_sha,
        }
        basins_s, meta_s = parse_seed_basins(val_p, test_p, holdout623_ids, dm_cache, tier_map, huc_map, area_map)
        # Verify exact Q_obs identity vs seed042 across all 623 basins
        q_diff_max = 0.0
        for bid in holdout623_ids:
            for a, b_val, va, vb in zip(basins_s[bid]["q_obs_val"], basins_s42[bid]["q_obs_val"], basins_s[bid]["valid_val"], basins_s42[bid]["valid_val"]):
                if va and vb and abs(a - b_val) > q_diff_max:
                    q_diff_max = abs(a - b_val)
        per_seed_comp[sname] = {**meta_s, "q_obs_max_abs_diff_vs_seed042": float(q_diff_max)}

        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            s_res = list(ex.map(_process_extra_seed_basin, [(bid, basins_s[bid]) for bid in holdout623_ids], chunksize=8))
        ms_la_viol_total += sum(r["viol"] for r in s_res)
        ms_la_max_err = max(ms_la_max_err, max(r["max_err"] for r in s_res))

        per_seed_ev_n[sname] = {m: {r["bid"]: r["ev11_n"][m] for r in s_res} for m in CORE_11_METHODS}
        per_seed_ev_s[sname] = {m: {r["bid"]: r["ev11_s"][m] for r in s_res} for m in CORE_11_METHODS}
        per_seed_sum_n[sname] = {m: _summarize_with_per_tier(per_seed_ev_n[sname][m], basin_tiers) for m in CORE_11_METHODS}
        per_seed_sum_s[sname] = {m: _summarize_with_per_tier(per_seed_ev_s[sname][m], basin_tiers) for m in CORE_11_METHODS}

    seed_names = [s for s, _ in SEEDS_SPEC]

    def _agg_5seed(per_seed_ev: dict, per_seed_sum: dict) -> dict[str, Any]:
        method_summary: dict[str, Any] = {}
        for m in CORE_11_METHODS:
            hf_s = [float(per_seed_sum[s][m]["hf95"]) for s in seed_names]
            zh_s = [float(per_seed_sum[s][m]["hf95_untruncated"]) for s in seed_names]
            mw_s = [float(per_seed_sum[s][m]["mean_w"]) for s in seed_names]
            sp_s = [float(per_seed_sum[s][m]["tier_hf95_range"]) for s in seed_names]
            rm_s = [float(per_seed_sum[s][m]["worst_tier_R_max"]) for s in seed_names]
            worst_idx = int(np.argmax(hf_s))
            best_idx = int(np.argmin(hf_s))
            # Within-basin SD across 5 seeds (true repeated-measures decomposition!)
            wb_stds = []
            for bid in holdout623_ids:
                vals_b = [per_seed_ev[s][m][bid]["hf95"] for s in seed_names if per_seed_ev[s][m][bid]["hf95"] is not None]
                if len(vals_b) == 5:
                    wb_stds.append(float(np.std(vals_b, ddof=1)))
            method_summary[m] = {
                "hf95_per_seed": {s: float(per_seed_sum[s][m]["hf95"]) for s in seed_names},
                "hf95_mean_across_5seeds": float(np.mean(hf_s)),
                "hf95_sd_across_5seeds": float(np.std(hf_s, ddof=1)),
                "hf95_min_seed": {"seed": seed_names[best_idx], "value": hf_s[best_idx]},
                "hf95_worst_seed_descriptive": {"seed": seed_names[worst_idx], "value": hf_s[worst_idx]},
                "hf95_within_basin_sd_median": float(np.median(wb_stds)),
                "hf95_within_basin_sd_mean": float(np.mean(wb_stds)),
                "Z_H_mean_across_5seeds": float(np.mean(zh_s)),
                "Z_H_sd_across_5seeds": float(np.std(zh_s, ddof=1)),
                "mean_w_mean_across_5seeds": float(np.mean(mw_s)),
                "mean_w_sd_across_5seeds": float(np.std(mw_s, ddof=1)),
                "tier_spread_mean_across_5seeds": float(np.mean(sp_s)),
                "tier_spread_sd_across_5seeds": float(np.std(sp_s, ddof=1)),
                "worst_tier_Rmax_mean_across_5seeds": float(np.mean(rm_s)),
            }

        # Paired differences (baseline - db_ocsc_max; positive = db_ocsc_max reduces risk) — ALL 10 non-DB references
        paired_vs_dbm: dict[str, Any] = {}
        for ref in ("sb_ocsc_0.02", "sb_ocsc_0.015", "pid_risk_0.02", "gpid_unclamped_0.015", "gpid_clamped_loose_0.020", "off_dual_0.020_0.030", "capped_exp_k20", "p6_eq3_unproj", "p6_explicit_unproj", "db_ocsc_add"):
            per_seed_diff = {}
            per_seed_rel_pct = {}
            wb_avg_diff: dict[str, float] = {}
            for s in seed_names:
                d_s = []
                r_s, db_s = [], []
                for bid in holdout623_ids:
                    a = per_seed_ev[s]["db_ocsc_max"][bid]["hf95"]
                    b_v = per_seed_ev[s][ref][bid]["hf95"]
                    if a is not None and b_v is not None:
                        d_s.append(b_v - a); r_s.append(b_v); db_s.append(a)
                per_seed_diff[s] = float(np.mean(d_s))
                per_seed_rel_pct[s] = float(100.0 * (np.mean(r_s) - np.mean(db_s)) / np.mean(r_s))
            for bid in holdout623_ids:
                ds_b = []
                for s in seed_names:
                    a = per_seed_ev[s]["db_ocsc_max"][bid]["hf95"]
                    b_v = per_seed_ev[s][ref][bid]["hf95"]
                    if a is not None and b_v is not None:
                        ds_b.append(b_v - a)
                if len(ds_b) == 5:
                    wb_avg_diff[bid] = float(np.mean(ds_b))
            worst_s = min(seed_names, key=lambda s: per_seed_diff[s])
            paired_vs_dbm[ref] = {
                "convention": "ref_hf95 - db_ocsc_max_hf95 (>0 means db_ocsc_max has lower hf95)",
                "per_seed_mean_diff": per_seed_diff,
                "per_seed_rel_reduction_pct": per_seed_rel_pct,
                "across_5seed_mean_diff": float(np.mean(list(per_seed_diff.values()))),
                "across_5seed_sd_diff": float(np.std(list(per_seed_diff.values()), ddof=1)),
                "worst_seed_descriptive_selection_caveat": {"seed": worst_s, "mean_diff": per_seed_diff[worst_s], "rel_reduction_pct": per_seed_rel_pct[worst_s]},
                "within_basin_5seed_avg_huc02_cluster_ci": _huc_cluster_bootstrap_paired(wb_avg_diff, basin_hucs, b_boot=1000, seed=42),
            }
        return {"methods_5seed_summary": method_summary, "paired_diff_vs_db_ocsc_max": paired_vs_dbm}

    agg5_nom = _agg_5seed(per_seed_ev_n, per_seed_sum_n)
    agg5_shk = _agg_5seed(per_seed_ev_s, per_seed_sum_s)

    mseed_payload = {
        "audit_rule": "within-basin repeated-measures across 5 verified independent LSTM training seeds (not treated as 623x5=3,115 independent samples). Worst-seed summaries are explicitly descriptive (post-hoc selection effect noted).",
        "multiseed_5seed_status": "COMPLETE_5_SEEDS",
        "local_test_pickles_available": verified_seeds_cnt,
        "total_expected_seeds": 5,
        "seed042_sha256_verified": bool(s42_ok),
        "all_5_seeds_sha256_verified": bool(verified_seeds_cnt == 5),
        "multiseed_total_dbm_runs": len(seed_names) * len(holdout623_ids) * 2,
        "multiseed_layer_a_violations_total": int(ms_la_viol_total),
        "multiseed_layer_a_max_err": float(ms_la_max_err),
        "per_seed_availability_and_sha256": per_seed_avail,
        "comparability_verification": per_seed_comp,
        "repeated_measures_nominal": agg5_nom,
        "repeated_measures_shock_35pct": agg5_shk,
        "per_seed_nominal": {
            s: {m: {k: per_seed_sum_n[s][m][k] for k in ("hf95", "hf95_untruncated", "mean_w", "p95_w_p95", "tier_hf95_range", "worst_tier_R_max", "hf95_valid_n")} for m in CORE_11_METHODS}
            for s in seed_names
        },
        "per_seed_shock_35pct": {
            s: {m: {k: per_seed_sum_s[s][m][k] for k in ("hf95", "hf95_untruncated", "mean_w", "p95_w_p95", "tier_hf95_range", "worst_tier_R_max", "hf95_valid_n")} for m in CORE_11_METHODS}
            for s in seed_names
        },
    }
    (out_dir / "multiseed_audit.json").write_text(json.dumps(mseed_payload, indent=2), encoding="utf-8")

    b1_def = lc_grid_nom["kappa_1.0_default"]["layer_b1a_conservative_bound"]

    # 10. Master metrics.json
    lc_def_n = lc_grid_nom["kappa_1.0_default"]
    dbm5_n = agg5_nom["methods_5seed_summary"]["db_ocsc_max"]
    dbm5_s = agg5_shk["methods_5seed_summary"]["db_ocsc_max"]
    runtime_sec = time.perf_counter() - t0

    metrics = {
        "experiment_id": "exp005_multiseed_and_sensitivity_robustness",
        "runtime_seconds": round(runtime_sec, 2),
        "n_basins_evaluated": len(holdout623_ids),
        "frozen_src_integrity_verified": 1 if code_integrity["verified"] else 0,
        "shared_trajectories_npz_sha256_verified": 1 if shared_npz_sha_ok else 0,
        "sens_total_basin_config_regime_runs": total_sens_runs,
        "sens_layer_a_violations_total": int(total_la_viol),
        "sens_layer_a_max_err_all": float(max_la_err_all),
        "default_config_nominal_hf95": float(sens_nominal["kappa_1.0_default"]["hf95"]),
        "default_config_exp002_hf95_abs_diff": float(default_hf95_diff),
        "sens_nominal_hf95_min_across_10": float(min(v["hf95"] for v in sens_nominal.values())),
        "sens_nominal_hf95_max_across_10": float(max(v["hf95"] for v in sens_nominal.values())),
        "layer_c_uncond_bound_lt_b_frac": float(lc_def_n["uncond_bound_lt_b_frac"]),
        "layer_c_gated_bound_lt_b_frac": float(lc_def_n["gated_bound_lt_b_frac"]),
        "b1_uncond_nontriv_count": int(b1_def["B_uncond_lt_b_count"]),
        "b1_gated_nontriv_count": int(b1_def["B_gated_lt_b_count"]),
        "b1_uncond_nontriv_frac": float(b1_def["B_uncond_lt_b_frac"]),
        "b1_gated_nontriv_frac": float(b1_def["B_gated_lt_b_frac"]),
        "b1_N_b_nontriv_median": float(b1_def["N_b_nontriv"]["median"]),
        "b1_N_g_nontriv_median": float(b1_def["N_g_nontriv"]["median"]),
        "delay_d0_parity_max_abs_diff": float(d0_parity_max),
        "delay_d1_nominal_hf95": float(delay_nom_out["d1"]["hf95"]),
        "delay_d2_nominal_hf95": float(delay_nom_out["d2"]["hf95"]),
        "delay_d3_nominal_hf95": float(delay_nom_out["d3"]["hf95"]),
        "asym_cost_rho10_db_ocsc_max_mm_d": float(asym_nom["db_ocsc_max"]["mean_cost_mm_d"]["10"]),
        "exp009_verified_seeds_count": int(verified_seeds_cnt),
        "multiseed_5seed_status": "COMPLETE_5_SEEDS",
        "multiseed_layer_a_violations_total": int(ms_la_viol_total),
        "multiseed_5seed_dbm_nominal_hf95_mean": float(dbm5_n["hf95_mean_across_5seeds"]),
        "multiseed_5seed_dbm_nominal_hf95_std": float(dbm5_n["hf95_sd_across_5seeds"]),
        "multiseed_5seed_dbm_shock_hf95_mean": float(dbm5_s["hf95_mean_across_5seeds"]),
        "multiseed_5seed_dbm_shock_hf95_std": float(dbm5_s["hf95_sd_across_5seeds"]),
        "raw_scale_zh_audit_complete": 1,
        "_meta": {
            "code_integrity": code_integrity,
            "mechanism_self_check": mechanism_self_check,
            "workers": args.workers,
        },
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(
        f"exp005 completed in {runtime_sec:.2f}s | 5-seed dbm nominal hf95={dbm5_n['hf95_mean_across_5seeds']:.4f}+/-{dbm5_n['hf95_sd_across_5seeds']:.4f} | "
        f"B1a={b1_def['B_uncond_lt_b_count']}/{b1_def['B_gated_lt_b_count']} | ms_la_viol={ms_la_viol_total}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
