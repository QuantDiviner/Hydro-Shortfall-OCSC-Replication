#!/usr/bin/env python3
"""Zero-retuning 623-basin continental blind evaluation (exp002_blind623_main_confirmation).

Executes the frozen DB-OCSC algorithm and all 17+ literature-faithful & common-component
architecture-matched baselines once without retuning across the 623 unseen CAMELS-US evaluation basins (WY2001-2014)
using frozen hyperparameters and frozen src/ packages locked in calibration_token.json.

Per-basin replay and B=1000 concatenated-WY bootstrap draws are parallelized across CPU cores
with fixed pre-drawn PCG64(42) seeds/indices for 100% bit-exact determinism.

Supports `--dev48-dry-run` (writes to a temporary directory and loads only the 48 design-subset
dev basins) solely for pre-authorization loader & pipeline verification without touching the
623 confirmation basins.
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
import sys
import time
import zipfile
from collections import defaultdict
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines.runners import (
    empirical_quantile_sorted,
    run_aci_logspace,
    run_agaci,
    run_dtaci,
    run_gated_pid,
    run_offline_dual_crc,
    run_pid_risk,
    run_rolling_rc_original,
    run_rolling_residual_recal,
    run_sb_ocsc,
)
from src.evaluation.metrics import eval_basin, mean_list, summarize_basins
from src.evaluation.stats import (
    ALPHA_DIM_CONSERVATIVE,
    ALPHA_FWER_ONE,
    _agg_subset_from_basin_records,
    aggregate_wy_concatenated,
    compute_all_21_components,
    evaluate_confirmation_families,
    pack_wy_sufficient_stats,
)
from src.ocsc.db_ocsc import calibrate_offline_crc, run_db_ocsc_basin
from src.ocsc.envelope import ALPHA_01, C0_SCALE, EPS_LOG, capped_exp_k20_u, upper_bound_u
from src.ocsc.gates import (
    build_fixed_seasonal_gate,
    build_hydro_gates,
    build_random_seasonal_gate,
    compute_causal_proxies,
    quantile_unsorted,
)

EXP_DIR = pathlib.Path(__file__).resolve().parent
CAL_TOKEN_PATH = ROOT / "experiments/exp001_theory_and_dev48_freeze/results/calibration_token.json"
VAULT_DIR = ROOT / "data/raw/camels_us_hindcasts"
VAULT_MANIFEST = VAULT_DIR / "vault_manifest_and_holdout623.json"
VAL_P_PATH = VAULT_DIR / "validation_results_exp002_seed42.p"
TEST_P_PATH = VAULT_DIR / "test_results_exp002_seed42.p"
CAMELS_DIR = ROOT / "data/external/camels_us"
DAYMET_ZIP = CAMELS_DIR / "basin_timeseries_v1p2_metForcing_obsFlow.zip"

SB_ALPHAS = (0.04, 0.03, 0.02, 0.015, 0.01, 0.007, 0.005)
PID_ALPHAS = (0.04, 0.02, 0.01, 0.005)
OD_SWEEP = ((0.02, 0.05), (0.02, 0.035), (0.02, 0.03), (0.015, 0.02))
GPID_CONFIGS = (
    ("gpid_unclamped_0.020", False, 0.020, False),
    ("gpid_unclamped_0.015", False, 0.015, False),
    ("gpid_unclamped_0.010", False, 0.010, False),
    ("gpid_clamped_0.020", True, 0.020, False),
    ("gpid_clamped_0.015", True, 0.015, False),
    ("gpid_clamped_loose_0.020", True, 0.020, True),
    ("gpid_clamped_loose_0.015", True, 0.015, True),
)
VARIANTS_CFG = (
    ("db_ocsc_max", "max_eq3", True, "bin", "piecewise_k1"),
    ("db_ocsc_add", "add", True, "bin", "piecewise_k1"),
    ("db_ocsc_max_soft05", "max_eq3", True, "soft", "piecewise_k1"),
    ("p6_explicit_unproj", "max_explicit", False, "bin", "piecewise_k1"),
    ("p6_eq3_unproj", "max_eq3", False, "bin", "piecewise_k1"),
    ("capped_exp_k20", "max_eq3", True, "bin", "capped_exp_k20"),
)
SAVE_TRACE_VARIANTS = {"db_ocsc_max", "p6_explicit_unproj", "p6_eq3_unproj", "db_ocsc_add"}


def _sha256_file(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify_frozen_code_integrity() -> dict[str, Any]:
    tok = json.loads(CAL_TOKEN_PATH.read_text(encoding="utf-8"))
    drifted = []
    checked = {}
    for rel, expected in (tok.get("pipeline_files") or {}).items():
        cur = _sha256_file(ROOT / rel)
        checked[rel] = cur
        if cur != expected:
            drifted.append({"file": rel, "expected": expected, "actual": cur})
    if drifted:
        raise RuntimeError(f"Frozen code drift detected vs calibration_token.json: {drifted}")
    return {"verified": True, "n_files": len(checked), "token_issued_at": tok.get("issued_at")}


def load_camels_static() -> tuple[dict[str, str], dict[str, str], dict[str, float]]:
    tier_map: dict[str, str] = {}
    with (CAMELS_DIR / "camels_clim.txt").open("r", encoding="utf-8") as f:
        hdr = f.readline().strip().split(";")
        idx_ar = hdr.index("aridity")
        idx_fs = hdr.index("frac_snow")
        for ln in f:
            p = ln.strip().split(";")
            if len(p) > max(idx_ar, idx_fs):
                bid = p[0].zfill(8)
                ar = float(p[idx_ar])
                fs = float(p[idx_fs])
                if fs >= 0.4:
                    tier_map[bid] = "snow"
                elif ar >= 1.5:
                    tier_map[bid] = "dry"
                elif ar >= 1.0:
                    tier_map[bid] = "semi_arid"
                else:
                    tier_map[bid] = "humid"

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
    yr = int(date_str[:4])
    mo = int(date_str[5:7])
    return yr + 1 if mo >= 10 else yr


def load_basins_from_vault(target_basin_ids: list[str]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    tier_map, huc_map, area_map = load_camels_static()
    with VAL_P_PATH.open("rb") as f:
        val_d = pickle.load(f)
    with TEST_P_PATH.open("rb") as f:
        test_d = pickle.load(f)

    zf = zipfile.ZipFile(DAYMET_ZIP, "r")
    daymet_entry: dict[str, str] = {}
    for n in zf.namelist():
        if "basin_mean_forcing/daymet/" in n and n.endswith("_lump_cida_forcing_leap.txt"):
            bid = n.split("/")[-1].split("_")[0].zfill(8)
            daymet_entry[bid] = n

    parsed: dict[str, dict[str, Any]] = {}
    dq = {
        "total_cal_days": 0,
        "invalid_cal_days": 0,
        "total_val_days": 0,
        "invalid_val_days": 0,
        "nan_q_obs_cal": 0,
        "neg_q_obs_cal": 0,
        "nan_q_hat_cal": 0,
        "nan_forcing_cal": 0,
        "nan_q_obs_val": 0,
        "neg_q_obs_val": 0,
        "nan_q_hat_val": 0,
        "nan_forcing_val": 0,
        "daymet_swe_nonzero_basins": 0,
        "daymet_swe_max_mm": 0.0,
        "basins_with_any_invalid_val_days": 0,
    }

    for bid in sorted(target_basin_ids):
        if bid not in val_d or bid not in test_d:
            raise KeyError(f"Basin {bid} missing in upstream hindcast archive")
        if bid not in daymet_entry:
            raise KeyError(f"Basin {bid} missing in CAMELS Daymet forcing zip")

        dm: dict[str, tuple[float, float, float]] = {}
        swe_max_b = 0.0
        for ln in zf.read(daymet_entry[bid]).decode("utf-8").splitlines()[4:]:
            p = ln.split()
            if len(p) >= 9:
                ds = f"{int(p[0]):04d}-{int(p[1]):02d}-{int(p[2]):02d}"
                pr = float(p[5])
                sw = float(p[7])
                tm = float(p[8])
                if math.isfinite(sw) and sw > swe_max_b:
                    swe_max_b = sw
                dm[ds] = (pr, tm, sw)
        if swe_max_b > 0.0:
            dq["daymet_swe_nonzero_basins"] += 1
            dq["daymet_swe_max_mm"] = max(dq["daymet_swe_max_mm"], swe_max_b)

        vx = val_d[bid]["1D"]["xr"]
        tx = test_d[bid]["1D"]["xr"]
        v_dates = [str(d)[:10] for d in vx["date"].values]
        v_obs = vx["QObs(mm/d)_obs"].values.reshape(-1)
        v_sim = vx["QObs(mm/d)_sim"].values.reshape(-1)
        t_dates = [str(d)[:10] for d in tx["date"].values]
        t_obs = tx["QObs(mm/d)_obs"].values.reshape(-1)
        t_sim = tx["QObs(mm/d)_sim"].values.reshape(-1)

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

        q_obs_cal, q_tilde_cal, p3_cal, m3_cal, dates_cal, valid_cal = [], [], [], [], [], []
        q_obs_val, q_tilde_val, p3_val, m3_val, wy_val, dates_val, valid_val = [], [], [], [], [], [], []
        inv_val_b = 0

        for i, r in enumerate(rows):
            ds, sp, wy, qo_raw, qh_raw, _, tm_i, sw_i = r
            p3_i, m3_i = p3_all[i], m3_all[i]
            swe_prev_i = swe[i - 3] if i >= 3 else swe[0]
            forcing_ok = (
                math.isfinite(p3_i)
                and math.isfinite(m3_i)
                and math.isfinite(tm_i)
                and math.isfinite(sw_i)
                and math.isfinite(swe_prev_i)
            )
            qo_fin = math.isfinite(qo_raw)
            qo_nonneg = qo_fin and (qo_raw >= 0.0)
            qh_fin = math.isfinite(qh_raw)
            is_valid = qo_nonneg and qh_fin and forcing_ok
            qt = (qh_raw if qh_raw > 0.0 else 0.0) if qh_fin else float("nan")

            if sp == "cal":
                dq["total_cal_days"] += 1
                if not is_valid:
                    dq["invalid_cal_days"] += 1
                    if not qo_fin:
                        dq["nan_q_obs_cal"] += 1
                    elif qo_raw < 0.0:
                        dq["neg_q_obs_cal"] += 1
                    if not qh_fin:
                        dq["nan_q_hat_cal"] += 1
                    if not forcing_ok:
                        dq["nan_forcing_cal"] += 1
                q_obs_cal.append(qo_raw)
                q_tilde_cal.append(qt)
                p3_cal.append(p3_i)
                m3_cal.append(m3_i)
                dates_cal.append(ds)
                valid_cal.append(is_valid)
            else:
                dq["total_val_days"] += 1
                if not is_valid:
                    dq["invalid_val_days"] += 1
                    inv_val_b += 1
                    if not qo_fin:
                        dq["nan_q_obs_val"] += 1
                    elif qo_raw < 0.0:
                        dq["neg_q_obs_val"] += 1
                    if not qh_fin:
                        dq["nan_q_hat_val"] += 1
                    if not forcing_ok:
                        dq["nan_forcing_val"] += 1
                q_obs_val.append(qo_raw)
                q_tilde_val.append(qt)
                p3_val.append(p3_i)
                m3_val.append(m3_i)
                wy_val.append(wy)
                dates_val.append(ds)
                valid_val.append(is_valid)

        if inv_val_b > 0:
            dq["basins_with_any_invalid_val_days"] += 1

        qo_cal_valid_obs = [qo for qo, vc in zip(q_obs_cal, valid_cal) if vc]
        cal_q95 = float(np.quantile(qo_cal_valid_obs, 0.95))
        cal_q99 = float(np.quantile(qo_cal_valid_obs, 0.99))

        parsed[bid] = {
            "tier": tier_map[bid],
            "huc_02": huc_map[bid],
            "area_km2": area_map[bid],
            "cal_q95": cal_q95,
            "cal_q99": cal_q99,
            "scale": cal_q95 + C0_SCALE,
            "dates_cal": dates_cal,
            "dates_val": dates_val,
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
            "invalid_val_days": inv_val_b,
        }
    zf.close()
    return parsed, dq


def _process_one_basin(args_tuple: tuple) -> dict[str, Any]:
    """Execute ALL frozen methods + 200 random-gate permutations for one basin independently."""
    bid, b, exp_gscp, all_wys, save_npz = args_tuple
    vc_mask = b["valid_cal"]
    qo_cal_v = [x for x, v in zip(b["q_obs_cal"], vc_mask) if v]
    qt_cal_v = [x for x, v in zip(b["q_tilde_cal"], vc_mask) if v]
    p3_cal_v = [x for x, v in zip(b["p3_cal"], vc_mask) if v]
    m3_cal_v = [x for x, v in zip(b["m3_cal"], vc_mask) if v]
    dt_cal_v = [x for x, v in zip(b["dates_cal"], vc_mask) if v]

    gi = build_hydro_gates(qt_cal_v, p3_cal_v, m3_cal_v, b["q_tilde_val"], b["p3_val"], b["m3_val"])
    wcb, wvb, wvs = gi["wc_bin"], gi["we_bin"], gi["we_soft"]
    vm = b["valid_val"]
    qo, qt, sc, q95, q99 = b["q_obs_val"], b["q_tilde_val"], b["scale"], b["cal_q95"], b["cal_q99"]

    wvb_v = [w for w, v in zip(wvb, vm) if v]
    p_t = (sum(wvb_v) / len(wvb_v)) if wvb_v else 0.0

    cq, cp, cm = gi["eval_comp_q"], gi["eval_comp_p"], gi["eval_comp_m"]
    uq_hf = up_hf = um_hf = tot_hf = 0
    for i, qoi in enumerate(qo):
        if vm[i] and qoi > q95:
            tot_hf += 1
            if cq[i] and not cp[i] and not cm[i]:
                uq_hf += 1
            if cp[i] and not cq[i] and not cm[i]:
                up_hf += 1
            if cm[i] and not cq[i] and not cp[i]:
                um_hf += 1

    cs = sorted(math.log(o + EPS_LOG) - math.log(q + EPS_LOG) for o, q in zip(qo_cal_v, qt_cal_v))
    q_bscp = empirical_quantile_sorted(cs, 1.0 - ALPHA_01)
    sb_th = {a: calibrate_offline_crc(qo_cal_v, qt_cal_v, sc, a) for a in SB_ALPHAS}
    th0 = max(0.0, sb_th[0.02])
    qo_g = [o for o, w in zip(qo_cal_v, wcb) if w > 0.0]
    qt_g = [q for q, w in zip(qt_cal_v, wcb) if w > 0.0]
    n_act_cal = len(qo_g)
    th1 = max(th0, calibrate_offline_crc(qo_g, qt_g, sc, 0.03)) if qo_g else th0
    th1_loose = max(th0, calibrate_offline_crc(qo_g, qt_g, sc, 0.05)) if qo_g else th0

    early_m = [wy <= 2007 for wy in b["wy_val"]]
    late_m = [wy > 2007 for wy in b["wy_val"]]
    wy_ms = {y: [wy == y for wy in b["wy_val"]] for y in all_wys}
    T = len(qo)
    half = T // 2
    q_shk = [
        (qt[t] + 1.35 * (qo[t] - qt[t])) if (vm[t] and t >= half and qo[t] > qt[t]) else qo[t]
        for t in range(T)
    ]

    main_ev: dict[str, dict] = {}
    sub_ev: dict[str, dict] = {}
    conf_n: dict[str, dict] = {}
    conf_s: dict[str, dict] = {}
    wy_n: dict[int, dict[str, dict]] = {y: {} for y in all_wys}
    wy_s: dict[int, dict[str, dict]] = {y: {} for y in all_wys}
    npz_b: dict[str, np.ndarray] = {}

    def _rec(mname: str, q_arr: list[float], u_arr: list[float], w_arr: list[float], shock: bool = False, ag_ref: float = 0.03):
        ev = eval_basin(q_arr, qt, u_arr, w_arr, sc, q95, q99, valid_mask=vm)
        ev["ex15"] = None if ev["gated"] is None else (1.0 if ev["gated"] > 1.5 * ag_ref else 0.0)
        if shock:
            conf_s[mname] = ev
        else:
            conf_n[mname] = ev
        need_w = (mname in ("db_ocsc_max", "capped_exp_k20")) or mname.startswith("off_dual_")
        for y in all_wys:
            evy = eval_basin(q_arr, qt, u_arr, w_arr, sc, q95, q99, mask=wy_ms[y], valid_mask=vm, return_widths=need_w)
            evy["ex15"] = None if evy["gated"] is None else (1.0 if evy["gated"] > 1.5 * ag_ref else 0.0)
            if shock:
                wy_s[y][mname] = evy
            else:
                wy_n[y][mname] = evy
        return ev

    # Classic & 0-1 online baselines
    u_g = [max(0.0, (x + EPS_LOG) * exp_gscp - EPS_LOG) if (v and math.isfinite(x)) else float("nan") for x, v in zip(qt, vm)]
    eb = math.exp(q_bscp)
    u_b = [max(0.0, (x + EPS_LOG) * eb - EPS_LOG) if (v and math.isfinite(x)) else float("nan") for x, v in zip(qt, vm)]
    u_aci = run_aci_logspace(qo, qt, q_bscp, valid_mask=vm)
    u_dt = run_dtaci(qo, qt, cs, valid_mask=vm)
    u_ag = run_agaci(qo, qt, cs, sc, valid_mask=vm)
    u_c02 = [upper_bound_u(x, sb_th[0.02], sc) if (v and math.isfinite(x)) else float("nan") for x, v in zip(qt, vm)]
    u_c01 = [upper_bound_u(x, sb_th[0.01], sc) if (v and math.isfinite(x)) else float("nan") for x, v in zip(qt, vm)]
    u_rrc = run_rolling_rc_original(qo, qt, sc, th0, valid_mask=vm)
    u_rr = run_rolling_residual_recal(b["q_obs_cal"], b["q_tilde_cal"], qo, qt, sc, 0.02, valid_mask_cal=vc_mask, valid_mask=vm)

    main_ev["split_cp_global"] = eval_basin(qo, qt, u_g, wvb, sc, q95, q99, valid_mask=vm)
    main_ev["split_cp_basin"] = _rec("split_cp_basin", qo, u_b, wvb)
    main_ev["aci_01_log"] = eval_basin(qo, qt, u_aci, wvb, sc, q95, q99, valid_mask=vm)
    main_ev["dtaci_01"] = _rec("dtaci_01", qo, u_dt, wvb)
    main_ev["agaci_01"] = _rec("agaci_01", qo, u_ag, wvb)
    main_ev["offline_crc_002"] = eval_basin(qo, qt, u_c02, wvb, sc, q95, q99, valid_mask=vm)
    main_ev["offline_crc_001"] = eval_basin(qo, qt, u_c01, wvb, sc, q95, q99, valid_mask=vm)
    main_ev["rolling_rc_original"] = eval_basin(qo, qt, u_rrc, wvb, sc, q95, q99, valid_mask=vm)
    main_ev["rolling_residual_recal"] = eval_basin(qo, qt, u_rr, wvb, sc, q95, q99, valid_mask=vm)

    # SB-OCSC & PID sweeps
    for a in SB_ALPHAS:
        k = f"sb_ocsc_{a:.3f}"
        u = run_sb_ocsc(qo, qt, sc, sb_th[a], a, valid_mask=vm)
        main_ev[k] = _rec(k, qo, u, wvb)

    for a in PID_ALPHAS:
        k = f"pid_risk_{a:.3f}"
        u = run_pid_risk(qo, qt, sc, sb_th[a], a, valid_mask=vm)
        main_ev[k] = _rec(k, qo, u, wvb)

    # Gated-PID suite
    for gname, clamp_flag, a, use_loose in GPID_CONFIGS:
        t1_use = th1_loose if use_loose else th1
        u = run_gated_pid(qo, qt, wvb, sc, th0, t1_use, a, clamp_u_nonneg=clamp_flag, valid_mask=vm)
        if gname == "gpid_unclamped_0.015":
            if save_npz:
                npz_b[f"u_gpid_unclamped_0015_{bid}"] = np.asarray(u, dtype=np.float32)
            main_ev[gname] = _rec(gname, qo, u, wvb, shock=False)
        else:
            main_ev[gname] = eval_basin(qo, qt, u, wvb, sc, q95, q99, valid_mask=vm)
        sub_ev[f"{gname}_early"] = eval_basin(qo, qt, u, wvb, sc, q95, q99, mask=early_m, valid_mask=vm)
        sub_ev[f"{gname}_late"] = eval_basin(qo, qt, u, wvb, sc, q95, q99, mask=late_m, valid_mask=vm)
        us = run_gated_pid(q_shk, qt, wvb, sc, th0, t1_use, a, clamp_u_nonneg=clamp_flag, valid_mask=vm)
        if gname == "gpid_clamped_loose_0.020":
            if save_npz:
                npz_b[f"u_gpid_clamped_loose_0020_shk_{bid}"] = np.asarray(us, dtype=np.float32)
            sub_ev[f"{gname}_shock"] = _rec(gname, q_shk, us, wvb, shock=True)
        else:
            sub_ev[f"{gname}_shock"] = eval_basin(q_shk, qt, us, wvb, sc, q95, q99, valid_mask=vm)

    # Offline Dual-CRC sweep
    for ab, ag in OD_SWEEP:
        k = f"off_dual_{ab:.3f}_{ag:.3f}"
        t0 = max(0.0, sb_th[ab])
        t1_od = max(t0, calibrate_offline_crc(qo_g, qt_g, sc, ag)) if qo_g else t0
        u = run_offline_dual_crc(qt, wvb, sc, t0, t1_od, valid_mask=vm)
        if save_npz and k == "off_dual_0.020_0.030":
            npz_b[f"u_off_dual_0020_0030_{bid}"] = np.asarray(u, dtype=np.float32)
        main_ev[k] = _rec(k, qo, u, wvb, ag_ref=ag)
        if ab == 0.02 and ag == 0.03:
            sub_ev["off_dual_early"] = eval_basin(qo, qt, u, wvb, sc, q95, q99, mask=early_m, valid_mask=vm)
            sub_ev["off_dual_late"] = eval_basin(qo, qt, u, wvb, sc, q95, q99, mask=late_m, valid_mask=vm)
            sub_ev["off_dual_shock"] = eval_basin(q_shk, qt, u, wvb, sc, q95, q99, valid_mask=vm)

    # Dual-Budget variants + capped_exp_k20
    la_viol = 0
    layer_c_rec: dict[str, Any] = {}
    windup_b: dict[str, dict[str, float]] = {}
    ce_hit_n = 0.0
    ce_hit_s = 0.0
    gdom = 0.0

    for vname, coup, proj, gtype, env in VARIANTS_CFG:
        wv = wvb if gtype == "bin" else wvs
        lam_b1 = th0
        lam_g1 = th1 if coup != "add" else max(0.0, th1 - lam_b1)
        if env == "capped_exp_k20":
            lam_b1 = max(0.0, calibrate_offline_crc(qo_cal_v, qt_cal_v, sc, 0.02, kappa=100.0))
            lam_g1 = max(lam_b1, calibrate_offline_crc(qo_g, qt_g, sc, 0.03, kappa=100.0)) if qo_g else lam_b1

        want_tr = save_npz and (vname in SAVE_TRACE_VARIANTS)
        u, st = run_db_ocsc_basin(
            qo, qt, wv, sc, lam_b1, lam_g1, 0.02, 0.03,
            coupling=coup, projected=proj, envelope=env, valid_mask=vm, return_traces=want_tr,
        )
        if vname == "db_ocsc_max":
            if st["layer_a_uncond_identity_err"] >= 1e-12 or st["layer_a_gated_identity_err"] >= 1e-12:
                la_viol += 1
            gdom = st["gate_dominance_rate"]
            n_val_b = st["n_valid_days"]
            w_sum_b = sum(w for w, v in zip(wv, vm) if v)
            usl = (st["lam_b_final"] - st["lam_b_init"]) / (0.05 * n_val_b) if n_val_b > 0 else 0.0
            gsl = (st["lam_g_final"] - st["lam_g_init"]) / (0.10 * w_sum_b) if w_sum_b > 0 else 0.0
            rmax_b = max((max(0.0, qoi - qti) / sc for qoi, qti, v in zip(qo, qt, vm) if v), default=0.0)
            layer_c_rec = {
                "tier": b["tier"], "huc_02": b["huc_02"], "area_km2": b["area_km2"],
                "n_valid_days": n_val_b, "invalid_val_days": b["invalid_val_days"],
                "n_act_cal": n_act_cal, "w_sum_val": w_sum_b, "gate_dominance_rate": gdom,
                "r_max_empirical": rmax_b, "lam_b_init": st["lam_b_init"], "lam_b_final": st["lam_b_final"],
                "lam_g_init": st["lam_g_init"], "lam_g_final": st["lam_g_final"],
                "uncond_bound_rhs": 0.02 + usl, "uncond_slack": usl,
                "gated_bound_rhs": 0.03 + gsl, "gated_slack": gsl,
                "sum_rb": st["sum_rb"], "sum_rg": st["sum_rg"],
                "layer_a_max_err": max(st["layer_a_uncond_identity_err"], st["layer_a_gated_identity_err"]),
            }
        if want_tr:
            npz_b[f"u_{vname}_{bid}"] = np.asarray(u, dtype=np.float32)
            npz_b[f"lb_{vname}_{bid}"] = np.asarray(st["lam_b_trace"], dtype=np.float32)
            npz_b[f"lg_{vname}_{bid}"] = np.asarray(st["lam_g_trace"], dtype=np.float32)
            npz_b[f"rb_{vname}_{bid}"] = np.asarray(st["rb_trace"], dtype=np.float32)
            npz_b[f"rg_{vname}_{bid}"] = np.asarray(st["rg_trace"], dtype=np.float32)
        if vname == "capped_exp_k20":
            ce_hit_n = st["exp_cap_hit_rate"]
            if save_npz:
                npz_b[f"u_capped_exp_k20_{bid}"] = np.asarray(u, dtype=np.float32)

        if vname in ("db_ocsc_max", "capped_exp_k20"):
            main_ev[vname] = _rec(vname, qo, u, wv, shock=False)
        else:
            main_ev[vname] = eval_basin(qo, qt, u, wv, sc, q95, q99, valid_mask=vm)
        if vname == "db_ocsc_max":
            ev_d = main_ev[vname]
            layer_c_rec.update({
                "uncond_emp": ev_d["uncond"], "gated_emp": ev_d["gated"],
                "hf95": ev_d["hf95"], "hf95_untruncated": ev_d["hf95_untruncated"],
                "hf95_sat_freq": ev_d["hf95_sat_freq"], "hf95_tail_residual": ev_d["hf95_tail_residual"],
                "mean_w": ev_d["mean_w"], "p95_w": ev_d["p95_w"], "p99_w": ev_d["p99_w"], "max_w": ev_d["max_w"],
            })
        sub_ev[f"{vname}_early"] = eval_basin(qo, qt, u, wv, sc, q95, q99, mask=early_m, valid_mask=vm)
        sub_ev[f"{vname}_late"] = eval_basin(qo, qt, u, wv, sc, q95, q99, mask=late_m, valid_mask=vm)

        us, sts = run_db_ocsc_basin(
            q_shk, qt, wv, sc, lam_b1, lam_g1, 0.02, 0.03,
            coupling=coup, projected=proj, envelope=env, valid_mask=vm,
        )
        if vname == "db_ocsc_max" and (sts["layer_a_uncond_identity_err"] >= 1e-12 or sts["layer_a_gated_identity_err"] >= 1e-12):
            la_viol += 1
        if vname == "capped_exp_k20":
            ce_hit_s = sts["exp_cap_hit_rate"]
        if vname in ("db_ocsc_max", "capped_exp_k20"):
            sub_ev[f"{vname}_shock"] = _rec(vname, q_shk, us, wv, shock=True)
        else:
            sub_ev[f"{vname}_shock"] = eval_basin(q_shk, qt, us, wv, sc, q95, q99, valid_mask=vm)
        if vname != "capped_exp_k20":
            windup_b[vname] = {"lam_b_min": st["lam_b_min"], "lam_b_final": st["lam_b_final"], "neg_windup_frac": st["neg_windup_frac"]}

    # Fixed seasonal gate + 200-permutation equal-activation random seasonal gate
    wf = build_fixed_seasonal_gate(dt_cal_v, qo_cal_v, b["dates_val"], p_t)
    u_f, _ = run_db_ocsc_basin(qo, qt, wf, sc, th0, th1, 0.02, 0.03, valid_mask=vm)
    main_ev["fixed_seasonal_gate"] = eval_basin(qo, qt, u_f, wf, sc, q95, q99, valid_mask=vm)

    perm_hf95_b: list[float | None] = []
    for p_idx in range(200):
        wr = build_random_seasonal_gate(b["dates_val"], wvb, seed=1000 + p_idx)
        u_r, _ = run_db_ocsc_basin(qo, qt, wr, sc, th0, th1, 0.02, 0.03, valid_mask=vm)
        perm_hf95_b.append(eval_basin(qo, qt, u_r, wr, sc, q95, q99, valid_mask=vm)["hf95"])

    if save_npz:
        npz_b[f"qo_val_{bid}"] = np.asarray(qo, dtype=np.float32)
        npz_b[f"qt_val_{bid}"] = np.asarray(qt, dtype=np.float32)
        npz_b[f"w_bin_{bid}"] = np.asarray(wvb, dtype=np.uint8)
        npz_b[f"valid_val_{bid}"] = np.asarray(vm, dtype=np.uint8)
        npz_b[f"wy_val_{bid}"] = np.asarray(b["wy_val"], dtype=np.int16)

    return {
        "bid": bid,
        "tier": b["tier"],
        "huc_02": b["huc_02"],
        "zero_snow_guarded": bool(gi["thresholds"]["zero_snow_guarded"]),
        "n_act_cal": n_act_cal,
        "p_t": p_t,
        "unique_hf": (uq_hf, up_hf, um_hf, tot_hf),
        "layer_a_violations": la_viol,
        "gate_dominance_rate": gdom,
        "ce_hit_n": ce_hit_n,
        "ce_hit_s": ce_hit_s,
        "layer_c": layer_c_rec,
        "windup_b": windup_b,
        "main_ev": main_ev,
        "sub_ev": sub_ev,
        "conf_n": conf_n,
        "conf_s": conf_s,
        "wy_n": wy_n,
        "wy_s": wy_s,
        "perm_hf95_b": perm_hf95_b,
        "npz_b": npz_b,
    }


_WY_BOOT_CTX: dict[str, Any] = {}


def _init_wy_boot(ctx: dict[str, Any]) -> None:
    global _WY_BOOT_CTX
    _WY_BOOT_CTX = ctx


def _run_wy_boot_chunk(draws_with_idx: list[tuple[int, np.ndarray]]) -> list[tuple[int, dict[str, Any]]]:
    c = _WY_BOOT_CTX
    out = []
    for idx, yp in draws_with_idx:
        an = aggregate_wy_concatenated(c["wy_packed_n"], yp, c["tier_idx"], c["p95_n"], c["p99_n"])
        as_ = aggregate_wy_concatenated(c["wy_packed_s"], yp, c["tier_idx"], set(), c["p99_s"])
        out.append((idx, compute_all_21_components(an, as_, c["sb_keys"], c["pid_keys"], c["od_keys"])))
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev48-dry-run", action="store_true", help="Pre-authorization test on dev48 basins only.")
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    t_start = time.perf_counter()

    code_integrity = verify_frozen_code_integrity()

    manifest = json.loads(VAULT_MANIFEST.read_text(encoding="utf-8"))
    dev48_ids = sorted(
        str(b).zfill(8)
        for grp in manifest["development_48_basins_by_tier"].values()
        for b in grp
    )
    holdout623_ids = sorted(str(b).zfill(8) for b in manifest["sealed_confirmation_623_basins"])
    overlap_ids = sorted(set(dev48_ids) & set(holdout623_ids))
    if overlap_ids:
        raise RuntimeError(f"Leakage violation: dev48 overlaps holdout623 on {overlap_ids}")

    if args.dev48_dry_run:
        target_ids = dev48_ids
        results_dir = pathlib.Path(args.out_dir or "/tmp/exp002_dev48_dryrun")
    else:
        target_ids = holdout623_ids
        results_dir = EXP_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir = results_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    basins, dq_audit = load_basins_from_vault(target_ids)
    basin_ids = sorted(basins.keys())
    basin_tiers = {bid: basins[bid]["tier"] for bid in basin_ids}
    n_basins = len(basin_ids)
    tier_counts = {tr: sum(1 for b in basin_ids if basin_tiers[b] == tr) for tr in ("dry", "semi_arid", "humid", "snow")}
    all_wys = sorted({wy for b in basins.values() for wy in b["wy_val"]})

    # Global Split CP calibration threshold across valid calibration days
    all_cal_scores: list[float] = []
    for bid in basin_ids:
        b = basins[bid]
        for qo, qt, vc in zip(b["q_obs_cal"], b["q_tilde_cal"], b["valid_cal"]):
            if vc:
                all_cal_scores.append(math.log(qo + EPS_LOG) - math.log(qt + EPS_LOG))
    all_cal_scores.sort()
    exp_gscp = math.exp(empirical_quantile_sorted(all_cal_scores, 1.0 - ALPHA_01))

    # Parallel per-basin replay (100% independent basins -> bit-exact deterministic!)
    t_replay_start = time.perf_counter()
    n_workers = min(8, max(1, (os.cpu_count() or 2) - 1))
    save_npz = not args.dev48_dry_run
    tasks = [(bid, basins[bid], exp_gscp, all_wys, save_npz) for bid in basin_ids]
    per_basin_outputs: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(_process_one_basin, tasks, chunksize=max(1, len(tasks) // (n_workers * 4))):
            per_basin_outputs[res["bid"]] = res
    t_replay_end = time.perf_counter()

    # Assemble all aggregated tables in canonical sorted basin_ids order
    main_by_method: dict[str, dict[str, dict]] = defaultdict(dict)
    sub_by_method: dict[str, dict[str, dict]] = defaultdict(dict)
    conf_norm: dict[str, dict[str, dict]] = {}
    conf_shk: dict[str, dict[str, dict]] = {}
    conf_wy_norm: dict[int, dict[str, dict[str, dict]]] = {y: {} for y in all_wys}
    conf_wy_shk: dict[int, dict[str, dict[str, dict]]] = {y: {} for y in all_wys}
    layer_c_records: dict[str, dict[str, Any]] = {}
    shared_npz: dict[str, Any] = {}

    zero_snow_cnt = small_n_act_cnt = p_t_lt_23_cnt = layer_a_violations = 0
    unique_q_hf = unique_p_hf = unique_m_hf = total_hf = 0
    p_t_vals, gate_dom_rates, ce_hits_n, ce_hits_s = [], [], [], []
    perm_cols: list[list[float]] = [[] for _ in range(200)]

    windup_min_lb = {v[0]: 0.0 for v in VARIANTS_CFG if v[0] != "capped_exp_k20"}
    windup_dry_fin: dict[str, list[float]] = {v[0]: [] for v in VARIANTS_CFG if v[0] != "capped_exp_k20"}
    windup_wf: dict[str, list[float]] = {v[0]: [] for v in VARIANTS_CFG if v[0] != "capped_exp_k20"}

    for bid in basin_ids:
        r = per_basin_outputs[bid]
        if r["zero_snow_guarded"]:
            zero_snow_cnt += 1
        if r["n_act_cal"] < 34:
            small_n_act_cnt += 1
        p_t_vals.append(r["p_t"])
        if r["p_t"] < (2.0 / 3.0):
            p_t_lt_23_cnt += 1
        uq, up, um, thf = r["unique_hf"]
        unique_q_hf += uq
        unique_p_hf += up
        unique_m_hf += um
        total_hf += thf
        layer_a_violations += r["layer_a_violations"]
        gate_dom_rates.append(r["gate_dominance_rate"])
        ce_hits_n.append(r["ce_hit_n"])
        ce_hits_s.append(r["ce_hit_s"])
        layer_c_records[bid] = r["layer_c"]

        for vn, wd in r["windup_b"].items():
            if wd["lam_b_min"] < windup_min_lb[vn]:
                windup_min_lb[vn] = wd["lam_b_min"]
            if r["tier"] == "dry":
                windup_dry_fin[vn].append(wd["lam_b_final"])
            windup_wf[vn].append(wd["neg_windup_frac"])

        for m, ev in r["main_ev"].items():
            main_by_method[m][bid] = ev
        for m, ev in r["sub_ev"].items():
            sub_by_method[m][bid] = ev
        conf_norm[bid] = r["conf_n"]
        conf_shk[bid] = r["conf_s"]
        for y in all_wys:
            conf_wy_norm[y][bid] = r["wy_n"][y]
            conf_wy_shk[y][bid] = r["wy_s"][y]
        for p_idx, pv in enumerate(r["perm_hf95_b"]):
            if pv is not None:
                perm_cols[p_idx].append(pv)
        if save_npz:
            shared_npz.update(r["npz_b"])

    od_ag_map = {f"off_dual_{ab:.3f}_{ag:.3f}": ag for ab, ag in OD_SWEEP}
    main_table = {
        m: summarize_basins(pb, basin_tiers, od_ag_map.get(m, 0.03), legacy_zero_fill_submetrics=False)
        for m, pb in main_by_method.items()
    }
    subperiod_and_shock = {
        m: summarize_basins(pb, basin_tiers, 0.03, legacy_zero_fill_submetrics=False)
        for m, pb in sub_by_method.items()
    }
    windup_stats = {
        vn: {
            "min_lam_b": windup_min_lb[vn],
            "dry_mean_lam_b_final": mean_list(windup_dry_fin[vn]),
            "mean_neg_windup_frac": mean_list(windup_wf[vn]),
            "max_theoretical_lockout_days": math.ceil(abs(windup_min_lb[vn]) / (0.05 * 0.98)) if windup_min_lb[vn] < 0.0 else 0,
        }
        for vn in windup_min_lb
    }
    perm_hf95s = [mean_list(col) for col in perm_cols]

    # Official Confirmatory Inference (H1-H6): B=1000 HUC-02 cluster + exact concatenated WY block bootstrap
    sb_keys = [f"sb_ocsc_{a:.3f}" for a in SB_ALPHAS]
    pid_keys = [f"pid_risk_{a:.3f}" for a in PID_ALPHAS]
    od_keys = [(f"off_dual_{ab:.3f}_{ag:.3f}", ag) for ab, ag in OD_SWEEP]

    basin_recs_norm = [{"basin_id": bid, "tier": basins[bid]["tier"], "huc02": basins[bid]["huc_02"], "methods": conf_norm[bid]} for bid in basin_ids]
    basin_recs_shk = [{"basin_id": bid, "tier": basins[bid]["tier"], "huc02": basins[bid]["huc_02"], "methods": conf_shk[bid]} for bid in basin_ids]
    wy_recs_norm = {
        y: [{"basin_id": bid, "tier": basins[bid]["tier"], "huc02": basins[bid]["huc_02"], "methods": conf_wy_norm[y][bid]} for bid in basin_ids]
        for y in all_wys
    }
    wy_recs_shk = {
        y: [{"basin_id": bid, "tier": basins[bid]["tier"], "huc02": basins[bid]["huc_02"], "methods": conf_wy_shk[y][bid]} for bid in basin_ids]
        for y in all_wys
    }

    agg_norm_obs = _agg_subset_from_basin_records(basin_recs_norm)
    agg_shk_obs = _agg_subset_from_basin_records(basin_recs_shk)
    obs_21 = compute_all_21_components(agg_norm_obs, agg_shk_obs, sb_keys, pid_keys, od_keys)

    rng_boot = np.random.Generator(np.random.PCG64(42))
    huc_groups: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(basin_recs_norm):
        huc_groups[r["huc02"]].append(i)
    huc_ids = sorted(huc_groups.keys())

    methods_norm_list = list(conf_norm[basin_ids[0]].keys())
    methods_shk_list = list(conf_shk[basin_ids[0]].keys())
    tiers_arr = [basins[b]["tier"] for b in basin_ids]
    tier_idx = {tr: [i for i, t in enumerate(tiers_arr) if t == tr] for tr in ("dry", "semi_arid", "humid", "snow")}

    def _pack_huc_mat(recs: list[dict], mlist: list[str]) -> dict[str, dict[str, np.ndarray]]:
        out = {}
        for m in mlist:
            d = {}
            for k in ("hf95", "hf95_untruncated", "mean_w", "p95_w", "p99_w", "max_w", "ex15"):
                d[k] = np.array([np.nan if r["methods"][m].get(k) is None else float(r["methods"][m][k]) for r in recs], dtype=float)
            d["log1p_zh"] = np.where(np.isfinite(d["hf95_untruncated"]), np.log1p(np.maximum(0.0, d["hf95_untruncated"])), np.nan)
            out[m] = d
        return out

    huc_mat_n = _pack_huc_mat(basin_recs_norm, methods_norm_list)
    huc_mat_s = _pack_huc_mat(basin_recs_shk, methods_shk_list)
    tier_codes = np.array([("dry", "semi_arid", "humid", "snow").index(t) for t in tiers_arr], dtype=np.int32)

    def _agg_huc_vec(idxs: np.ndarray, mat: dict[str, dict[str, np.ndarray]], mlist: list[str]) -> dict[str, dict[str, Any]]:
        tc = tier_codes[idxs]
        t_masks = [tc == c for c in range(4)]
        out = {}
        for m in mlist:
            dm = mat[m]
            hf = dm["hf95"][idxs]
            zh = dm["hf95_untruncated"][idxs]
            lzh = dm["log1p_zh"][idxs]
            mw = dm["mean_w"][idxs]
            p95 = dm["p95_w"][idxs]
            p99 = dm["p99_w"][idxs]
            mx = dm["max_w"][idxs]
            ex = dm["ex15"][idxs]
            tv = []
            for tm in t_masks:
                if np.any(tm):
                    sub = hf[tm]
                    fin = sub[np.isfinite(sub)]
                    if fin.size > 0:
                        tv.append(float(np.mean(fin)))
            if not tv:
                tv = [float("nan")]
            out[m] = {
                "hf95": float(np.nanmean(hf)),
                "hf95_untruncated": float(np.nanmean(zh)),
                "hf95_log1p_z": float(np.nanmean(lzh)),
                "mean_w": float(np.nanmean(mw)),
                "p95_w_p95": float(np.nanquantile(p95, 0.95)),
                "p99_w_p95": float(np.nanquantile(p99, 0.95)),
                "single_day_max_w": float(np.nanmax(mx)),
                "gated_exceed_1p5x_frac": float(np.nanmean(ex)),
                "tier_hf95_range": float(max(tv) - min(tv)),
                "worst_tier_R_max": float(max(tv)),
            }
        return out

    boot_huc_res = []
    for _ in range(1000):
        chosen_hucs = rng_boot.integers(0, len(huc_ids), size=len(huc_ids))
        idxs = np.array([i for h in chosen_hucs for i in huc_groups[huc_ids[int(h)]]], dtype=int)
        an = _agg_huc_vec(idxs, huc_mat_n, methods_norm_list)
        as_ = _agg_huc_vec(idxs, huc_mat_s, methods_shk_list)
        boot_huc_res.append(compute_all_21_components(an, as_, sb_keys, pid_keys, od_keys))

    alpha_gate_map = {k: ag for k, ag in od_keys}
    p95_methods_n = {"db_ocsc_max"} | {k for k, _ in od_keys}
    p99_methods_n = {"db_ocsc_max", "capped_exp_k20"}
    p99_methods_s = {"db_ocsc_max", "capped_exp_k20"}
    wy_packed_n = pack_wy_sufficient_stats(
        wy_recs_norm, all_wys, alpha_gate_map=alpha_gate_map,
        build_p95_methods=p95_methods_n, build_p99_methods=p99_methods_n,
    )
    wy_packed_s = pack_wy_sufficient_stats(
        wy_recs_shk, all_wys, alpha_gate_map=alpha_gate_map,
        build_p95_methods=set(), build_p99_methods=p99_methods_s,
    )

    y_all_idx = np.arange(len(all_wys), dtype=int)
    wy_full_n = aggregate_wy_concatenated(wy_packed_n, y_all_idx, tier_idx, p95_methods_n, p99_methods_n)
    wy_full_s = aggregate_wy_concatenated(wy_packed_s, y_all_idx, tier_idx, set(), p99_methods_s)
    wy_concat_parity_max_err = 0.0
    for m_chk in methods_norm_list:
        keys_chk = ["hf95", "hf95_untruncated", "hf95_log1p_z", "mean_w", "single_day_max_w", "gated_exceed_1p5x_frac", "tier_hf95_range", "worst_tier_R_max"]
        if m_chk in p95_methods_n:
            keys_chk.append("p95_w_p95")
        if m_chk in p99_methods_n:
            keys_chk.append("p99_w_p95")
        for kk in keys_chk:
            wy_concat_parity_max_err = max(wy_concat_parity_max_err, abs(wy_full_n[m_chk][kk] - agg_norm_obs[m_chk][kk]))
    for m_chk in methods_shk_list:
        keys_chk = ["hf95", "hf95_untruncated", "hf95_log1p_z", "mean_w", "single_day_max_w", "gated_exceed_1p5x_frac"]
        if m_chk in p99_methods_s:
            keys_chk.append("p99_w_p95")
        for kk in keys_chk:
            wy_concat_parity_max_err = max(wy_concat_parity_max_err, abs(wy_full_s[m_chk][kk] - agg_shk_obs[m_chk][kk]))

    # Pre-draw exact PCG64(42) WY draws in identical sequential order, then evaluate in parallel!
    wy_draws = [(i, rng_boot.integers(0, len(all_wys), size=len(all_wys))) for i in range(1000)]
    wy_chunks = [wy_draws[i::n_workers] for i in range(n_workers)]
    wy_ctx = {
        "wy_packed_n": wy_packed_n,
        "wy_packed_s": wy_packed_s,
        "tier_idx": tier_idx,
        "p95_n": p95_methods_n,
        "p99_n": p99_methods_n,
        "p99_s": p99_methods_s,
        "sb_keys": sb_keys,
        "pid_keys": pid_keys,
        "od_keys": od_keys,
    }
    boot_wy_map: dict[int, dict[str, Any]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, initializer=_init_wy_boot, initargs=(wy_ctx,)) as ex:
        for res_chunk in ex.map(_run_wy_boot_chunk, wy_chunks):
            for idx_b, val_b in res_chunk:
                boot_wy_map[idx_b] = val_b
    boot_wy_res = [boot_wy_map[i] for i in range(1000)]

    verdicts = evaluate_confirmation_families(obs_21, boot_huc_res, boot_wy_res, alpha_fwer_one=ALPHA_DIM_CONSERVATIVE)
    valid_states = {"Full Statistical Support", "Gray Zone", "Inestimable", "Unsupported"}
    all_six_adjudicated = int(all(verdicts[fk]["verdict"] in valid_states for fk in ("H1", "H2", "H3", "H4", "H5", "H6")))

    if save_npz:
        shared_npz["basin_ids"] = np.asarray(basin_ids)
        np.savez_compressed(artifacts_dir / "exp002_shared_trajectories.npz", **shared_npz)

    # Deterministic mechanism self-check receipts
    q_hat_ab1 = [1.0] * 800 + [2.0] * 5
    q_obs_ab1 = [0.0] * 800 + [18.0] * 5
    w_ab1 = [0.0] * 805
    u_on_ab1, _ = run_db_ocsc_basin(q_obs_ab1, q_hat_ab1, w_ab1, 10.0, 0.20, 0.80, coupling="max_eq3", projected=True)
    u_off_ab1, _ = run_db_ocsc_basin(q_obs_ab1, q_hat_ab1, w_ab1, 10.0, 0.20, 0.80, coupling="max_eq3", projected=False)
    y1_on, y1_off = u_on_ab1[800:805], u_off_ab1[800:805]
    thetas_m2 = [1.5, 2.0, 2.5]
    y2_on = [upper_bound_u(6.0, th, 10.0, kappa=1.0) for th in thetas_m2]
    y2_off = [capped_exp_k20_u(6.0, th, 10.0) for th in thetas_m2]

    verdicts_doc = {
        "experiment_id": "exp002_blind623_main_confirmation",
        "dry_run_dev48": bool(args.dev48_dry_run),
        "n_basins": n_basins,
        "n_huc02_clusters": len(huc_ids),
        "n_water_years": len(all_wys),
        "bootstrap_B": 1000,
        "bootstrap_seed": 42,
        "nominal_alpha_fwer_one": ALPHA_FWER_ONE,
        "per_dimension_reject_alpha": ALPHA_DIM_CONSERVATIVE,
        "wy_concat_full_period_parity_max_err": float(wy_concat_parity_max_err),
        "family_verdicts_summary": {fk: verdicts[fk]["verdict"] for fk in ("H1", "H2", "H3", "H4", "H5", "H6")},
        "observed_matching_details": {
            "H1": obs_21["H1"].get("match_info"),
            "H2": obs_21["H2"].get("match_info"),
            "H4": obs_21["H4"].get("match_info"),
        },
        "families": verdicts,
    }
    (results_dir / "confirmatory_verdicts.json").write_text(json.dumps(verdicts_doc, indent=2), encoding="utf-8")

    methods_doc = {
        "experiment_id": "exp002_blind623_main_confirmation",
        "dry_run_dev48": bool(args.dev48_dry_run),
        "n_basins": n_basins,
        "tier_counts": tier_counts,
        "main_table": main_table,
        "subperiod_and_shock": subperiod_and_shock,
        "windup_stats": windup_stats,
        "random_seasonal_gate_200perm": {
            "mean_hf95": float(mean_list(perm_hf95s)),
            "median_hf95": float(quantile_unsorted(perm_hf95s, 0.50)),
            "iqr_hf95": [float(quantile_unsorted(perm_hf95s, 0.25)), float(quantile_unsorted(perm_hf95s, 0.75))],
            "min_hf95": float(min(perm_hf95s)),
            "max_hf95": float(max(perm_hf95s)),
        },
    }
    (results_dir / "main_methods_table.json").write_text(json.dumps(methods_doc, indent=2), encoding="utf-8")

    uncond_slacks = [r["uncond_slack"] for r in layer_c_records.values()]
    gated_slacks = [r["gated_slack"] for r in layer_c_records.values()]
    rmax_vals = [r["r_max_empirical"] for r in layer_c_records.values()]
    layer_c_summary = {
        "n_basins": n_basins,
        "uncond_slack_mean": float(mean_list(uncond_slacks)),
        "uncond_slack_p95": float(quantile_unsorted(uncond_slacks, 0.95)),
        "uncond_slack_max": float(max(uncond_slacks)),
        "gated_slack_mean": float(mean_list(gated_slacks)),
        "gated_slack_p95": float(quantile_unsorted(gated_slacks, 0.95)),
        "gated_slack_max": float(max(gated_slacks)),
        "r_max_median": float(quantile_unsorted(rmax_vals, 0.50)),
        "r_max_p95": float(quantile_unsorted(rmax_vals, 0.95)),
        "r_max_max": float(max(rmax_vals)),
        "gate_dominance_rate_mean": float(mean_list(gate_dom_rates)),
        "gate_dominance_rate_median": float(quantile_unsorted(gate_dom_rates, 0.50)),
    }
    basin_doc = {
        "experiment_id": "exp002_blind623_main_confirmation",
        "n_basins": n_basins,
        "layer_c_summary": layer_c_summary,
        "basins": layer_c_records,
    }
    (results_dir / "basin_level_summaries.json").write_text(json.dumps(basin_doc, indent=2), encoding="utf-8")

    dbm = main_table["db_ocsc_max"]
    wall_s = time.perf_counter() - t_start
    metrics = {
        "experiment_id": "exp002_blind623_main_confirmation",
                "dry_run_dev48": bool(args.dev48_dry_run),
        "n_confirmation_basins_evaluated": int(n_basins),
        "dev48_vs_holdout623_overlap": int(len(overlap_ids)),
        "layer_a_identity_violations": int(layer_a_violations),
        "wy_concat_full_period_parity_max_err": float(wy_concat_parity_max_err),
        "all_six_families_adjudicated": int(all_six_adjudicated),
        "self_check_all_passed": int(code_integrity["verified"] and (layer_a_violations == 0) and (len(overlap_ids) == 0) and (wy_concat_parity_max_err <= 1e-12) and (all_six_adjudicated == 1)),
        "dbm_hf95_nominal": float(dbm["hf95"]),
        "dbm_hf95_untruncated_nominal": float(dbm["hf95_untruncated"]),
        "dbm_hf95_sat_freq_nominal": float(dbm["hf95_sat_freq"]),
        "dbm_hf95_tail_residual_nominal": float(dbm["hf95_tail_residual"]),
        "dbm_mean_w_nominal": float(dbm["mean_w"]),
        "dbm_p95_w_p95_nominal": float(dbm["p95_w_p95"]),
        "dbm_p99_w_p95_nominal": float(dbm["p99_w_p95"]),
        "dbm_single_day_max_w_nominal": float(dbm["single_day_max_w"]),
        "dbm_tier_hf95_range_nominal": float(dbm["tier_hf95_range"]),
        "dbm_worst_tier_R_max_nominal": float(dbm["worst_tier_R_max"]),
        "dbm_hf95_shock": float(subperiod_and_shock["db_ocsc_max_shock"]["hf95"]),
        "dbm_hf95_untruncated_shock": float(subperiod_and_shock["db_ocsc_max_shock"]["hf95_untruncated"]),
        "capped_exp_k20_cap_hit_rate_nominal": float(mean_list(ce_hits_n)),
        "capped_exp_k20_cap_hit_rate_shock": float(mean_list(ce_hits_s)),
        "family_verdicts_summary": {fk: verdicts[fk]["verdict"] for fk in ("H1", "H2", "H3", "H4", "H5", "H6")},
        "tier_counts": tier_counts,
        "n_huc02_clusters": len(huc_ids),
        "n_water_years": len(all_wys),
        "layer_c_summary": layer_c_summary,
        "gate_and_forcing_audit": {
            "zero_snow_guarded_basins": zero_snow_cnt,
            "zero_snow_guarded_frac": float(zero_snow_cnt / n_basins),
            "daymet_swe_nonzero_basins": dq_audit["daymet_swe_nonzero_basins"],
            "daymet_swe_max_mm": dq_audit["daymet_swe_max_mm"],
            "small_n_act_lt34_basins": small_n_act_cnt,
            "small_n_act_lt34_frac": float(small_n_act_cnt / n_basins),
            "p_t_lt_2_3_frac": float(p_t_lt_23_cnt / n_basins),
            "p_t_mean": float(mean_list(p_t_vals)),
            "p_t_min": float(min(p_t_vals)),
            "p_t_max": float(max(p_t_vals)),
            "unique_hf95_capture_frac_q": float(unique_q_hf / max(total_hf, 1)),
            "unique_hf95_capture_frac_p": float(unique_p_hf / max(total_hf, 1)),
            "unique_hf95_capture_frac_m": float(unique_m_hf / max(total_hf, 1)),
        },
        "data_quality_audit": dq_audit,
        "frozen_code_integrity": code_integrity,
        "replay_wall_seconds": float(t_replay_end - t_replay_start),
        "wall_time_seconds": float(wall_s),
        "_meta": {
            "mechanism_self_check": {
                "M1_dual_budget_ocsc_projection": {
                    "y_on": y1_on,
                    "y_off": y1_off,
                    "sup_norm_diff": max(abs(a - b) for a, b in zip(y1_on, y1_off)),
                    "toggle": "projected=True vs False on zero-flow Phase A+B1 (t=800..804)",
                },
                "M2_piecewise_log_linear_envelope": {
                    "y_on": y2_on,
                    "y_off": y2_off,
                    "sup_norm_diff": max(abs(a - b) for a, b in zip(y2_on, y2_off)),
                    "toggle": "piecewise_k1 vs capped_exp_k20 at theta in {1.5, 2.0, 2.5}, Q_tilde=6.0, S=10.0",
                },
            }
        },
    }
    (results_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({
        "n_confirmation_basins_evaluated": metrics["n_confirmation_basins_evaluated"],
        "layer_a_identity_violations": metrics["layer_a_identity_violations"],
        "wy_concat_full_period_parity_max_err": metrics["wy_concat_full_period_parity_max_err"],
        "dbm_hf95_nominal": round(metrics["dbm_hf95_nominal"], 6),
        "dbm_mean_w_nominal": round(metrics["dbm_mean_w_nominal"], 6),
        "family_verdicts_summary": metrics["family_verdicts_summary"],
        "daymet_swe_nonzero_basins": dq_audit["daymet_swe_nonzero_basins"],
        "replay_wall_seconds": round(metrics["replay_wall_seconds"], 2),
        "wall_time_seconds": round(wall_s, 2),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
