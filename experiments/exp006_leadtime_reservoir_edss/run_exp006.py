#!/usr/bin/env python3
"""exp006_leadtime_reservoir_edss:
Multi-Day Deterministic Lead-Time Inflow Bounds and Coupled ResOpsUS Reservoir Operations.

Coupled multi-day deterministic inflow bounds and ResOpsUS multipurpose reservoir evaluation:
  1. Zero byte drift across all 7 frozen `calibration_token.json` files and frozen
     `paper/data/metrics.json` (SHA-256 `3ce0e9f8...`), with zero hyperparameter retuning
     (`alpha_b=0.02, alpha_g=0.03, eta_b=0.05, eta_g=0.10, kappa=1.0, B=1.0, c0=0.05 mm d-1`).
  2. Real operator-reported daily reservoir inflows, storage, and releases from ResOpsUS v2
     (Steyaert et al., 2022, DOI: 10.5281/zenodo.6612040) paired within <= 75 km of headwater
     CAMELS-US gauges and screened for watershed hydrological coupling (excluding navigation
     locks and mainstem continental inter-reservoir cascade mega-dams): N = 50 deduplicated
     headwater/tributary multipurpose reservoirs spanning Arid, Semi-Arid, Humid, and
     Snow-Dominated regimes across 7 HUC-02 regions (plus N = 39 <= 50 km proximity subset).
  3. Dimensionally homogeneous specific-runoff normalization (`mm d-1` via pre-evaluation
     WY1981-2000 effective contributing drainage area `A_eff_km2`, converted back to `Mm3 d-1`
     via `specific_discharge_to_mm3_d`) and strictly causal single-point deterministic
     multi-horizon inflow forecasters `q_tilde_{tau|tau-ell}` for `ell in {1, 2, 3, 4, 5}` days
     trained ONLY on pre-calibration decade WY1981-1990 (zero ensembles, zero NOAA HEFS/NWM).
  4. Production `OnlineShortfallController` (v1.1.0, `delay_days = ell`) and 8 delayed-feedback
     baselines calibrated strictly on WY1991-2000 and evaluated zero-touch on WY2001-2014
     (5,113 days), coupled directly into `simulate_reservoir_edss` across `L in {1, 3, 5}` days.
"""
from __future__ import annotations

import argparse
import bisect
from collections import Counter, defaultdict
import csv
import datetime as dt
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import time
from typing import Any
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines.runners import (
    empirical_quantile_sorted,
    run_dtaci,
    run_gated_pid,
    run_pid_risk,
    run_sb_ocsc,
)
from src.evaluation.metrics import eval_basin
from src.ocsc import (
    ALPHA_01,
    C0_SCALE,
    EPS_LOG,
    OnlineShortfallController,
    ReservoirSpec,
    build_hydro_gates,
    calibrate_offline_crc,
    compute_causal_proxies,
    simulate_reservoir_edss,
    specific_discharge_to_mm3_d,
    upper_bound_u,
)

EXP_DIR = Path(__file__).resolve().parent
CAL_TOKEN_PATH = ROOT / "experiments/exp001_theory_and_dev48_freeze/results/calibration_token.json"
FROZEN_METRICS_PATH = ROOT / "paper/data/metrics.json"
FROZEN_METRICS_SHA256 = "3ce0e9f8449a293297157428ae958b188a1e9c47d3ae53b1ef2843bf3109bc00"
RESOPS_ZIP_PATH = ROOT / ".cache/resopsus_v2/ResOpsUS_2.zip"
RESOPS_EXPECTED_MD5 = "d0684cbacf6196c246c73b858ab5b752"
CAMELS_DIR = ROOT / "data/external/camels_us"
CAMELS_ZIP_PATH = CAMELS_DIR / "basin_timeseries_v1p2_metForcing_obsFlow.zip"

TIERS = ("dry", "semi_arid", "humid", "snow")
ALL_LEADS = (1, 2, 3, 4, 5)
REPORT_HORIZONS = (1, 3, 5)
CMS_TO_MM3_D = 0.0864
CFS_TO_MM3_D = 0.028316846592 * 0.0864

METHODS_ORDER = (
    "raw_forecast",
    "db_ocsc_max",
    "sb_ocsc_0.020",
    "sb_ocsc_0.015",
    "pid_risk_0.020",
    "gpid_unclamped_0.015",
    "p6_eq3_unproj",
    "off_dual_0.020_0.030",
    "dtaci_01",
)


def _hash_file(path: Path, algo: str = "sha256") -> str:
    h = hashlib.new(algo)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_integrity() -> dict[str, Any]:
    tok = json.loads(CAL_TOKEN_PATH.read_text(encoding="utf-8"))
    drifted = []
    checked = {}
    for rel, expected in (tok.get("pipeline_files") or {}).items():
        actual = _hash_file(ROOT / rel, "sha256")
        checked[rel] = actual
        if actual != expected:
            drifted.append({"file": rel, "expected": expected, "actual": actual})
    if drifted:
        raise RuntimeError(f"Frozen code drift detected: {drifted}")

    metrics_sha = _hash_file(FROZEN_METRICS_PATH, "sha256")
    if metrics_sha != FROZEN_METRICS_SHA256:
        raise RuntimeError(f"Frozen metrics.json drifted: {metrics_sha} != {FROZEN_METRICS_SHA256}")

    resops_md5 = _hash_file(RESOPS_ZIP_PATH, "md5")
    if resops_md5 != RESOPS_EXPECTED_MD5:
        raise RuntimeError(f"ResOpsUS v2 zip MD5 mismatch: {resops_md5} != {RESOPS_EXPECTED_MD5}")

    return {
        "frozen_pipeline_files_verified": len(checked),
        "frozen_metrics_json_sha256": metrics_sha,
        "resopsus_v2_zip_md5": resops_md5,
        "verified": True,
    }


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r_earth = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r_earth * math.asin(math.sqrt(a))


def _build_calendar(start_iso: str, end_iso: str) -> list[str]:
    cur = dt.date.fromisoformat(start_iso)
    end = dt.date.fromisoformat(end_iso)
    out: list[str] = []
    while cur <= end:
        out.append(cur.isoformat())
        cur += dt.timedelta(days=1)
    return out


def load_camels_catalog() -> dict[str, dict[str, Any]]:
    gauges: dict[str, dict[str, Any]] = {}
    with (CAMELS_DIR / "camels_topo.txt").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter=";"):
            gid = r["gauge_id"].strip().zfill(8)
            gauges[gid] = {
                "gauge_id": gid,
                "lat": float(r["gauge_lat"]),
                "lon": float(r["gauge_lon"]),
                "area_km2": float(r["area_gages2"]),
                "elev_m": float(r["elev_mean"]),
            }
    with (CAMELS_DIR / "camels_name.txt").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter=";"):
            gid = r["gauge_id"].strip().zfill(8)
            if gid in gauges:
                gauges[gid]["huc_02"] = r["huc_02"].strip().zfill(2)
                gauges[gid]["gauge_name"] = r["gauge_name"].strip()
    with (CAMELS_DIR / "camels_clim.txt").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter=";"):
            gid = r["gauge_id"].strip().zfill(8)
            if gid in gauges:
                ar = float(r["aridity"])
                fs = float(r["frac_snow"])
                tier = "snow" if fs >= 0.4 else ("dry" if ar >= 1.5 else ("semi_arid" if ar >= 1.0 else "humid"))
                gauges[gid]["aridity"] = ar
                gauges[gid]["frac_snow"] = fs
                gauges[gid]["tier"] = tier
    return gauges


def load_camels_daily_forcings_and_flow(
    target_gauges: set[str],
    cal_dates: list[str],
) -> dict[str, dict[str, np.ndarray]]:
    date_to_idx = {d: i for i, d in enumerate(cal_dates)}
    n_days = len(cal_dates)
    out: dict[str, dict[str, np.ndarray]] = {
        gid: {
            "prcp": np.zeros(n_days, dtype=np.float64),
            "tmax": np.zeros(n_days, dtype=np.float64),
            "swe": np.zeros(n_days, dtype=np.float64),
            "q_mm3_d": np.full(n_days, np.nan, dtype=np.float64),
        }
        for gid in target_gauges
    }
    with zipfile.ZipFile(CAMELS_ZIP_PATH, "r") as zf:
        for name in zf.namelist():
            if "basin_mean_forcing/daymet/" in name and name.endswith("_lump_cida_forcing_leap.txt"):
                gid = Path(name).name.split("_")[0].zfill(8)
                if gid not in out:
                    continue
                arr_p = out[gid]["prcp"]
                arr_t = out[gid]["tmax"]
                arr_s = out[gid]["swe"]
                for ln in zf.read(name).decode("utf-8", errors="replace").splitlines()[4:]:
                    p = ln.split()
                    if len(p) >= 9:
                        ds = f"{int(p[0]):04d}-{int(p[1]):02d}-{int(p[2]):02d}"
                        idx = date_to_idx.get(ds)
                        if idx is not None:
                            arr_p[idx] = max(0.0, float(p[5]))
                            arr_s[idx] = max(0.0, float(p[7]))
                            arr_t[idx] = float(p[8])
            elif "usgs_streamflow/" in name and name.endswith("_streamflow_qc.txt"):
                gid = Path(name).name.split("_")[0].zfill(8)
                if gid not in out:
                    continue
                arr_q = out[gid]["q_mm3_d"]
                for ln in zf.read(name).decode("utf-8", errors="replace").splitlines():
                    p = ln.split()
                    if len(p) >= 5:
                        ds = f"{int(p[1]):04d}-{int(p[2]):02d}-{int(p[3]):02d}"
                        idx = date_to_idx.get(ds)
                        if idx is not None:
                            qv = float(p[4])
                            if math.isfinite(qv) and qv >= 0.0:
                                arr_q[idx] = qv * CFS_TO_MM3_D

    for gid, d in out.items():
        p3, m3 = compute_causal_proxies(
            d["prcp"].tolist(),
            d["tmax"].tolist(),
            d["swe"].tolist(),
        )
        d["p3d"] = np.asarray(p3, dtype=np.float64)
        d["m3d"] = np.asarray(m3, dtype=np.float64)
        q = d["q_mm3_d"]
        last_q = 0.0
        for i in range(n_days):
            if math.isfinite(q[i]) and q[i] >= 0.0:
                last_q = float(q[i])
            else:
                q[i] = last_q
    return out


def screen_and_load_resopsus_dams(
    gauges: dict[str, dict[str, Any]],
    cal_dates: list[str],
    *,
    max_dist_km: float = 75.0,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    date_to_idx = {d: i for i, d in enumerate(cal_dates)}
    n_days = len(cal_dates)
    i_pre0, i_pre1 = date_to_idx["1980-10-01"], date_to_idx["1990-09-30"] + 1
    i_cal0, i_cal1 = date_to_idx["1990-10-01"], date_to_idx["2000-09-30"] + 1
    i_ev0, i_ev1 = date_to_idx["2000-10-01"], date_to_idx["2014-09-30"] + 1

    screening_audit: dict[str, Any] = {
        "total_resopsus_dams": 0,
        "s_i_o_flagged_dams": 0,
        "inconsistencies_excluded": 0,
        "within_75km_completeness_qualified": 0,
        "duplicate_timeseries_excluded": [],
        "navigation_or_mainstem_cascade_excluded": [],
        "selected_headwater_reservoirs": 0,
    }

    raw_candidates: list[dict[str, Any]] = []
    with zipfile.ZipFile(RESOPS_ZIP_PATH, "r") as zf:
        attrs: dict[str, dict[str, Any]] = {}
        raw_attr = zf.read("ResOpsUS/attributes/reservoir_attributes.csv").decode("utf-8-sig", errors="replace")
        for r in csv.DictReader(io.StringIO(raw_attr)):
            screening_audit["total_resopsus_dams"] += 1
            did = r["DAM_ID"].strip()
            incons = r.get("INCONSISTENCIES_NOTED", "").strip()
            if incons not in ("", "NA"):
                screening_audit["inconsistencies_excluded"] += 1
                continue
            try:
                attrs[did] = {
                    "dam_id": did,
                    "dam_name": r["DAM_NAME"].strip(),
                    "state": r["STATE"].strip(),
                    "agency": r["AGENCY_CODE"].strip(),
                    "lon": float(r["LONG"]),
                    "lat": float(r["LAT"]),
                }
            except ValueError:
                continue

        raw_inv = zf.read("ResOpsUS/attributes/time_series_inventory.csv").decode("utf-8-sig", errors="replace")
        for r in csv.DictReader(io.StringIO(raw_inv)):
            did = r["DAM_ID"].strip()
            if did not in attrs:
                continue
            if not (r["STORAGE"] == "1" and r["INFLOW"] == "1" and r["OUTFLOW"] == "1"):
                continue
            screening_audit["s_i_o_flagged_dams"] += 1
            a = attrs[did]
            best_g, best_d = min(
                ((gid, _haversine_km(a["lat"], a["lon"], g["lat"], g["lon"])) for gid, g in gauges.items()),
                key=lambda x: x[1],
            )
            if best_d > max_dist_km:
                continue
            ts_entry = f"ResOpsUS/time_series_all/ResOpsUS_{did}.csv"
            if ts_entry not in zf.namelist():
                continue

            stor = np.full(n_days, np.nan, dtype=np.float64)
            infl = np.full(n_days, np.nan, dtype=np.float64)
            outf = np.full(n_days, np.nan, dtype=np.float64)
            evap = np.zeros(n_days, dtype=np.float64)

            txt = zf.read(ts_entry).decode("utf-8-sig", errors="replace")
            for row in csv.DictReader(io.StringIO(txt)):
                ds = row["date"].strip()
                idx = date_to_idx.get(ds)
                if idx is None:
                    continue
                try:
                    sv = float(row["storage"])
                    iv = float(row["inflow"])
                    ov = float(row["outflow"])
                    if math.isfinite(sv) and sv > 0.0:
                        stor[idx] = sv
                    if math.isfinite(iv) and iv >= 0.0:
                        infl[idx] = iv * CMS_TO_MM3_D
                    if math.isfinite(ov) and ov >= 0.0:
                        outf[idx] = ov * CMS_TO_MM3_D
                except (ValueError, TypeError):
                    pass
                try:
                    ev_v = float(row.get("evaporation", "0") or "0")
                    if math.isfinite(ev_v) and ev_v > 0.0:
                        evap[idx] = ev_v
                except (ValueError, TypeError):
                    pass

            ok_all = np.isfinite(stor) & np.isfinite(infl) & np.isfinite(outf)
            n_pre = int(np.sum(ok_all[i_pre0:i_pre1]))
            n_cal = int(np.sum(ok_all[i_cal0:i_cal1]))
            n_ev = int(np.sum(ok_all[i_ev0:i_ev1]))
            if n_pre < 3100 or n_cal < 3100 or n_ev < 4350:
                continue

            screening_audit["within_75km_completeness_qualified"] += 1
            precal_ok = ok_all[i_pre0:i_cal1]
            sig = (
                round(float(np.mean(stor[i_pre0:i_cal1][precal_ok])), 4),
                round(float(np.mean(infl[i_pre0:i_cal1][precal_ok])), 4),
                round(float(np.mean(outf[i_pre0:i_cal1][precal_ok])), 4),
            )
            raw_candidates.append({
                **a,
                "camels_id": best_g,
                "camels_name": gauges[best_g]["gauge_name"],
                "dist_km": float(best_d),
                "tier": gauges[best_g]["tier"],
                "huc_02": gauges[best_g]["huc_02"],
                "camels_area_km2": gauges[best_g]["area_km2"],
                "n_pre": n_pre,
                "n_cal": n_cal,
                "n_eval": n_ev,
                "dedup_signature": sig,
                "storage_mm3": stor,
                "inflow_mm3_d": infl,
                "outflow_mm3_d": outf,
                "evap_mm3_d": evap,
            })

    # 1. Deduplicate identical ResOpsUS records (prefer closer physical dam)
    raw_candidates.sort(key=lambda d: (round(d["dist_km"], 6), int(d["dam_id"])))
    seen_sigs: dict[tuple[float, float, float], str] = {}
    deduped: list[dict[str, Any]] = []
    for cand in raw_candidates:
        sig = cand["dedup_signature"]
        if sig in seen_sigs:
            screening_audit["duplicate_timeseries_excluded"].append({
                "excluded_dam_id": cand["dam_id"],
                "excluded_dam_name": cand["dam_name"],
                "excluded_dist_km": round(cand["dist_km"], 2),
                "duplicate_of_dam_id": seen_sigs[sig],
            })
            continue
        seen_sigs[sig] = cand["dam_id"]
        deduped.append(cand)

    # 2. Load paired CAMELS daily forcings/flows and screen for headwater/tributary watershed coupling
    #    (strictly using pre-evaluation WY1981-2000 data; zero evaluation-period selection leakage!)
    camels_forcings = load_camels_daily_forcings_and_flow({c["camels_id"] for c in deduped}, cal_dates)
    selected: list[dict[str, Any]] = []
    for cand in sorted(deduped, key=lambda d: int(d["dam_id"])):
        if "lock" in cand["dam_name"].lower():
            screening_audit["navigation_or_mainstem_cascade_excluded"].append({
                "dam_id": cand["dam_id"],
                "dam_name": cand["dam_name"],
                "reason": "run_of_river_navigation_lock",
            })
            continue
        infl_pre = cand["inflow_mm3_d"][i_pre0:i_cal1]
        qc_pre = camels_forcings[cand["camels_id"]]["q_mm3_d"][i_pre0:i_cal1]
        ok = np.isfinite(infl_pre) & (infl_pre >= 0.0) & np.isfinite(qc_pre) & (qc_pre >= 0.0)
        mean_in = float(np.mean(infl_pre[ok]))
        mean_qc = float(np.mean(qc_pre[ok]))
        camels_q_mm_d = (mean_qc * 1e3) / cand["camels_area_km2"]
        a_eff_km2 = (mean_in * 1e3) / max(0.05, camels_q_mm_d)
        log_corr = float(np.corrcoef(np.log1p(infl_pre[ok]), np.log1p(qc_pre[ok]))[0, 1])

        if a_eff_km2 > 25000.0 or log_corr < 0.25:
            screening_audit["navigation_or_mainstem_cascade_excluded"].append({
                "dam_id": cand["dam_id"],
                "dam_name": cand["dam_name"],
                "implied_effective_area_km2": round(a_eff_km2, 1),
                "precal_log_inflow_corr": round(log_corr, 3),
                "reason": "mainstem_inter_reservoir_cascade_or_uncoupled_drainage",
            })
            continue

        cand["effective_area_km2"] = float(a_eff_km2)
        cand["precal_log_inflow_corr"] = float(log_corr)
        selected.append(cand)

    screening_audit["selected_headwater_reservoirs"] = len(selected)
    return selected, camels_forcings, screening_audit


def derive_physical_reservoir_spec(
    dam: dict[str, Any],
    cal_dates: list[str],
    idx_pre0: int,
    idx_cal1: int,
    idx_ev0: int,
) -> ReservoirSpec:
    """Derive physical storage zones, channel capacity, and seasonal demand strictly from WY1981-2000."""
    stor_pre = dam["storage_mm3"][idx_pre0:idx_cal1]
    infl_pre = dam["inflow_mm3_d"][idx_pre0:idx_cal1]
    outf_pre = dam["outflow_mm3_d"][idx_pre0:idx_cal1]
    dates_pre = cal_dates[idx_pre0:idx_cal1]

    s_fin = stor_pre[np.isfinite(stor_pre) & (stor_pre > 0.0)]
    i_fin = infl_pre[np.isfinite(infl_pre) & (infl_pre >= 0.0)]
    o_fin = outf_pre[np.isfinite(outf_pre) & (outf_pre >= 0.0)]

    mean_in = max(1e-4, float(np.mean(i_fin)))
    in_p99 = max(mean_in * 2.0, float(np.quantile(i_fin, 0.99)))

    # Use actual historical WY1981-2000 maximum observed storage as physical flood-pool ceiling `v_max`,
    # with active flood-control pool `[v_cons, v_max]` anchored at WY1981-2000 85th-percentile storage
    # (ensuring at least 3 days of mean inflow or 1.5 days of P99 inflow in flood-control space).
    s_max = float(np.max(s_fin))
    s_p85 = float(np.quantile(s_fin, 0.85))
    s_p20 = float(np.quantile(s_fin, 0.20))
    s_p05 = float(np.quantile(s_fin, 0.05))

    min_flood_pool = min(0.22 * s_max, max(2.5 * mean_in, 1.2 * in_p99))
    v_max = s_max
    v_cons = min(v_max - min_flood_pool, max(0.55 * v_max, s_p85))
    v_min = max(0.0, min(0.35 * v_cons, 0.80 * s_p05))
    v_hedge = min(0.75 * v_cons, max(v_min + 0.15 * (v_cons - v_min), s_p20))

    # Monthly water-supply & environmental demand anchored to WY1981-2000 seasonal release pattern,
    # scaled to sustainable multipurpose yield (0.62 * mean_inflow) so normal supply reliability is ~95%.
    by_month: dict[int, list[float]] = defaultdict(list)
    for ds, ov in zip(dates_pre, outf_pre):
        if math.isfinite(ov) and ov >= 0.0:
            by_month[int(ds[5:7])].append(float(ov))
    raw_monthly = [
        max(0.20 * mean_in, float(np.median(by_month[mo])) if by_month[mo] else (0.62 * mean_in))
        for mo in range(1, 13)
    ]
    target_ann_demand = 0.62 * mean_in
    cur_ann = sum(raw_monthly) / 12.0
    monthly_demand = [min(1.10 * mean_in, d * (target_ann_demand / max(1e-9, cur_ann))) for d in raw_monthly]

    # Safe downstream non-damaging channel capacity `R_safe` from WY1981-2000 96th-percentile controlled outflow
    o_p96 = float(np.quantile(o_fin, 0.96))
    r_safe = max(2.0 * max(monthly_demand), o_p96, 2.5 * mean_in)

    s_start = dam["storage_mm3"][idx_ev0]
    if not (math.isfinite(s_start) and s_start > 0.0):
        s_start = 0.85 * v_cons
    v_init = min(v_cons, max(v_hedge, float(s_start)))

    return ReservoirSpec(
        dam_id=str(dam["dam_id"]),
        dam_name=str(dam["dam_name"]),
        inflow_gauge_id=str(dam["camels_id"]),
        drainage_area_km2=float(dam["effective_area_km2"]),
        v_max_mm3=float(v_max),
        v_cons_mm3=float(v_cons),
        v_hedge_mm3=float(v_hedge),
        v_min_mm3=float(v_min),
        v_init_mm3=float(v_init),
        r_safe_mm3_d=float(r_safe),
        demand_monthly_mm3_d=tuple(float(x) for x in monthly_demand),
    )


def build_causal_multihorizon_forecasts_mm_d(
    q_in_mm_d: np.ndarray,
    camels_forcing: dict[str, np.ndarray],
    camels_area_km2: float,
    cal_dates: list[str],
    idx_pre0: int,
    idx_pre1: int,
) -> tuple[dict[int, np.ndarray], dict[int, dict[str, float]]]:
    """Fit strictly causal L2-regularized log-ARX deterministic point forecasters (`mm d-1`) on WY1981-1990."""
    n_days = len(cal_dates)
    eps_f = C0_SCALE  # 0.05 mm d-1

    q_ff = np.empty(n_days, dtype=np.float64)
    last_val = float(np.nanmedian(q_in_mm_d[idx_pre0:idx_pre1]))
    for i in range(n_days):
        v = q_in_mm_d[i]
        if math.isfinite(v) and v >= 0.0:
            last_val = float(v)
        q_ff[i] = last_val

    log_q = np.log(q_ff + eps_f)
    cs_q = np.concatenate([[0.0], np.cumsum(q_ff)])
    mean7_q = np.array(
        [(cs_q[i + 1] - cs_q[max(0, i - 6)]) / (i - max(0, i - 6) + 1) for i in range(n_days)],
        dtype=np.float64,
    )
    mean30_q = np.array(
        [(cs_q[i + 1] - cs_q[max(0, i - 29)]) / (i - max(0, i - 29) + 1) for i in range(n_days)],
        dtype=np.float64,
    )
    log_q7 = np.log(mean7_q + eps_f)
    log_q30 = np.log(mean30_q + eps_f)

    prcp = camels_forcing["prcp"]
    p3d = camels_forcing["p3d"]
    m3d = camels_forcing["m3d"]
    tmax = camels_forcing["tmax"]
    qc_mm_d = (camels_forcing["q_mm3_d"] * 1e3) / max(1.0, camels_area_km2)
    log_qc = np.log(np.maximum(0.0, qc_mm_d) + eps_f)
    log_p1 = np.log1p(np.maximum(0.0, prcp))
    log_p3 = np.log1p(np.maximum(0.0, p3d))
    log_m3 = np.log1p(np.maximum(0.0, m3d))

    doy = np.array([dt.date.fromisoformat(d).timetuple().tm_yday for d in cal_dates], dtype=np.float64)
    sin1 = np.sin(2.0 * math.pi * doy / 365.25)
    cos1 = np.cos(2.0 * math.pi * doy / 365.25)
    sin2 = np.sin(4.0 * math.pi * doy / 365.25)
    cos2 = np.cos(4.0 * math.pi * doy / 365.25)

    q85_lq = float(np.quantile(log_q[idx_pre0:idx_pre1], 0.85))
    q80_lp3 = float(np.quantile(log_p3[idx_pre0:idx_pre1], 0.80))
    q85_lqc = float(np.quantile(log_qc[idx_pre0:idx_pre1], 0.85))

    hinge_lq = np.maximum(0.0, log_q - q85_lq)
    hinge_lp3 = np.maximum(0.0, log_p3 - q80_lp3)
    hinge_lqc = np.maximum(0.0, log_qc - q85_lqc)

    preds_by_lead: dict[int, np.ndarray] = {}
    fit_diag: dict[int, dict[str, float]] = {}
    inner_split = idx_pre0 + int(0.70 * (idx_pre1 - idx_pre0))

    for ell in ALL_LEADS:
        taus = np.arange(35 + ell, n_days, dtype=np.int64)
        s = taus - ell
        s_in = taus - ell - 1

        X_raw = np.column_stack([
            np.ones(taus.size, dtype=np.float64),
            log_q[s_in],
            log_q[s_in - 1],
            log_q[s_in - 2],
            log_q7[s_in],
            log_q30[s_in],
            log_qc[s],
            log_qc[s - 1],
            log_p1[s],
            log_p3[s],
            log_m3[s],
            tmax[s] * 0.05,
            sin1[taus],
            cos1[taus],
            sin2[taus],
            cos2[taus],
            hinge_lq[s_in],
            hinge_lp3[s],
            hinge_lqc[s],
        ])
        y_target_raw = q_in_mm_d[taus]
        valid_y = np.isfinite(y_target_raw) & (y_target_raw >= 0.0)
        y_log = np.where(valid_y, np.log(np.maximum(0.0, y_target_raw) + eps_f), np.nan)

        tr_mask = valid_y & (taus >= idx_pre0) & (taus < inner_split)
        va_mask = valid_y & (taus >= inner_split) & (taus < idx_pre1)
        full_pre_mask = valid_y & (taus >= idx_pre0) & (taus < idx_pre1)

        best_pen = 10.0
        best_va_mse = float("inf")
        n_feat = X_raw.shape[1]
        reg_eye = np.eye(n_feat, dtype=np.float64)
        reg_eye[0, 0] = 0.0

        for pen in (1.0, 10.0, 50.0, 200.0):
            XtX = X_raw[tr_mask].T @ X_raw[tr_mask] + pen * reg_eye
            Xty = X_raw[tr_mask].T @ y_log[tr_mask]
            beta = np.linalg.solve(XtX, Xty)
            va_err = y_log[va_mask] - (X_raw[va_mask] @ beta)
            mse = float(np.mean(va_err ** 2)) if va_err.size > 0 else float("inf")
            if mse < best_va_mse:
                best_va_mse = mse
                best_pen = pen

        XtX_full = X_raw[full_pre_mask].T @ X_raw[full_pre_mask] + best_pen * reg_eye
        Xty_full = X_raw[full_pre_mask].T @ y_log[full_pre_mask]
        beta_full = np.linalg.solve(XtX_full, Xty_full)

        log_cap = float(np.max(y_log[full_pre_mask])) + 1.5
        y_hat_log = np.clip(X_raw @ beta_full, -12.0, log_cap)
        pred_vals = np.maximum(0.0, np.exp(y_hat_log) - eps_f)

        full_pred = np.full(n_days, np.nan, dtype=np.float64)
        full_pred[taus] = pred_vals
        preds_by_lead[ell] = full_pred
        fit_diag[ell] = {"ridge_penalty": best_pen}

    return preds_by_lead, fit_diag


# ---------------------------------------------------------------------------
# Delayed-feedback baseline runners (`delay_days >= 0`, bit-exact 0.0 ULP vs `runners.py` at d=0)
# ---------------------------------------------------------------------------


def _run_sb_ocsc_delayed(
    q_obs: list[float],
    q_tilde: list[float],
    scale: float,
    lam_init: float,
    alpha: float,
    delay_days: int,
    valid_mask: list[bool],
    eta: float = 0.05,
    kappa: float = 1.0,
    b_cap: float = 1.0,
) -> list[float]:
    t_len = len(q_obs)
    u_out = [float("nan")] * t_len
    lam = max(0.0, float(lam_init))
    inv_s = 1.0 / scale
    exp_k = math.exp(min(kappa, 20.0))
    loss_hist = [0.0] * t_len
    val_hist = [False] * t_len
    for t in range(t_len):
        if valid_mask[t]:
            qt = q_tilde[t]
            u_t = (
                ((qt + EPS_LOG) * math.exp(min(lam, 20.0)) - EPS_LOG)
                if lam <= kappa
                else ((qt + EPS_LOG) * exp_k - EPS_LOG + scale * (lam - kappa))
            )
            u_out[t] = u_t
            d = q_obs[t] - u_t
            loss_hist[t] = (b_cap if d * inv_s > b_cap else d * inv_s) if d > 0.0 else 0.0
            val_hist[t] = True
        tau = t - delay_days
        if tau >= 0 and val_hist[tau]:
            lam = max(0.0, lam + eta * (loss_hist[tau] - alpha))
    return u_out


def _run_pid_risk_delayed(
    q_obs: list[float],
    q_tilde: list[float],
    scale: float,
    theta_init: float,
    alpha: float,
    delay_days: int,
    valid_mask: list[bool],
    eta_p: float = 0.05,
    k_i: float = 1.5,
    kappa: float = 1.0,
    b_cap: float = 1.0,
) -> list[float]:
    t_len = len(q_obs)
    u_out = [float("nan")] * t_len
    q_p = theta_init if theta_init > 0.0 else 0.0
    err_sum = 0.0
    n_seen = 0
    inv_s = 1.0 / scale
    exp_k = math.exp(min(kappa, 20.0))
    loss_hist = [0.0] * t_len
    val_hist = [False] * t_len
    for t in range(t_len):
        if valid_mask[t]:
            qt = q_tilde[t]
            qo = q_obs[t]
            z = err_sum * math.log(n_seen + 2.0) / ((n_seen + 1.0) * 0.5)
            z = 1.48 if z > 1.48 else (-1.48 if z < -1.48 else z)
            th = max(0.0, q_p + k_i * math.tan(z))
            u_t = (
                ((qt + EPS_LOG) * math.exp(min(th, 20.0)) - EPS_LOG)
                if th <= kappa
                else ((qt + EPS_LOG) * exp_k - EPS_LOG + scale * (th - kappa))
            )
            u_out[t] = u_t
            d = qo - u_t
            loss_hist[t] = 0.0 if d <= 0.0 else (b_cap if d * inv_s > b_cap else d * inv_s)
            val_hist[t] = True
        tau = t - delay_days
        if tau >= 0 and val_hist[tau]:
            n_seen += 1
            err = loss_hist[tau] - alpha
            err_sum += err
            q_p = max(0.0, q_p + eta_p * err)
    return u_out


def _run_gated_pid_delayed(
    q_obs: list[float],
    q_tilde: list[float],
    w_val: list[float],
    scale: float,
    th0_cal: float,
    th1_cal: float,
    alpha: float,
    delay_days: int,
    valid_mask: list[bool],
    clamp_u_nonneg: bool = False,
    eta_p: float = 0.05,
    k_i: float = 1.5,
    kappa: float = 1.0,
    b_cap: float = 1.0,
) -> list[float]:
    t_len = len(q_obs)
    u_out = [float("nan")] * t_len
    u_p = 0.0
    err_sum = 0.0
    n_seen = 0
    inv_s = 1.0 / scale
    exp_k = math.exp(min(kappa, 20.0))
    delta_th = th1_cal - th0_cal
    loss_hist = [0.0] * t_len
    val_hist = [False] * t_len
    for t in range(t_len):
        if valid_mask[t]:
            qt = q_tilde[t]
            qo = q_obs[t]
            wt = w_val[t]
            q_hat_t = th0_cal + wt * delta_th
            z = err_sum * math.log(n_seen + 2.0) / ((n_seen + 1.0) * 0.5)
            z = 1.48 if z > 1.48 else (-1.48 if z < -1.48 else z)
            u_ctrl = u_p + k_i * math.tan(z)
            if clamp_u_nonneg and u_ctrl < 0.0:
                u_ctrl = 0.0
            th = max(0.0, q_hat_t + u_ctrl)
            u_t = (
                ((qt + EPS_LOG) * math.exp(min(th, 20.0)) - EPS_LOG)
                if th <= kappa
                else ((qt + EPS_LOG) * exp_k - EPS_LOG + scale * (th - kappa))
            )
            u_out[t] = u_t
            d = qo - u_t
            loss_hist[t] = 0.0 if d <= 0.0 else (b_cap if d * inv_s > b_cap else d * inv_s)
            val_hist[t] = True
        tau = t - delay_days
        if tau >= 0 and val_hist[tau]:
            n_seen += 1
            err = loss_hist[tau] - alpha
            err_sum += err
            u_p += eta_p * err
            if clamp_u_nonneg and u_p < 0.0:
                u_p = 0.0
    return u_out


def _run_dtaci_delayed(
    q_obs: list[float],
    q_tilde: list[float],
    cal_scores_sorted: list[float],
    delay_days: int,
    valid_mask: list[bool],
    alpha_01: float = ALPHA_01,
) -> list[float]:
    gammas = (0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128)
    k = len(gammas)
    i_len = 500.0
    sigma = 1.0 / (2.0 * i_len)
    eta = math.sqrt(3.0 / i_len) * math.sqrt(
        (math.log(k * i_len) + 2.0) / (((1.0 - alpha_01) ** 2) * (alpha_01 ** 2))
    )
    weights = [1.0 / k] * k
    alphas = [alpha_01] * k
    n_cal = len(cal_scores_sorted)
    max_cal = cal_scores_sorted[-1] if n_cal > 0 else 0.0
    t_len = len(q_obs)
    u_out = [float("nan")] * t_len
    s_hist = [0.0] * t_len
    alphas_hist: list[tuple[float, ...]] = [tuple(alphas)] * t_len
    val_hist = [False] * t_len

    for t in range(t_len):
        if valid_mask[t]:
            qt = q_tilde[t]
            qo = q_obs[t]
            abar = sum(weights[i] * alphas[i] for i in range(k))
            s_thr = max_cal if abar <= 0.0 else empirical_quantile_sorted(cal_scores_sorted, 1.0 - abar)
            u_t = (qt + EPS_LOG) * math.exp(s_thr if s_thr < 14.0 else 14.0) - EPS_LOG
            u_out[t] = u_t if u_t > 0.0 else 0.0
            s_hist[t] = math.log(qo + EPS_LOG) - math.log(qt + EPS_LOG)
            alphas_hist[t] = tuple(alphas)
            val_hist[t] = True

        tau = t - delay_days
        if tau >= 0 and val_hist[tau]:
            s_tau = s_hist[tau]
            a_tau = alphas_hist[tau]
            beta_tau = (n_cal - bisect.bisect_left(cal_scores_sorted, s_tau)) / n_cal if n_cal > 0 else 0.0
            w_bar = [0.0] * k
            w_sum = 0.0
            for i in range(k):
                d = beta_tau - a_tau[i]
                pin = alpha_01 * d - (d if d < 0.0 else 0.0)
                wb = weights[i] * math.exp(-eta * pin)
                w_bar[i] = wb
                w_sum += wb
            if w_sum <= 1e-300:
                weights = [1.0 / k] * k
            else:
                inv_w = 1.0 / w_sum
                keep, bm = 1.0 - sigma, sigma / k
                for i in range(k):
                    weights[i] = keep * (w_bar[i] * inv_w) + bm
            for i in range(k):
                ai = a_tau[i]
                if ai <= 0.0:
                    ei = 0.0
                elif ai >= 1.0:
                    ei = 1.0
                else:
                    ei = 1.0 if s_tau > empirical_quantile_sorted(cal_scores_sorted, 1.0 - ai) else 0.0
                alphas[i] = alphas[i] + gammas[i] * (alpha_01 - ei)
    return u_out


def verify_d0_baseline_parity() -> float:
    """Verify 0.0 ULP parity between delayed runners at d=0 and frozen `src.baselines.runners`."""
    rng = np.random.default_rng(42)
    qo = [float(max(0.0, x)) for x in rng.gamma(0.8, 4.0, size=250)]
    qt = [float(max(0.0, x * 0.8 + 0.1)) for x in qo]
    wv = [1.0 if q > 3.0 else 0.0 for q in qt]
    vm = [i not in (11, 88) for i in range(250)]
    cs = sorted(math.log(o + EPS_LOG) - math.log(q + EPS_LOG) for o, q in zip(qo[:100], qt[:100]))

    pairs = [
        (_run_sb_ocsc_delayed(qo, qt, 5.0, 0.2, 0.02, 0, vm), run_sb_ocsc(qo, qt, 5.0, 0.2, 0.02, valid_mask=vm)),
        (_run_pid_risk_delayed(qo, qt, 5.0, 0.2, 0.02, 0, vm), run_pid_risk(qo, qt, 5.0, 0.2, 0.02, valid_mask=vm)),
        (
            _run_gated_pid_delayed(qo, qt, wv, 5.0, 0.2, 0.5, 0.015, 0, vm),
            run_gated_pid(qo, qt, wv, 5.0, 0.2, 0.5, 0.015, clamp_u_nonneg=False, valid_mask=vm),
        ),
        (_run_dtaci_delayed(qo, qt, cs, 0, vm), run_dtaci(qo, qt, cs, valid_mask=vm)),
    ]
    max_diff = 0.0
    for a_arr, b_arr in pairs:
        for a, b, ok in zip(a_arr, b_arr, vm):
            if ok:
                max_diff = max(max_diff, abs(a - b))
    if max_diff > 1e-15:
        raise RuntimeError(f"d=0 baseline runner parity drift: {max_diff}")
    return max_diff


def evaluate_one_reservoir(
    dam: dict[str, Any],
    camels_forcing: dict[str, np.ndarray],
    cal_dates: list[str],
    idx_pre0: int,
    idx_pre1: int,
    idx_cal0: int,
    idx_cal1: int,
    idx_ev0: int,
    idx_ev1: int,
) -> dict[str, Any]:
    spec = derive_physical_reservoir_spec(dam, cal_dates, idx_pre0, idx_cal1, idx_ev0)
    a_eff = float(dam["effective_area_km2"])

    # Convert reservoir daily inflow (`Mm3 d-1`) to dimensionally homogeneous specific runoff depth (`mm d-1`)
    inflow_all_mm3 = dam["inflow_mm3_d"]
    q_in_all_mm_d = (inflow_all_mm3 * 1e3) / a_eff

    preds_mm_d_by_lead, fit_diag = build_causal_multihorizon_forecasts_mm_d(
        q_in_all_mm_d,
        camels_forcing,
        float(dam["camels_area_km2"]),
        cal_dates,
        idx_pre0,
        idx_pre1,
    )

    evap_ev = dam["evap_mm3_d"][idx_ev0:idx_ev1].tolist()
    months_ev = [int(d[5:7]) for d in cal_dates[idx_ev0:idx_ev1]]
    inflow_ev_mm3 = inflow_all_mm3[idx_ev0:idx_ev1].tolist()
    n_ev = idx_ev1 - idx_ev0

    p3d_all = camels_forcing["p3d"]
    m3d_all = camels_forcing["m3d"]

    u_mm3_by_method_lead: dict[str, dict[int, list[float]]] = {m: {} for m in METHODS_ORDER}
    inflow_metrics_by_lead: dict[int, dict[str, dict[str, Any]]] = {}
    nse_by_lead: dict[int, float] = {}
    ledger_max_err = 0.0
    neg_state_violations = 0

    for ell in ALL_LEADS:
        q_pred_all = preds_mm_d_by_lead[ell]

        cal_taus = list(range(idx_cal0, idx_cal1))
        qo_cal = [float(q_in_all_mm_d[tau]) for tau in cal_taus]
        qt_cal = [float(q_pred_all[tau]) for tau in cal_taus]
        p3_cal = [float(p3d_all[tau - ell]) for tau in cal_taus]
        m3_cal = [float(m3d_all[tau - ell]) for tau in cal_taus]
        vm_cal = [
            math.isfinite(o) and (o >= 0.0) and math.isfinite(q) and (q >= 0.0)
            for o, q in zip(qo_cal, qt_cal)
        ]

        ev_taus = list(range(idx_ev0, idx_ev1))
        qo_ev = [float(q_in_all_mm_d[tau]) for tau in ev_taus]
        qt_ev = [float(q_pred_all[tau]) for tau in ev_taus]
        p3_ev = [float(p3d_all[tau - ell]) for tau in ev_taus]
        m3_ev = [float(m3d_all[tau - ell]) for tau in ev_taus]
        vm_ev = [
            math.isfinite(o) and (o >= 0.0) and math.isfinite(q) and (q >= 0.0)
            for o, q in zip(qo_ev, qt_ev)
        ]

        obs_arr = np.array([o for o, v in zip(qo_ev, vm_ev) if v], dtype=np.float64)
        sim_arr = np.array([q for q, v in zip(qt_ev, vm_ev) if v], dtype=np.float64)
        denom = float(np.sum((obs_arr - np.mean(obs_arr)) ** 2))
        nse_by_lead[ell] = float(1.0 - np.sum((obs_arr - sim_arr) ** 2) / denom) if denom > 1e-12 else 0.0

        qo_cal_v = [o for o, v in zip(qo_cal, vm_cal) if v]
        qt_cal_v = [q for q, v in zip(qt_cal, vm_cal) if v]
        p3_cal_v = [p for p, v in zip(p3_cal, vm_cal) if v]
        m3_cal_v = [m for m, v in zip(m3_cal, vm_cal) if v]

        cal_q95 = float(np.quantile(qo_cal_v, 0.95))
        cal_q99 = float(np.quantile(qo_cal_v, 0.99))
        scale = cal_q95 + C0_SCALE

        gates = build_hydro_gates(qt_cal_v, p3_cal_v, m3_cal_v, qt_ev, p3_ev, m3_ev)
        wcb, wvb = gates["wc_bin"], gates["we_bin"]
        qo_g_cal = [o for o, w in zip(qo_cal_v, wcb) if w > 0.0]
        qt_g_cal = [q for q, w in zip(qt_cal_v, wcb) if w > 0.0]

        ctrl = OnlineShortfallController.from_calibration(
            qo_cal,
            qt_cal,
            p3_cal=p3_cal,
            m3_cal=m3_cal,
            valid_mask_cal=vm_cal,
            basin_id=f"ResOpsUS_{dam['dam_id']}_L{ell}",
            delay_days=ell,
            scale_quantile_method="linear",
        )
        u_dbm, diag_dbm = ctrl.replay_series(qo_ev, qt_ev, w_val=wvb, valid_mask=vm_ev)
        ledger_max_err = max(
            ledger_max_err,
            float(diag_dbm["pathwise_uncond_identity_err"]),
            float(diag_dbm["pathwise_gated_identity_err"]),
        )
        if diag_dbm["lam_b_min"] < -1e-12 or diag_dbm["lam_g_min"] < -1e-12:
            neg_state_violations += 1

        ctrl_unproj = OnlineShortfallController.from_calibration(
            qo_cal,
            qt_cal,
            p3_cal=p3_cal,
            m3_cal=m3_cal,
            valid_mask_cal=vm_cal,
            basin_id=f"ResOpsUS_{dam['dam_id']}_L{ell}_unproj",
            projected=False,
            delay_days=ell,
            scale_quantile_method="linear",
        )
        u_unproj, _ = ctrl_unproj.replay_series(qo_ev, qt_ev, w_val=wvb, valid_mask=vm_ev)

        th_020 = calibrate_offline_crc(qo_cal_v, qt_cal_v, scale, 0.020)
        th_015 = calibrate_offline_crc(qo_cal_v, qt_cal_v, scale, 0.015)
        th0 = max(0.0, th_020)
        th1 = max(th0, calibrate_offline_crc(qo_g_cal, qt_g_cal, scale, 0.030)) if qo_g_cal else th0
        cal_scores_sorted = sorted(
            math.log(o + EPS_LOG) - math.log(q + EPS_LOG) for o, q in zip(qo_cal_v, qt_cal_v)
        )

        u_raw = [qt_ev[t] if vm_ev[t] else float("nan") for t in range(n_ev)]
        u_sb020 = _run_sb_ocsc_delayed(qo_ev, qt_ev, scale, th_020, 0.020, ell, vm_ev)
        u_sb015 = _run_sb_ocsc_delayed(qo_ev, qt_ev, scale, th_015, 0.015, ell, vm_ev)
        u_pid = _run_pid_risk_delayed(qo_ev, qt_ev, scale, th_020, 0.020, ell, vm_ev)
        u_gpid = _run_gated_pid_delayed(qo_ev, qt_ev, wvb, scale, th0, th1, 0.015, ell, vm_ev)
        u_off = [
            upper_bound_u(qt_ev[t], th1 if wvb[t] > 0.0 else th0, scale) if vm_ev[t] else float("nan")
            for t in range(n_ev)
        ]
        u_dtaci = _run_dtaci_delayed(qo_ev, qt_ev, cal_scores_sorted, ell, vm_ev)

        lead_map_mm_d = {
            "raw_forecast": u_raw,
            "db_ocsc_max": u_dbm,
            "sb_ocsc_0.020": u_sb020,
            "sb_ocsc_0.015": u_sb015,
            "pid_risk_0.020": u_pid,
            "gpid_unclamped_0.015": u_gpid,
            "p6_eq3_unproj": u_unproj,
            "off_dual_0.020_0.030": u_off,
            "dtaci_01": u_dtaci,
        }
        for mname, u_arr_mm_d in lead_map_mm_d.items():
            u_mm3_by_method_lead[mname][ell] = [
                specific_discharge_to_mm3_d(u_val, a_eff) if math.isfinite(u_val) else float("nan")
                for u_val in u_arr_mm_d
            ]

        if ell in REPORT_HORIZONS:
            inflow_metrics_by_lead[ell] = {
                mname: eval_basin(qo_ev, qt_ev, u_arr_mm_d, wvb, scale, cal_q95, cal_q99, valid_mask=vm_ev)
                for mname, u_arr_mm_d in lead_map_mm_d.items()
            }

    vm_inflow_ev = [math.isfinite(x) and (x >= 0.0) for x in inflow_ev_mm3]
    reservoir_metrics_by_horizon: dict[int, dict[str, dict[str, Any]]] = {}
    case_trace: dict[str, Any] | None = None

    for l_hor in REPORT_HORIZONS:
        reservoir_metrics_by_horizon[l_hor] = {}
        for mname in METHODS_ORDER:
            horizon_tuples: list[tuple[float, ...]] = []
            for t in range(n_ev):
                tup = []
                for ell in range(1, l_hor + 1):
                    idx_target = t + ell - 1
                    if idx_target < n_ev:
                        val_u = u_mm3_by_method_lead[mname][ell][idx_target]
                    else:
                        val_u = u_mm3_by_method_lead[mname][1][t]
                    tup.append(val_u)
                horizon_tuples.append(tuple(tup))

            want_trace = (dam["dam_id"] in ("575", "1776", "1122")) and (l_hor == 3) and (
                mname in ("raw_forecast", "db_ocsc_max", "sb_ocsc_0.020", "sb_ocsc_0.015", "dtaci_01")
            )
            sim_res = simulate_reservoir_edss(
                spec,
                inflow_ev_mm3,
                horizon_tuples,
                lead_horizon_days=l_hor,
                months=months_ev,
                evap_loss_mm3_d=evap_ev,
                valid_mask=vm_inflow_ev,
                return_traces=want_trace,
            )
            if want_trace:
                if case_trace is None:
                    case_trace = {
                        "dam_id": dam["dam_id"],
                        "dam_name": dam["dam_name"],
                        "state": dam["state"],
                        "tier": dam["tier"],
                        "camels_id": dam["camels_id"],
                        "spec": spec.to_dict(),
                        "dates": cal_dates[idx_ev0:idx_ev1],
                        "inflow_obs_mm3_d": inflow_ev_mm3,
                        "methods": {},
                    }
                case_trace["methods"][mname] = {
                    "u_lead1_mm3_d": u_mm3_by_method_lead[mname][1],
                    "u_lead3_mm3_d": u_mm3_by_method_lead[mname][3],
                    "traces": sim_res.pop("traces"),
                    "summary": dict(sim_res),
                }
            reservoir_metrics_by_horizon[l_hor][mname] = sim_res

    return {
        "dam_id": dam["dam_id"],
        "dam_name": dam["dam_name"],
        "state": dam["state"],
        "agency": dam["agency"],
        "tier": dam["tier"],
        "huc_02": dam["huc_02"],
        "camels_id": dam["camels_id"],
        "camels_name": dam["camels_name"],
        "dist_km": round(dam["dist_km"], 3),
        "effective_area_km2": round(a_eff, 2),
        "precal_log_inflow_corr": round(float(dam["precal_log_inflow_corr"]), 4),
        "spec": spec.to_dict(),
        "forecaster_fit": fit_diag,
        "nse_eval_by_lead": nse_by_lead,
        "inflow_metrics_by_lead": inflow_metrics_by_lead,
        "reservoir_metrics_by_horizon": reservoir_metrics_by_horizon,
        "delayed_ledger_max_err": float(ledger_max_err),
        "projected_neg_state_violations": int(neg_state_violations),
        "case_trace": case_trace,
    }


def _aggregate_reservoir_cohort(records: list[dict[str, Any]]) -> dict[str, Any]:
    n_res = len(records)
    tier_counts = dict(Counter(r["tier"] for r in records))
    nse_summary = {
        f"L{ell}": {
            "median": float(np.median([r["nse_eval_by_lead"][ell] for r in records])),
            "mean": float(np.mean([r["nse_eval_by_lead"][ell] for r in records])),
            "p25": float(np.quantile([r["nse_eval_by_lead"][ell] for r in records], 0.25)),
            "p75": float(np.quantile([r["nse_eval_by_lead"][ell] for r in records], 0.75)),
        }
        for ell in REPORT_HORIZONS
    }

    by_horizon: dict[str, Any] = {}
    for l_hor in REPORT_HORIZONS:
        h_key = f"L{l_hor}"
        methods_agg: dict[str, Any] = {}
        for mname in METHODS_ORDER:
            in_evs = [r["inflow_metrics_by_lead"][l_hor][mname] for r in records]
            res_evs = [r["reservoir_metrics_by_horizon"][l_hor][mname] for r in records]

            hf95_vals = [e["hf95"] for e in in_evs if e["hf95"] is not None]
            zh_vals = [e["hf95_untruncated"] for e in in_evs if e["hf95_untruncated"] is not None]
            uncond_vals = [e["uncond"] for e in in_evs if e["uncond"] is not None]
            gated_vals = [e["gated"] for e in in_evs if e["gated"] is not None]
            mw_vals = [e["mean_w"] for e in in_evs if e["mean_w"] is not None]

            tot_spill = float(sum(e["uncontrolled_spill_mm3"] for e in res_evs))
            tot_chan_ex = float(sum(e["channel_exceed_mm3"] for e in res_evs))
            tot_false_pre = float(sum(e["false_prerelease_mm3"] for e in res_evs))
            tot_pre = float(sum(e["total_prerelease_mm3"] for e in res_evs))
            tot_def = float(sum(e["supply_deficit_mm3"] for e in res_evs))
            tot_dem = float(sum(e["total_demand_mm3"] for e in res_evs))

            spill_norm_pct = [
                100.0 * e["uncontrolled_spill_mm3"] / max(1e-9, e["total_demand_mm3"])
                for e in res_evs
            ]
            chan_norm_pct = [
                100.0 * e["channel_exceed_mm3"] / max(1e-9, e["total_demand_mm3"])
                for e in res_evs
            ]
            false_pre_norm_pct = [
                100.0 * e["false_prerelease_mm3"] / max(1e-9, e["total_demand_mm3"])
                for e in res_evs
            ]
            vol_rels = [100.0 * e["volumetric_supply_reliability"] for e in res_evs]
            time_rels = [100.0 * e["time_supply_reliability"] for e in res_evs]
            spill_days_mean = float(np.mean([e["spill_days"] for e in res_evs]))
            chan_days_mean = float(np.mean([e["channel_exceed_days"] for e in res_evs]))

            per_tier_hf95 = {}
            per_tier_spill_pct = {}
            per_tier_vol_rel = {}
            for tr in TIERS:
                idx_t = [i for i, r in enumerate(records) if r["tier"] == tr]
                if idx_t:
                    t_hf = [in_evs[i]["hf95"] for i in idx_t if in_evs[i]["hf95"] is not None]
                    per_tier_hf95[tr] = float(np.mean(t_hf)) if t_hf else None
                    per_tier_spill_pct[tr] = float(np.mean([spill_norm_pct[i] for i in idx_t]))
                    per_tier_vol_rel[tr] = float(np.mean([vol_rels[i] for i in idx_t]))

            valid_t_hf = [v for v in per_tier_hf95.values() if v is not None]
            methods_agg[mname] = {
                "inflow_hf95": float(np.mean(hf95_vals)),
                "inflow_hf95_untruncated": float(np.mean(zh_vals)),
                "inflow_uncond": float(np.mean(uncond_vals)),
                "inflow_gated": float(np.mean(gated_vals)),
                "inflow_mean_width_mm_d": float(np.mean(mw_vals)),
                "inflow_tier_hf95_range": float(max(valid_t_hf) - min(valid_t_hf)) if valid_t_hf else 0.0,
                "total_uncontrolled_spill_mm3": tot_spill,
                "total_channel_exceed_mm3": tot_chan_ex,
                "total_false_prerelease_mm3": tot_false_pre,
                "total_prerelease_mm3": tot_pre,
                "total_supply_deficit_mm3": tot_def,
                "total_demand_mm3": tot_dem,
                "mean_spill_pct_of_demand": float(np.mean(spill_norm_pct)),
                "mean_channel_exceed_pct_of_demand": float(np.mean(chan_norm_pct)),
                "mean_false_prerelease_pct_of_demand": float(np.mean(false_pre_norm_pct)),
                "mean_spill_days": spill_days_mean,
                "mean_channel_exceed_days": chan_days_mean,
                "mean_volumetric_supply_reliability_pct": float(np.mean(vol_rels)),
                "pooled_volumetric_supply_reliability_pct": float(100.0 * (tot_dem - tot_def) / max(1e-9, tot_dem)),
                "mean_time_supply_reliability_pct": float(np.mean(time_rels)),
                "per_tier_hf95": per_tier_hf95,
                "per_tier_spill_pct_of_demand": per_tier_spill_pct,
                "per_tier_volumetric_reliability_pct": per_tier_vol_rel,
            }
        by_horizon[h_key] = methods_agg

    return {
        "n_reservoirs": n_res,
        "tier_counts": tier_counts,
        "n_huc02_regions": len({r["huc_02"] for r in records}),
        "median_precal_log_inflow_corr": float(np.median([r["precal_log_inflow_corr"] for r in records])),
        "point_forecast_nse_summary": nse_summary,
        "horizons": by_horizon,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=EXP_DIR / "results",
        help="Output directory for exp006 artifacts.",
    )
    args = parser.parse_args()
    t0 = time.perf_counter()

    verify_frozen_integrity()
    d0_parity_err = verify_d0_baseline_parity()

    cal_dates = _build_calendar("1980-01-01", "2014-09-30")
    date_to_idx = {d: i for i, d in enumerate(cal_dates)}
    idx_pre0, idx_pre1 = date_to_idx["1980-10-01"], date_to_idx["1990-09-30"] + 1
    idx_cal0, idx_cal1 = date_to_idx["1990-10-01"], date_to_idx["2000-09-30"] + 1
    idx_ev0, idx_ev1 = date_to_idx["2000-10-01"], date_to_idx["2014-09-30"] + 1

    gauges = load_camels_catalog()
    selected_dams, camels_forcings, screening_audit = screen_and_load_resopsus_dams(
        gauges, cal_dates, max_dist_km=75.0
    )

    reservoir_records: list[dict[str, Any]] = []
    case_traces: dict[str, Any] = {}
    max_ledger_err = 0.0
    max_mass_err = 0.0
    total_neg_viol = 0

    for dam in selected_dams:
        rec = evaluate_one_reservoir(
            dam,
            camels_forcings[dam["camels_id"]],
            cal_dates,
            idx_pre0,
            idx_pre1,
            idx_cal0,
            idx_cal1,
            idx_ev0,
            idx_ev1,
        )
        max_ledger_err = max(max_ledger_err, rec["delayed_ledger_max_err"])
        total_neg_viol += rec["projected_neg_state_violations"]
        for l_hor in REPORT_HORIZONS:
            for mname in METHODS_ORDER:
                max_mass_err = max(
                    max_mass_err,
                    rec["reservoir_metrics_by_horizon"][l_hor][mname]["mass_balance_max_err_mm3"],
                )
        ct = rec.pop("case_trace")
        if ct is not None:
            case_traces[dam["dam_id"]] = ct
        reservoir_records.append(rec)

    cohort_primary = _aggregate_reservoir_cohort(reservoir_records)
    records_50km = [r for r in reservoir_records if r["dist_km"] <= 50.0]
    cohort_50km = _aggregate_reservoir_cohort(records_50km)

    integrity_post = verify_frozen_integrity()
    wall_s = time.perf_counter() - t0

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_payload = {
        "experiment_id": "exp006_leadtime_reservoir_edss",
        "software_version": "1.1.0",
        "zero_hyperparameter_retuning": True,
        "frozen_hyperparameters": {
            "alpha_base": 0.02,
            "alpha_gate": 0.03,
            "eta_base": 0.05,
            "eta_gate": 0.10,
            "kappa": 1.0,
            "b_cap": 1.0,
            "c0_scale_mm_d": 0.05,
            "eps_log_mm_d": 0.01,
        },
        "temporal_protocol": {
            "forecaster_fit_period": "WY1981-1990 (1980-10-01 to 1990-09-30)",
            "conformal_calibration_period": "WY1991-2000 (1990-10-01 to 2000-09-30)",
            "blind_evaluation_period": "WY2001-2014 (2000-10-01 to 2014-09-30, 5113 days)",
            "delayed_feedback_rule": "delay_days = ell (Proposition S2.1)",
        },
        "integrity_verification": integrity_post,
        "screening_audit": screening_audit,
        "invariants": {
            "d0_baseline_runner_parity_max_err": float(d0_parity_err),
            "delayed_pathwise_ledger_max_err": float(max_ledger_err),
            "reservoir_mass_balance_max_err_mm3": float(max_mass_err),
            "projected_negative_state_violations": int(total_neg_viol),
            "all_invariants_passed": bool(
                d0_parity_err <= 1e-15 and max_ledger_err < 1e-12 and max_mass_err < 1e-11 and total_neg_viol == 0
            ),
        },
        "primary_cohort": cohort_primary,
        "sensitivity_cohort_50km": cohort_50km,
        "wall_time_seconds": round(wall_s, 2),
    }

    (out_dir / "metrics.json").write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
    (out_dir / "reservoir_level_records.json").write_text(
        json.dumps({"n_reservoirs": len(reservoir_records), "reservoirs": reservoir_records}, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "case_study_traces.json").write_text(
        json.dumps(case_traces, indent=2) + "\n",
        encoding="utf-8",
    )

    paper_companion = ROOT / "paper/data/reservoir_edss_exp006.json"
    paper_companion.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")

    METHOD_LABELS = {
        "raw_forecast": "Deterministic Point Forecast",
        "db_ocsc_max": "DB-OCSC (Proposed)",
        "sb_ocsc_0.020": "Single-Budget OCSC (budget 0.020)",
        "sb_ocsc_0.015": "Single-Budget OCSC (budget 0.015)",
        "pid_risk_0.020": "Conformal PID (budget 0.020)",
        "gpid_unclamped_0.015": "Gated-PID (unclamped, budget 0.015)",
        "p6_eq3_unproj": "Unprojected Mult.-Gate",
        "off_dual_0.020_0.030": "Offline Dual-CRC (0.020, 0.030)",
        "dtaci_01": "DtACI (0–1 coverage, 90%)",
    }

    tbl_csv = ROOT / "paper/data/tables/tbl4_reservoir_edss.csv"
    tbl_csv.parent.mkdir(parents=True, exist_ok=True)
    with tbl_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Horizon",
            "Controller",
            r"$R_{95}^{\text{trunc}}$",
            r"$Z_H$",
            r"$\bar{W}$",
            "Spill (Mm$^3$)",
            "False Pre-Rel. (Mm$^3$)",
            "Supply Rel. (%)",
        ])
        for l_hor in REPORT_HORIZONS:
            h_key = f"L{l_hor}"
            h_dict = cohort_primary["horizons"][h_key]
            for mname in METHODS_ORDER:
                md = h_dict[mname]
                writer.writerow([
                    f"{l_hor} d",
                    METHOD_LABELS[mname],
                    f"{md['inflow_hf95']:.4f}",
                    f"{md['inflow_hf95_untruncated']:.4f}",
                    f"{md['inflow_mean_width_mm_d']:.3f}",
                    f"{md['total_uncontrolled_spill_mm3']:,.1f}",
                    f"{md['total_false_prerelease_mm3']:,.1f}",
                    f"{md['mean_volumetric_supply_reliability_pct']:.2f}",
                ])

    verify_frozen_integrity()

    for h in ("L1", "L3", "L5"):
        print(f"\n=== {h} (N={cohort_primary['n_reservoirs']}) ===")
        for m in METHODS_ORDER:
            v = cohort_primary["horizons"][h][m]
            print(
                f"  {m:22s} | hf95={v['inflow_hf95']:.4f} | zh={v['inflow_hf95_untruncated']:.4f} "
                f"| W={v['inflow_mean_width_mm_d']:.3f} mm/d | spill={v['total_uncontrolled_spill_mm3']:8.1f} Mm3 "
                f"| chanEx={v['total_channel_exceed_mm3']:8.1f} Mm3 | falsePre={v['total_false_prerelease_mm3']:8.1f} Mm3 "
                f"| volRel={v['mean_volumetric_supply_reliability_pct']:.2f}%"
            )
    print("\nInvariants:", json.dumps(summary_payload["invariants"], indent=2))
    print("NSE summary:", json.dumps(cohort_primary["point_forecast_nse_summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
