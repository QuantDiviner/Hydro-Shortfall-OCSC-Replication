#!/usr/bin/env python3
"""Read-only hydrological diagnostics & supplementary hydrograph slice extractor.

Reads frozen experiment summary outputs without modifying any file in `src/`,
`experiments/`, or `paper/data/metrics.json`:
  1. Verifies zero drift on `src/` against `calibration_token.json` and exact
     parity with `exp002` (`basin_level_summaries.json`, `main_methods_table.json`)
     and `exp003` (`q99_dualmiss_volume_audit.json`).
  2. Extracts upstream deterministic regional LSTM skill across the 623 unseen
     confirmation basins (NSE, KGE, and Yilmaz et al. 2008 top-2% peak-flow bias
     FHV, overall and across the 4 hydro-climatic regimes).
  3. Extracts complete per-event (n=290) and per-basin (n=155) Q99 excess-runoff
     volume quantiles (p25, median, p75, IQR) in both physical volume (Mm^3) and
     area-normalized runoff depth (mm).
  4. Extracts complete 4-regime breakdown (Humid, Snow-Dominated, Semi-Arid, Arid)
     of truncated high-flow shortfall (R95^trunc), untruncated shortfall (Z_H),
     mean daily width (W_bar), and high-flow excess upper safety margin
     E_95 = E[(U_t - Q_t)_+ | Q_t > q95^cal] across all 10 headline methods.
  5. Adds two representative non-arid daily hydrograph slices (Humid USGS 02143040
     and Snow-Dominated USGS 13310700) to `paper/data/plot_hydro_slices.json` while
     preserving existing arid slices (`drought_11224500`, `flash_06447000`) intact.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.exp002_blind623_main_confirmation.run_exp002 import (  # noqa: E402
    load_basins_from_vault,
    verify_frozen_code_integrity,
)
from src.baselines.runners import (  # noqa: E402
    empirical_quantile_sorted,
    run_dtaci,
    run_gated_pid,
    run_offline_dual_crc,
    run_pid_risk,
    run_sb_ocsc,
)
from src.evaluation.metrics import (  # noqa: E402
    detect_dual_miss_q99_events,
    eval_basin,
    mean_or_none,
)
from src.ocsc.db_ocsc import calibrate_offline_crc, run_db_ocsc_basin  # noqa: E402
from src.ocsc.envelope import ALPHA_01, EPS_LOG  # noqa: E402
from src.ocsc.gates import build_hydro_gates, quantile_unsorted  # noqa: E402

TIERS = ("humid", "snow", "semi_arid", "dry")
HEADLINE_METHODS = (
    "db_ocsc_max",
    "db_ocsc_add",
    "sb_ocsc_0.015",
    "pid_risk_0.020",
    "gpid_unclamped_0.015",
    "gpid_clamped_0.020",
    "off_dual_0.015_0.020",
    "split_cp_basin",
    "dtaci_01",
    "capped_exp_k20",
)


def _quantiles(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray([v for v in vals if v is not None and math.isfinite(float(v))], dtype=np.float64)
    p25 = float(np.quantile(arr, 0.25))
    med = float(np.quantile(arr, 0.50))
    p75 = float(np.quantile(arr, 0.75))
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "p25": p25,
        "median": med,
        "p75": p75,
        "iqr": p75 - p25,
        "p90": float(np.quantile(arr, 0.90)),
        "max": float(np.max(arr)),
    }


def _calc_lstm_skill(q_obs: list[float], q_tilde: list[float], valid_mask: list[bool]) -> dict[str, float]:
    o = np.asarray([x for x, v in zip(q_obs, valid_mask) if v], dtype=np.float64)
    s = np.asarray([x for x, v in zip(q_tilde, valid_mask) if v], dtype=np.float64)
    mu_o = float(np.mean(o))
    denom = float(np.sum((o - mu_o) ** 2))
    nse = float(1.0 - np.sum((s - o) ** 2) / denom) if denom > 0.0 else float("nan")
    std_o = float(np.std(o))
    std_s = float(np.std(s))
    r = float(np.corrcoef(s, o)[0, 1]) if (std_o > 0.0 and std_s > 0.0) else float("nan")
    alpha = std_s / std_o if std_o > 0.0 else float("nan")
    beta = float(np.mean(s)) / mu_o if mu_o > 0.0 else float("nan")
    kge = (
        float(1.0 - math.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))
        if all(math.isfinite(x) for x in (r, alpha, beta))
        else float("nan")
    )
    q98 = float(np.quantile(o, 0.98))
    top2 = o >= q98
    denom_fhv = float(np.sum(o[top2]))
    fhv_pct = float(100.0 * np.sum(s[top2] - o[top2]) / denom_fhv) if denom_fhv > 0.0 else float("nan")
    return {"nse": nse, "kge": kge, "fhv_pct": fhv_pct}


def _load_gauge_names() -> dict[str, str]:
    out: dict[str, str] = {}
    name_file = ROOT / "data/external/camels_us/camels_name.txt"
    for ln in name_file.read_text(encoding="utf-8").splitlines()[1:]:
        parts = ln.strip().split(";")
        if len(parts) >= 3:
            out[parts[0].strip().zfill(8)] = parts[2].strip()
    return out


def main() -> int:
    code_check = verify_frozen_code_integrity()
    bs_doc = json.loads(
        (ROOT / "experiments/exp002_blind623_main_confirmation/results/basin_level_summaries.json").read_text(
            encoding="utf-8"
        )
    )
    mm_doc = json.loads(
        (ROOT / "experiments/exp002_blind623_main_confirmation/results/main_methods_table.json").read_text(
            encoding="utf-8"
        )
    )
    q99_doc = json.loads(
        (ROOT / "experiments/exp003_drought_windup_and_dualmiss_audit/results/q99_dualmiss_volume_audit.json").read_text(
            encoding="utf-8"
        )
    )

    basins_meta = bs_doc["basins"]
    basin_ids = sorted(basins_meta.keys())
    assert len(basin_ids) == 623
    parsed, _ = load_basins_from_vault(basin_ids)
    gauge_names = _load_gauge_names()

    skill_val_all = {"nse": [], "kge": [], "fhv_pct": []}
    skill_cal_all = {"nse": [], "kge": [], "fhv_pct": []}
    skill_val_tier = {t: {"nse": [], "kge": [], "fhv_pct": []} for t in TIERS}

    reg_acc: dict[str, dict[str, dict[str, list[float]]]] = {
        m: {
            t: {"hf95": [], "zh": [], "mean_w": [], "p95_w": [], "excess_hf95": [], "excess_all": []}
            for t in TIERS
        }
        for m in HEADLINE_METHODS
    }

    q99_ev_mm3: list[float] = []
    q99_ev_mm: list[float] = []
    q99_bs_mm3: list[float] = []
    q99_bs_mm: list[float] = []

    supp_slices: dict[str, dict[str, Any]] = {}
    supp_slice_specs = {
        "humid_02143040": ("02143040", "2012-04-01", "2012-06-29"),
        "snow_13310700": ("13310700", "2010-04-15", "2010-07-23"),
    }
    spec_by_bid = {bid: (skey, d0, d1) for skey, (bid, d0, d1) in supp_slice_specs.items()}

    max_hf95_parity_err = 0.0

    for bid in basin_ids:
        b = parsed[bid]
        tr = b["tier"]
        sv = _calc_lstm_skill(b["q_obs_val"], b["q_tilde_val"], b["valid_val"])
        sc_sk = _calc_lstm_skill(b["q_obs_cal"], b["q_tilde_cal"], b["valid_cal"])
        for k in ("nse", "kge", "fhv_pct"):
            skill_val_all[k].append(sv[k])
            skill_cal_all[k].append(sc_sk[k])
            skill_val_tier[tr][k].append(sv[k])

        vc_mask = b["valid_cal"]
        qo_cal_v = [x for x, v in zip(b["q_obs_cal"], vc_mask) if v]
        qt_cal_v = [x for x, v in zip(b["q_tilde_cal"], vc_mask) if v]
        p3_cal_v = [x for x, v in zip(b["p3_cal"], vc_mask) if v]
        m3_cal_v = [x for x, v in zip(b["m3_cal"], vc_mask) if v]
        gi = build_hydro_gates(qt_cal_v, p3_cal_v, m3_cal_v, b["q_tilde_val"], b["p3_val"], b["m3_val"])
        wcb, wvb = gi["wc_bin"], gi["we_bin"]
        vm = b["valid_val"]
        qo, qt, sc, q95, q99 = b["q_obs_val"], b["q_tilde_val"], b["scale"], b["cal_q95"], b["cal_q99"]

        cs = sorted(math.log(o + EPS_LOG) - math.log(q + EPS_LOG) for o, q in zip(qo_cal_v, qt_cal_v))
        q_bscp = empirical_quantile_sorted(cs, 1.0 - ALPHA_01)
        eb = math.exp(q_bscp)
        u_b = [
            max(0.0, (x + EPS_LOG) * eb - EPS_LOG) if (v and math.isfinite(x)) else float("nan")
            for x, v in zip(qt, vm)
        ]
        u_dt = run_dtaci(qo, qt, cs, valid_mask=vm)

        th0_020_raw = calibrate_offline_crc(qo_cal_v, qt_cal_v, sc, 0.02)
        th0 = max(0.0, th0_020_raw)
        th0_015_raw = calibrate_offline_crc(qo_cal_v, qt_cal_v, sc, 0.015)
        qo_g = [o for o, w in zip(qo_cal_v, wcb) if w > 0.0]
        qt_g = [q for q, w in zip(qt_cal_v, wcb) if w > 0.0]
        th1 = max(th0, calibrate_offline_crc(qo_g, qt_g, sc, 0.03)) if qo_g else th0
        th1_add = max(0.0, th1 - th0)
        th0_od = max(0.0, th0_015_raw)
        th1_od = max(th0_od, calibrate_offline_crc(qo_g, qt_g, sc, 0.02)) if qo_g else th0_od

        want_tr = bid in spec_by_bid
        u_db, st_db = run_db_ocsc_basin(
            qo, qt, wvb, sc, th0, th1, 0.02, 0.03,
            coupling="max_eq3", projected=True, envelope="piecewise_k1", valid_mask=vm, return_traces=want_tr,
        )
        u_add, _ = run_db_ocsc_basin(
            qo, qt, wvb, sc, th0, th1_add, 0.02, 0.03,
            coupling="add", projected=True, envelope="piecewise_k1", valid_mask=vm,
        )
        u_sb = run_sb_ocsc(qo, qt, sc, th0_015_raw, 0.015, valid_mask=vm)
        u_pid = run_pid_risk(qo, qt, sc, th0_020_raw, 0.02, valid_mask=vm)
        u_gpu = run_gated_pid(qo, qt, wvb, sc, th0, th1, 0.015, clamp_u_nonneg=False, valid_mask=vm)
        u_gpc = run_gated_pid(qo, qt, wvb, sc, th0, th1, 0.020, clamp_u_nonneg=True, valid_mask=vm)
        u_od = run_offline_dual_crc(qt, wvb, sc, th0_od, th1_od, valid_mask=vm)
        lb1_ce = max(0.0, calibrate_offline_crc(qo_cal_v, qt_cal_v, sc, 0.02, kappa=100.0))
        lg1_ce = max(lb1_ce, calibrate_offline_crc(qo_g, qt_g, sc, 0.03, kappa=100.0)) if qo_g else lb1_ce
        u_ce, _ = run_db_ocsc_basin(
            qo, qt, wvb, sc, lb1_ce, lg1_ce, 0.02, 0.03,
            coupling="max_eq3", projected=True, envelope="capped_exp_k20", valid_mask=vm,
        )

        u_map = {
            "db_ocsc_max": u_db,
            "db_ocsc_add": u_add,
            "sb_ocsc_0.015": u_sb,
            "pid_risk_0.020": u_pid,
            "gpid_unclamped_0.015": u_gpu,
            "gpid_clamped_0.020": u_gpc,
            "off_dual_0.015_0.020": u_od,
            "split_cp_basin": u_b,
            "dtaci_01": u_dt,
            "capped_exp_k20": u_ce,
        }

        for m, ua in u_map.items():
            ev = eval_basin(qo, qt, ua, wvb, sc, q95, q99, valid_mask=vm)
            if m == "db_ocsc_max" and ev["hf95"] is not None and basins_meta[bid]["hf95"] is not None:
                max_hf95_parity_err = max(max_hf95_parity_err, abs(ev["hf95"] - float(basins_meta[bid]["hf95"])))
            if ev["hf95"] is not None:
                reg_acc[m][tr]["hf95"].append(float(ev["hf95"]))
                reg_acc[m][tr]["zh"].append(float(ev["hf95_untruncated"]))
                ex_hf = [max(0.0, ua[i] - qo[i]) for i in range(len(qo)) if vm[i] and qo[i] > q95]
                reg_acc[m][tr]["excess_hf95"].append(float(sum(ex_hf) / len(ex_hf)))
            reg_acc[m][tr]["mean_w"].append(float(ev["mean_w"]))
            reg_acc[m][tr]["p95_w"].append(float(ev["p95_w"]))
            ex_all = [max(0.0, ua[i] - qo[i]) for i in range(len(qo)) if vm[i]]
            reg_acc[m][tr]["excess_all"].append(float(sum(ex_all) / len(ex_all)))

        dm_res = detect_dual_miss_q99_events(qo, u_db, wvb, q99, b["area_km2"], valid_mask=vm)
        if dm_res["n_events"] > 0:
            q99_bs_mm3.append(float(dm_res["total_deficit_mm3_primary"]))
            q99_bs_mm.append(float(sum(e["excess_mm_primary"] for e in dm_res["events"])))
            for e in dm_res["events"]:
                q99_ev_mm3.append(float(e["deficit_mm3_primary"]))
                q99_ev_mm.append(float(e["excess_mm_primary"]))

        if bid in spec_by_bid:
            skey, d0, d1 = spec_by_bid[bid]
            idxs = [i for i, d in enumerate(b["dates_val"]) if d0 <= d <= d1]
            ev_db = eval_basin(qo, qt, u_db, wvb, sc, q95, q99, valid_mask=vm)
            ev_sb = eval_basin(qo, qt, u_sb, wvb, sc, q95, q99, valid_mask=vm)
            ev_dt = eval_basin(qo, qt, u_dt, wvb, sc, q95, q99, valid_mask=vm)
            supp_slices[skey] = {
                "basin_id": bid,
                "gauge_name": gauge_names.get(bid, bid),
                "tier": tr,
                "huc_02": b["huc_02"],
                "area_km2": b["area_km2"],
                "cal_q95": q95,
                "cal_q99": q99,
                "scale": sc,
                "nse_val": sv["nse"],
                "kge_val": sv["kge"],
                "fhv_pct_val": sv["fhv_pct"],
                "full_record_db_hf95": ev_db["hf95"],
                "full_record_sb_hf95": ev_sb["hf95"],
                "full_record_dt_hf95": ev_dt["hf95"],
                "full_record_db_mean_w": ev_db["mean_w"],
                "full_record_sb_mean_w": ev_sb["mean_w"],
                "full_record_dt_mean_w": ev_dt["mean_w"],
                "dates": [b["dates_val"][i] for i in idxs],
                "q_obs": [qo[i] for i in idxs],
                "q_tilde": [qt[i] for i in idxs],
                "p3_mm": [b["p3_val"][i] for i in idxs],
                "w_bin": [wvb[i] for i in idxs],
                "u_db": [u_db[i] for i in idxs],
                "u_sb": [u_sb[i] for i in idxs],
                "u_pid": [u_pid[i] for i in idxs],
                "u_dt": [u_dt[i] for i in idxs],
                "lb_db": [st_db["lam_b_trace"][i] for i in idxs],
                "lg_db": [st_db["lam_g_trace"][i] for i in idxs],
            }

    # Exact parity checks against frozen exp002 & exp003 outputs
    assert max_hf95_parity_err < 1e-12, f"hf95 parity drift: {max_hf95_parity_err}"
    tot_mm3 = float(sum(q99_ev_mm3))
    sealed_tot_mm3 = float(q99_doc["methods"]["db_ocsc_max"]["total_deficit_mm3_primary"])
    assert abs(tot_mm3 - sealed_tot_mm3) < 1e-5, f"Q99 total Mm3 mismatch: {tot_mm3} vs {sealed_tot_mm3}"

    regime_summary: dict[str, Any] = {}
    for m in HEADLINE_METHODS:
        mt_m = mm_doc["main_table"][m]
        per_t: dict[str, Any] = {}
        for t in TIERS:
            ra = reg_acc[m][t]
            t_hf95 = mean_or_none(ra["hf95"])
            assert abs(float(t_hf95) - float(mt_m["tier_hf95"][t])) < 1e-10, f"Tier hf95 mismatch {m}/{t}"
            per_t[t] = {
                "n_basins_total": len(ra["mean_w"]),
                "n_basins_valid_hf95": len(ra["hf95"]),
                "hf95": t_hf95,
                "hf95_untruncated": mean_or_none(ra["zh"]),
                "mean_w": mean_or_none(ra["mean_w"]),
                "p95_w_p95": quantile_unsorted(ra["p95_w"], 0.95) if ra["p95_w"] else None,
                "excess_margin_hf95_mmd": mean_or_none(ra["excess_hf95"]),
                "excess_margin_all_mmd": mean_or_none(ra["excess_all"]),
            }
        regime_summary[m] = {
            "overall_hf95": mt_m["hf95"],
            "overall_zh": mt_m["hf95_untruncated"],
            "overall_mean_w": mt_m["mean_w"],
            "overall_excess_margin_hf95_mmd": mean_or_none(
                [x for t in TIERS for x in reg_acc[m][t]["excess_hf95"]]
            ),
            "by_tier": per_t,
        }

    summary_payload = {
        "schema": "hydro-diagnostics-summary/1.0",
        "read_only_provenance": {
            "frozen_code_verified": code_check["verified"],
            "max_hf95_parity_err_vs_exp002": max_hf95_parity_err,
            "q99_total_mm3_abs_diff_vs_exp003": abs(tot_mm3 - sealed_tot_mm3),
        },
        "upstream_lstm_skill": {
            "val_blind623": {k: _quantiles(skill_val_all[k]) for k in ("nse", "kge", "fhv_pct")},
            "cal_blind623": {k: _quantiles(skill_cal_all[k]) for k in ("nse", "kge", "fhv_pct")},
            "val_by_tier": {
                t: {k: _quantiles(skill_val_tier[t][k]) for k in ("nse", "kge", "fhv_pct")}
                for t in TIERS
            },
        },
        "q99_dualmiss_volume_db_ocsc": {
            "total_deficit_mm3_primary": tot_mm3,
            "per_event_primary_mm3": _quantiles(q99_ev_mm3),
            "per_event_primary_mm": _quantiles(q99_ev_mm),
            "per_basin_primary_mm3": _quantiles(q99_bs_mm3),
            "per_basin_primary_mm": _quantiles(q99_bs_mm),
        },
        "regime_breakdown": regime_summary,
        "representative_supp_hydrographs": {
            k: {kk: vv for kk, vv in v.items() if not isinstance(vv, list)}
            for k, v in supp_slices.items()
        },
    }

    out_summary = ROOT / "paper/data/hydro_diagnostics_summary.json"
    out_summary.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")

    slices_path = ROOT / "paper/data/plot_hydro_slices.json"
    slices_obj = json.loads(slices_path.read_text(encoding="utf-8"))
    for skey, sdata in supp_slices.items():
        slices_obj[skey] = sdata
    slices_path.write_text(json.dumps(slices_obj, indent=2) + "\n", encoding="utf-8")

    print(
        f"✓ Wrote {out_summary.relative_to(ROOT)} and updated {slices_path.relative_to(ROOT)} "
        f"(parity err={max_hf95_parity_err:.2e}, q99 diff={abs(tot_mm3 - sealed_tot_mm3):.2e})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
