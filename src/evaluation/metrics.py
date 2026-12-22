"""Basin-level and continental-level evaluation metrics + hydrological event detectors.

Computes core shortfall and width metrics while
adding exact untruncated decomposition (Z_t = ell_t + (Z_t - B)_+, sat_freq), invalid-day
handling, gap<=1 Q99 dual-miss event merging with physical Mm3 deficit volume, and
calibration-only DOY +/-15d deseasonalized 180-day drought-to-flood event detection.
"""
from __future__ import annotations

import datetime as dt
import math
from typing import Sequence

from src.ocsc.gates import quantile_unsorted


def mean_list(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def mean_or_none(xs: Sequence[float | None]) -> float | None:
    vals = [float(x) for x in xs if x is not None and math.isfinite(float(x))]
    return (sum(vals) / len(vals)) if vals else None


def eval_basin(
    q_obs: Sequence[float],
    q_tilde: Sequence[float],
    u_out: Sequence[float],
    w_val: Sequence[float],
    scale: float,
    cal_q95: float,
    cal_q99: float,
    b_cap: float = 1.0,
    mask: Sequence[bool] | None = None,
    valid_mask: Sequence[bool] | None = None,
    return_widths: bool = False,
) -> dict:
    """Evaluate one basin trajectory with strict null/inestimable on empty support + sufficient stats.

    Contract compliance (Supplementary Section S2):
      - Any day with valid_mask[i] == False or non-finite q_obs/q_tilde/u_out/w_val or q_obs < 0
        is excluded from all denominators and support counts.
      - Empty high-flow sets (n_hf95 == 0, n_hf99 == 0), zero gated support (sum_w == 0),
        zero ungated/missed sets, or zero valid days return None (null / inestimable), not 0.0.
      - Exact sufficient sums/counts (hf95_sum, hf95_z_sum, n_hf95, gated_loss_sum, gated_w_sum,
        w_sum, n_valid) and optional daily widths_list enable exact concatenated-trajectory WY
        block bootstrap without averaging annual summaries.
    """
    inv_s = 1.0 / scale
    T = len(q_obs)
    eff_valid = [False] * T
    losses = [0.0] * T
    z_unclipped = [0.0] * T
    sat_flags = [0] * T
    tail_res = [0.0] * T

    for i in range(T):
        if valid_mask is not None and not valid_mask[i]:
            continue
        qo_i, qt_i, u_i, w_i = q_obs[i], q_tilde[i], u_out[i], w_val[i]
        if not (
            math.isfinite(qo_i)
            and qo_i >= 0.0
            and math.isfinite(qt_i)
            and math.isfinite(u_i)
            and math.isfinite(w_i)
        ):
            continue
        eff_valid[i] = True
        d = qo_i - u_i
        if d <= 0.0:
            losses[i] = 0.0
            z_unclipped[i] = 0.0
        else:
            z = d * inv_s
            z_unclipped[i] = z
            if z > b_cap:
                losses[i] = b_cap
                sat_flags[i] = 1
                tail_res[i] = z - b_cap
            else:
                losses[i] = z

    sum_l, sum_wl, sum_w = 0.0, 0.0, 0.0
    sum_z, sum_tail = 0.0, 0.0
    sum_sat = 0
    sum_width = 0.0
    ungated_l: list[float] = []
    missed_hf95_l: list[float] = []
    post_miss_next3_l: list[float] = []
    hf95_l: list[float] = []
    hf95_z: list[float] = []
    hf95_sat: list[int] = []
    hf95_tail: list[float] = []
    hf99_l: list[float] = []
    hf99_z: list[float] = []
    widths: list[float] = []
    cov, cnt = 0, 0
    max_w: float | None = None

    for i in range(T):
        if not eff_valid[i]:
            continue
        if mask is not None and not mask[i]:
            continue
        cnt += 1
        qo, qt, u, w, l_i = q_obs[i], q_tilde[i], u_out[i], w_val[i], losses[i]
        z_i, t_i, s_i = z_unclipped[i], tail_res[i], sat_flags[i]
        if qo <= u:
            cov += 1
        sum_l += l_i
        sum_wl += w * l_i
        sum_w += w
        sum_z += z_i
        sum_tail += t_i
        sum_sat += s_i
        wd = u - qt
        if wd < 0.0:
            wd = 0.0
        if max_w is None or wd > max_w:
            max_w = wd
        sum_width += wd
        widths.append(wd)
        if w == 0.0:
            ungated_l.append(l_i)
            if qo > cal_q95:
                missed_hf95_l.append(l_i)
            if any(
                (i - k >= 0)
                and eff_valid[i - k]
                and (w_val[i - k] == 0.0)
                and (losses[i - k] > 0.05)
                for k in (1, 2, 3)
            ):
                post_miss_next3_l.append(l_i)
        if qo > cal_q95:
            hf95_l.append(l_i)
            hf95_z.append(z_i)
            hf95_sat.append(s_i)
            hf95_tail.append(t_i)
        if qo > cal_q99:
            hf99_l.append(l_i)
            hf99_z.append(z_i)

    n_hf95 = len(hf95_l)
    n_hf99 = len(hf99_l)
    out = {
        "n_valid": cnt,
        "n_hf95": n_hf95,
        "n_hf99": n_hf99,
        "n_missed_hf95": len(missed_hf95_l),
        "n_post_miss_rec3": len(post_miss_next3_l),
        "hf95_sum": sum(hf95_l),
        "hf95_z_sum": sum(hf95_z),
        "gated_loss_sum": sum_wl,
        "gated_w_sum": sum_w,
        "w_sum": sum_width,
        "uncond": (sum_l / cnt) if cnt > 0 else None,
        "uncond_untruncated": (sum_z / cnt) if cnt > 0 else None,
        "uncond_sat_freq": (sum_sat / cnt) if cnt > 0 else None,
        "uncond_tail_residual": (sum_tail / cnt) if cnt > 0 else None,
        "gated": (sum_wl / sum_w) if sum_w > 0.0 else None,
        "ungated": mean_or_none(ungated_l),
        "missed_hf95": mean_or_none(missed_hf95_l),
        "post_miss_rec3": mean_or_none(post_miss_next3_l),
        "hf95": (sum(hf95_l) / n_hf95) if n_hf95 > 0 else None,
        "hf95_untruncated": (sum(hf95_z) / n_hf95) if n_hf95 > 0 else None,
        "hf95_sat_freq": (sum(hf95_sat) / n_hf95) if n_hf95 > 0 else None,
        "hf95_tail_residual": (sum(hf95_tail) / n_hf95) if n_hf95 > 0 else None,
        "hf99": (sum(hf99_l) / n_hf99) if n_hf99 > 0 else None,
        "hf99_untruncated": (sum(hf99_z) / n_hf99) if n_hf99 > 0 else None,
        "mean_w": (sum_width / cnt) if cnt > 0 else None,
        "p95_w": quantile_unsorted(widths, 0.95) if cnt > 0 else None,
        "p99_w": quantile_unsorted(widths, 0.99) if cnt > 0 else None,
        "max_w": max_w,
        "cov": (cov / cnt) if cnt > 0 else None,
    }
    if return_widths:
        out["widths_list"] = widths
    return out


def summarize_basins(
    per_basin: dict[str, dict],
    basin_tiers: dict[str, str],
    alpha_gate_ref: float = 0.03,
    legacy_zero_fill_submetrics: bool = False,
) -> dict:
    tiers = ("dry", "semi_arid", "humid", "snow")
    tier_hf95 = {
        tr: mean_or_none([per_basin[b]["hf95"] for b, t in basin_tiers.items() if t == tr and b in per_basin])
        for tr in tiers
    }
    tier_uncond = {
        tr: mean_or_none([per_basin[b]["uncond"] for b, t in basin_tiers.items() if t == tr and b in per_basin])
        for tr in tiers
    }
    vals = list(per_basin.values())
    g_vals = [v["gated"] for v in vals if v.get("gated") is not None]
    p95_vals = [v["p95_w"] for v in vals if v.get("p95_w") is not None]
    p99_vals = [v["p99_w"] for v in vals if v.get("p99_w") is not None]
    max_w_vals = [v["max_w"] for v in vals if v.get("max_w") is not None]
    valid_thf = [v for v in tier_hf95.values() if v is not None]
    valid_tunc = [v for v in tier_uncond.values() if v is not None]

    def _sub(key: str) -> float | None:
        if legacy_zero_fill_submetrics and key in ("missed_hf95", "post_miss_rec3", "hf99"):
            return mean_list([0.0 if v.get(key) is None else float(v[key]) for v in vals])
        return mean_or_none([v.get(key) for v in vals])

    return {
        "uncond": mean_or_none([v.get("uncond") for v in vals]),
        "uncond_untruncated": mean_or_none([v.get("uncond_untruncated") for v in vals]),
        "uncond_sat_freq": mean_or_none([v.get("uncond_sat_freq") for v in vals]),
        "uncond_tail_residual": mean_or_none([v.get("uncond_tail_residual") for v in vals]),
        "gated": mean_or_none(g_vals),
        "ungated": mean_or_none([v.get("ungated") for v in vals]),
        "missed_hf95": _sub("missed_hf95"),
        "post_miss_rec3": _sub("post_miss_rec3"),
        "hf95": mean_or_none([v.get("hf95") for v in vals]),
        "hf95_untruncated": mean_or_none([v.get("hf95_untruncated") for v in vals]),
        "hf95_sat_freq": mean_or_none([v.get("hf95_sat_freq") for v in vals]),
        "hf95_tail_residual": mean_or_none([v.get("hf95_tail_residual") for v in vals]),
        "hf99": _sub("hf99"),
        "hf99_untruncated": mean_or_none([v.get("hf99_untruncated") for v in vals]),
        "tier_hf95_range": (max(valid_thf) - min(valid_thf)) if valid_thf else None,
        "worst_tier_R_max": max(valid_thf) if valid_thf else None,
        "tier_uncond_range": (max(valid_tunc) - min(valid_tunc)) if valid_tunc else None,
        "mean_w": mean_or_none([v.get("mean_w") for v in vals]),
        "p95_w_mean": mean_or_none(p95_vals),
        "p95_w_p95": quantile_unsorted(p95_vals, 0.95) if p95_vals else None,
        "p99_w_p95": quantile_unsorted(p99_vals, 0.95) if p99_vals else None,
        "single_day_max_w": max(max_w_vals) if max_w_vals else None,
        "gated_p90_basin": quantile_unsorted(g_vals, 0.90) if g_vals else None,
        "gated_max_basin": max(g_vals) if g_vals else None,
        "gated_exceed_1p5x_frac": mean_or_none([1.0 if g > 1.5 * alpha_gate_ref else 0.0 for g in g_vals]),
        "cov": mean_or_none([v.get("cov") for v in vals]),
        "tier_hf95": tier_hf95,
    }


def detect_dual_miss_q99_events(
    q_obs: Sequence[float],
    u_out: Sequence[float],
    w_val: Sequence[float],
    cal_q99: float,
    area_km2: float | None,
    valid_mask: Sequence[bool] | None = None,
) -> dict:
    """Detect Q99 dual-miss events merging gaps <= 1 day (t_{k+1} - t_k <= 2).

    Primary volume V_deficit (Mm3) sums 1e-3 * area_km2 * (Q_t - U_t)_+ strictly over
    D_t == 1 days within each event; inclusive-span volume is also reported for sensitivity.
    """
    dm_indices = [
        t
        for t in range(len(q_obs))
        if (valid_mask is None or valid_mask[t]) and (w_val[t] == 0.0) and (q_obs[t] > cal_q99)
    ]
    if not dm_indices:
        return {
            "n_dual_miss_days": 0,
            "n_events": 0,
            "events": [],
            "total_deficit_mm3_primary": None,
            "total_deficit_mm3_inclusive": None,
        }

    events: list[dict] = []
    cur = [dm_indices[0]]
    for idx in dm_indices[1:]:
        if idx - cur[-1] <= 2:
            cur.append(idx)
        else:
            events.append({"dm_days": cur})
            cur = [idx]
    events.append({"dm_days": cur})

    total_prim = 0.0
    total_incl = 0.0
    for ev in events:
        days = ev["dm_days"]
        start_i, end_i = days[0], days[-1]
        exc_prim = sum(max(0.0, q_obs[t] - u_out[t]) for t in days)
        exc_incl = sum(
            max(0.0, q_obs[t] - u_out[t])
            for t in range(start_i, end_i + 1)
            if (valid_mask is None or valid_mask[t])
        )
        ev["start_idx"] = start_i
        ev["end_idx"] = end_i
        ev["duration_span_days"] = end_i - start_i + 1
        ev["n_dm_days"] = len(days)
        ev["excess_mm_primary"] = exc_prim
        ev["excess_mm_inclusive"] = exc_incl
        if area_km2 is not None and area_km2 > 0.0:
            v_p = 1e-3 * area_km2 * exc_prim
            v_i = 1e-3 * area_km2 * exc_incl
            ev["deficit_mm3_primary"] = v_p
            ev["deficit_mm3_inclusive"] = v_i
            total_prim += v_p
            total_incl += v_i
        else:
            ev["deficit_mm3_primary"] = None
            ev["deficit_mm3_inclusive"] = None

    return {
        "n_dual_miss_days": len(dm_indices),
        "n_events": len(events),
        "events": events,
        "total_deficit_mm3_primary": total_prim if (area_km2 is not None and area_km2 > 0.0) else None,
        "total_deficit_mm3_inclusive": total_incl if (area_km2 is not None and area_km2 > 0.0) else None,
    }


def detect_drought_to_flood_events(
    dates_all: Sequence[str],
    prcp_all: Sequence[float],
    splits_all: Sequence[str],
    q_obs_eval: Sequence[float],
    cal_q95: float,
    valid_eval_mask: Sequence[bool] | None = None,
) -> dict:
    """Detect meteorological drought-to-flood transition events & non-drought comparators.

    Follows the evaluation protocol (Supplementary Section S2):
      - 180-day trailing precipitation sum P_180
      - Calibration-only (split == 'cal') DOY +/- 15d circular climatology (mu, std >= 1e-6)
      - Drought episode: >= 60 consecutive valid days with z < -1.0
      - Transition flood: first high-flow day (Q_t > cal_q95) within 1..180 days after episode end
      - Non-drought comparator: high-flow days (Q_t > cal_q95) with z >= -0.5 and no drought
        ending within the prior 180 days.
    """
    n = len(dates_all)
    p180 = [math.nan] * n
    run_sum = 0.0
    for i in range(n):
        run_sum += prcp_all[i]
        if i >= 180:
            run_sum -= prcp_all[i - 180]
        if i >= 179:
            p180[i] = run_sum

    doys = [dt.date.fromisoformat(d).timetuple().tm_yday for d in dates_all]
    cal_by_doy: dict[int, list[float]] = {d: [] for d in range(1, 367)}
    for i in range(n):
        if splits_all[i] == "cal" and not math.isnan(p180[i]):
            cal_by_doy[doys[i]].append(p180[i])

    clim_mu: dict[int, float] = {}
    clim_sd: dict[int, float] = {}
    for d in range(1, 367):
        vals: list[float] = []
        for off in range(-15, 16):
            dd = ((d - 1 + off) % 366) + 1
            vals.extend(cal_by_doy[dd])
        if vals:
            mu = sum(vals) / len(vals)
            var = sum((x - mu) ** 2 for x in vals) / max(len(vals) - 1, 1)
            clim_mu[d] = mu
            clim_sd[d] = max(math.sqrt(var), 1e-6)
        else:
            clim_mu[d] = 0.0
            clim_sd[d] = 1.0

    z_all = [
        math.nan if math.isnan(p180[i]) else (p180[i] - clim_mu[doys[i]]) / clim_sd[doys[i]]
        for i in range(n)
    ]

    # Map eval indices into full timeline
    eval_full_idx = [i for i in range(n) if splits_all[i] != "cal"]
    # Identify drought episodes ending in or overlapping eval
    episodes: list[tuple[int, int]] = []
    streak_start: int | None = None
    for i in range(n):
        if not math.isnan(z_all[i]) and z_all[i] < -1.0:
            if streak_start is None:
                streak_start = i
        else:
            if streak_start is not None and (i - streak_start) >= 60:
                episodes.append((streak_start, i - 1))
            streak_start = None
    if streak_start is not None and (n - streak_start) >= 60:
        episodes.append((streak_start, n - 1))

    full_to_eval = {fi: ei for ei, fi in enumerate(eval_full_idx)}
    transition_eval_days: list[int] = []
    recent_drought_end = [False] * n
    for _, end_i in episodes:
        for j in range(end_i + 1, min(n, end_i + 181)):
            recent_drought_end[j] = True
        for j in range(end_i + 1, min(n, end_i + 181)):
            if j in full_to_eval:
                ei = full_to_eval[j]
                if (valid_eval_mask is None or valid_eval_mask[ei]) and q_obs_eval[ei] > cal_q95:
                    transition_eval_days.append(ei)
                    break

    non_drought_eval_days: list[int] = []
    for ei, fi in enumerate(eval_full_idx):
        if valid_eval_mask is not None and not valid_eval_mask[ei]:
            continue
        if q_obs_eval[ei] > cal_q95 and (not math.isnan(z_all[fi])) and z_all[fi] >= -0.5 and (not recent_drought_end[fi]):
            non_drought_eval_days.append(ei)

    return {
        "n_drought_episodes": len(episodes),
        "transition_eval_days": sorted(set(transition_eval_days)),
        "non_drought_eval_days": non_drought_eval_days,
    }
