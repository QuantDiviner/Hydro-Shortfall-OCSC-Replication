"""Strict causal meteorological proxies and active-support hydrological gates."""
from __future__ import annotations

import math
import random
from typing import Sequence


def quantile_unsorted(xs: Sequence[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    n = len(s)
    if q <= 0.0:
        return float(s[0])
    if q >= 1.0:
        return float(s[-1])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    frac = pos - lo
    return float(s[lo] * (1.0 - frac) + s[hi] * frac)


def compute_causal_proxies(
    prcp: Sequence[float],
    tmax: Sequence[float],
    swe: Sequence[float],
) -> tuple[list[float], list[float]]:
    """Compute strictly causal 3-day precipitation (P_3d) and snowmelt (M_3d) proxies.

    Matches the calibration-period causal quantile gate definition (Eq. 3, Section 3.2).
    """
    n = len(prcp)
    p3_list = [0.0] * n
    m3_list = [0.0] * n
    swe0 = swe[0] if n > 0 else 0.0
    for i in range(n):
        p0 = prcp[i]
        p1 = prcp[i - 1] if i >= 1 else 0.0
        p2 = prcp[i - 2] if i >= 2 else 0.0
        p3_list[i] = p0 + p1 + p2
        swe_prev = swe[i - 3] if i >= 3 else swe0
        m3_list[i] = (swe_prev - swe[i]) if (tmax[i] > 0.0 and swe_prev > swe[i]) else 0.0
    return p3_list, m3_list


def build_hydro_gates(
    q_tilde_cal: Sequence[float],
    p3_cal: Sequence[float],
    m3_cal: Sequence[float],
    q_tilde_eval: Sequence[float],
    p3_eval: Sequence[float],
    m3_eval: Sequence[float],
) -> dict:
    """Build calibration-fitted binary (w_act=1) and soft hydrological union gates plus diagnostics."""
    q85 = quantile_unsorted(q_tilde_cal, 0.85)
    p90 = quantile_unsorted(p3_cal, 0.90)
    pos_melt = [m for m in m3_cal if m > 0.0]
    zero_snow_guarded = len(pos_melt) < 30
    m85 = quantile_unsorted(pos_melt, 0.85) if not zero_snow_guarded else float("inf")

    def _eval(qts: Sequence[float], p3s: Sequence[float], m3s: Sequence[float]):
        w_bin: list[float] = []
        w_soft: list[float] = []
        comp_q: list[int] = []
        comp_p: list[int] = []
        comp_m: list[int] = []
        for qt, p3, m3 in zip(qts, p3s, m3s):
            cq = qt >= q85
            cp = (p3 >= p90) and (p3 > 0.0)
            cm = (m3 >= m85) and (m3 > 0.0)
            comp_q.append(1 if cq else 0)
            comp_p.append(1 if cp else 0)
            comp_m.append(1 if cm else 0)
            w_bin.append(1.0 if (cq or cp or cm) else 0.0)
            if cq:
                w_soft.append(1.0)
            elif cm:
                w_soft.append(0.75)
            elif cp:
                w_soft.append(0.5)
            else:
                w_soft.append(0.0)
        return w_bin, w_soft, comp_q, comp_p, comp_m

    wc_bin, wc_soft, _, _, _ = _eval(q_tilde_cal, p3_cal, m3_cal)
    we_bin, we_soft, cq_e, cp_e, cm_e = _eval(q_tilde_eval, p3_eval, m3_eval)
    return {
        "wc_bin": wc_bin,
        "we_bin": we_bin,
        "wc_soft": wc_soft,
        "we_soft": we_soft,
        "eval_comp_q": cq_e,
        "eval_comp_p": cp_e,
        "eval_comp_m": cm_e,
        "thresholds": {
            "q85": q85,
            "p90": p90,
            "m85": None if math.isinf(m85) else m85,
            "pos_melt_cal_count": len(pos_melt),
            "zero_snow_guarded": zero_snow_guarded,
        },
    }


def build_fixed_seasonal_gate(
    dates_cal: Sequence[str],
    q_obs_cal: Sequence[float],
    dates_eval: Sequence[str],
    target_rate: float,
) -> list[float]:
    """Fixed calendar-month seasonal gate activating top high-flow months matching target_rate."""
    month_sum: dict[int, float] = {m: 0.0 for m in range(1, 13)}
    month_cnt: dict[int, int] = {m: 0 for m in range(1, 13)}
    for dt, q in zip(dates_cal, q_obs_cal):
        m = int(dt[5:7])
        month_sum[m] += q
        month_cnt[m] += 1
    ranked = sorted(
        range(1, 13),
        key=lambda m: (month_sum[m] / month_cnt[m]) if month_cnt[m] > 0 else 0.0,
        reverse=True,
    )
    k_months = max(1, min(12, int(round(target_rate * 12.0))))
    active_months = set(ranked[:k_months])
    return [1.0 if int(dt[5:7]) in active_months else 0.0 for dt in dates_eval]


def build_random_seasonal_gate(
    dates_eval: Sequence[str],
    w_ref_eval: Sequence[float],
    seed: int = 42,
) -> list[float]:
    """Equal-activation-rate month-stratified random permutation of reference gate w_ref_eval."""
    rng = random.Random(seed)
    by_month: dict[int, list[int]] = {}
    for idx, dt in enumerate(dates_eval):
        m = int(dt[5:7])
        by_month.setdefault(m, []).append(idx)
    out = [0.0] * len(w_ref_eval)
    for idxs in by_month.values():
        vals = [w_ref_eval[i] for i in idxs]
        rng.shuffle(vals)
        for i, v in zip(idxs, vals):
            out[i] = v
    return out
