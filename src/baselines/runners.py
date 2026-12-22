"""Frozen baseline implementations:
  1. Literature-faithful baselines:
     - Split CP (global & per-basin)
     - Offline CRC & Offline Dual-CRC (Angelopoulos et al., 2024)
     - ACI (Gibbs & Candes, 2021)
     - DtACI Alg. 2 (Gibbs & Candes, 2024)
     - AgACI Alg. 1 BOA (Zaffran et al., 2022)
     - Rolling Risk Control original unprojected multi-risk algorithm (Feldman et al., 2023 Sec. 3.3)
  2. Common-component architecture-matched baselines (shared envelope, scale, warm-start, info set):
     - SB-OCSC (single-budget projected OCSC)
     - Conformal PID (bounded-loss tan-integrator, Angelopoulos et al., 2023)
     - Gated-Scorecaster Conformal PID (unclamped / clamped / clamped_loose)
     - Rolling historical residual recalibration (windowed causal CRC)

Uses deterministic scalar loop ordering for reproducible floating-point replay.
All runners accept optional valid_mask (skipping state updates and emitting NaN on invalid days
while preserving bit-exact 0.0 parity on all-valid trajectories).
"""
from __future__ import annotations

import bisect
import math
from typing import Sequence

from src.ocsc.db_ocsc import calibrate_offline_crc
from src.ocsc.envelope import ALPHA_01, EPS_LOG, EXP_CAP, upper_bound_u


def empirical_quantile_sorted(sorted_arr: Sequence[float], q: float) -> float:
    n = len(sorted_arr)
    if n == 0:
        return 0.0
    if q <= 0.0:
        return float(sorted_arr[0])
    if q >= 1.0:
        return float(sorted_arr[-1])
    idx = int(math.ceil(q * n)) - 1
    if idx < 0:
        idx = 0
    elif idx >= n:
        idx = n - 1
    return float(sorted_arr[idx])


def run_aci_logspace(
    q_obs: Sequence[float],
    q_tilde: Sequence[float],
    q0_log: float,
    alpha_01: float = ALPHA_01,
    eta_log: float = 0.05,
    valid_mask: Sequence[bool] | None = None,
) -> list[float]:
    T = len(q_obs)
    u_out = [0.0] * T
    q_cur = q0_log
    exp, isfinite = math.exp, math.isfinite
    for t in range(T):
        qo = q_obs[t]
        qt = q_tilde[t]
        if (valid_mask is not None and not valid_mask[t]) or not (isfinite(qo) and qo >= 0.0 and isfinite(qt)):
            u_out[t] = float("nan")
            continue
        u_t = (qt + EPS_LOG) * exp(q_cur if q_cur < EXP_CAP else EXP_CAP) - EPS_LOG
        u_out[t] = u_t if u_t > 0.0 else 0.0
        q_cur += eta_log * ((1.0 if qo > u_out[t] else 0.0) - alpha_01)
    return u_out


def run_dtaci(
    q_obs: Sequence[float],
    q_tilde: Sequence[float],
    cal_scores_sorted: Sequence[float],
    alpha_01: float = ALPHA_01,
    valid_mask: Sequence[bool] | None = None,
) -> list[float]:
    """DtACI Alg. 2 (Gibbs & Candes, 2024)."""
    gammas = (0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128)
    k = len(gammas)
    I_len = 500.0
    sigma = 1.0 / (2.0 * I_len)
    eta = math.sqrt(3.0 / I_len) * math.sqrt(
        (math.log(k * I_len) + 2.0) / (((1.0 - alpha_01) ** 2) * (alpha_01 ** 2))
    )
    weights = [1.0 / k] * k
    alphas = [alpha_01] * k
    n_cal = len(cal_scores_sorted)
    max_cal = cal_scores_sorted[-1] if n_cal > 0 else 0.0
    T = len(q_obs)
    u_out = [0.0] * T
    log, exp, bl, isfinite = math.log, math.exp, bisect.bisect_left, math.isfinite
    for t in range(T):
        qo = q_obs[t]
        qt = q_tilde[t]
        if (valid_mask is not None and not valid_mask[t]) or not (isfinite(qo) and qo >= 0.0 and isfinite(qt)):
            u_out[t] = float("nan")
            continue
        abar = sum(weights[i] * alphas[i] for i in range(k))
        s_thr = max_cal if abar <= 0.0 else empirical_quantile_sorted(cal_scores_sorted, 1.0 - abar)
        u_t = (qt + EPS_LOG) * exp(s_thr if s_thr < 14.0 else 14.0) - EPS_LOG
        u_out[t] = u_t if u_t > 0.0 else 0.0
        s_t = log(qo + EPS_LOG) - log(qt + EPS_LOG)
        beta_t = (n_cal - bl(cal_scores_sorted, s_t)) / n_cal if n_cal > 0 else 0.0
        w_bar = [0.0] * k
        W_bar = 0.0
        for i in range(k):
            d = beta_t - alphas[i]
            pin = alpha_01 * d - (d if d < 0.0 else 0.0)
            wb = weights[i] * exp(-eta * pin)
            w_bar[i] = wb
            W_bar += wb
        if W_bar <= 1e-300:
            weights = [1.0 / k] * k
        else:
            invW = 1.0 / W_bar
            keep, bm = 1.0 - sigma, sigma / k
            for i in range(k):
                weights[i] = keep * (w_bar[i] * invW) + bm
        for i in range(k):
            ai = alphas[i]
            if ai <= 0.0:
                ei = 0.0
            elif ai >= 1.0:
                ei = 1.0
            else:
                ei = 1.0 if s_t > empirical_quantile_sorted(cal_scores_sorted, 1.0 - ai) else 0.0
            alphas[i] = ai + gammas[i] * (alpha_01 - ei)
    return u_out


def run_agaci(
    q_obs: Sequence[float],
    q_tilde: Sequence[float],
    cal_scores_sorted: Sequence[float],
    scale: float,
    alpha_01: float = ALPHA_01,
    valid_mask: Sequence[bool] | None = None,
) -> list[float]:
    """AgACI Alg. 1 BOA (Zaffran et al., 2022)."""
    gammas = (0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128)
    k = len(gammas)
    alphas = [alpha_01] * k
    max_cal = cal_scores_sorted[-1] if len(cal_scores_sorted) > 0 else 0.0
    T = len(q_obs)
    u_out = [0.0] * T
    L_b, V_b, E_b, eta_b, w_b = [0.0] * k, [1e-6] * k, [1e-6] * k, [1.0] * k, [1.0 / k] * k
    log_k, inv_s = math.log(k), 1.0 / scale
    exp, log, sqrt, isfinite = math.exp, math.log, math.sqrt, math.isfinite
    for t in range(T):
        y_t = q_obs[t]
        qt = q_tilde[t]
        if (valid_mask is not None and not valid_mask[t]) or not (isfinite(y_t) and y_t >= 0.0 and isfinite(qt)):
            u_out[t] = float("nan")
            continue
        ue = [0.0] * k
        for i in range(k):
            ai = alphas[i]
            s_thr = max_cal if ai <= 0.0 else empirical_quantile_sorted(cal_scores_sorted, 1.0 - ai)
            uk = (qt + EPS_LOG) * exp(s_thr if s_thr < 14.0 else 14.0) - EPS_LOG
            ue[i] = uk if uk > 0.0 else 0.0
        u_t = sum(w_b[i] * ue[i] for i in range(k))
        u_out[t] = u_t
        g_t = -(1.0 - alpha_01) if y_t > u_t else alpha_01
        lw = [0.0] * k
        mlw = -1e300
        for i in range(k):
            li = g_t * (ue[i] - u_t) * inv_s
            li = 10.0 if li > 10.0 else (-10.0 if li < -10.0 else li)
            V_b[i] += li * li
            ali = abs(li)
            if ali > E_b[i]:
                E_b[i] = ali
            ep = eta_b[i]
            e1, e2 = 0.5 / E_b[i], sqrt(log_k / V_b[i])
            en = e1 if e1 < e2 else e2
            eta_b[i] = en
            L_b[i] += li + ep * li * li
            v = log(en if en > 1e-12 else 1e-12) - en * L_b[i]
            lw[i] = v
            if v > mlw:
                mlw = v
        ex = [exp(lw[i] - mlw if lw[i] - mlw > -60.0 else -60.0) for i in range(k)]
        se = 1.0 / sum(ex)
        for i in range(k):
            w_b[i] = ex[i] * se
            alphas[i] += gammas[i] * (alpha_01 - (1.0 if y_t > ue[i] else 0.0))
    return u_out


def run_sb_ocsc(
    q_obs: Sequence[float],
    q_tilde: Sequence[float],
    scale: float,
    theta_init: float,
    alpha: float,
    eta_base: float = 0.05,
    kappa: float = 1.0,
    b_cap: float = 1.0,
    valid_mask: Sequence[bool] | None = None,
) -> list[float]:
    T = len(q_obs)
    u_out = [0.0] * T
    lam = theta_init if theta_init > 0.0 else 0.0
    inv_s, exp_k, exp, isfinite = 1.0 / scale, math.exp(kappa if kappa < EXP_CAP else EXP_CAP), math.exp, math.isfinite
    for t in range(T):
        qo = q_obs[t]
        qt = q_tilde[t]
        if (valid_mask is not None and not valid_mask[t]) or not (isfinite(qo) and qo >= 0.0 and isfinite(qt)):
            u_out[t] = float("nan")
            continue
        u_t = (
            ((qt + EPS_LOG) * exp(lam if lam < EXP_CAP else EXP_CAP) - EPS_LOG)
            if lam <= kappa
            else ((qt + EPS_LOG) * exp_k - EPS_LOG + scale * (lam - kappa))
        )
        u_out[t] = u_t
        d = qo - u_t
        l_t = 0.0 if d <= 0.0 else (b_cap if d * inv_s > b_cap else d * inv_s)
        nxt = lam + eta_base * (l_t - alpha)
        lam = nxt if nxt > 0.0 else 0.0
    return u_out


def run_pid_risk(
    q_obs: Sequence[float],
    q_tilde: Sequence[float],
    scale: float,
    theta_init: float,
    alpha: float,
    eta_p: float = 0.05,
    k_i: float = 1.5,
    kappa: float = 1.0,
    b_cap: float = 1.0,
    valid_mask: Sequence[bool] | None = None,
) -> list[float]:
    T = len(q_obs)
    u_out = [0.0] * T
    q_p = theta_init if theta_init > 0.0 else 0.0
    err_sum = 0.0
    n_seen = 0
    inv_s, exp_k, exp, tan, log, isfinite = (
        1.0 / scale,
        math.exp(kappa if kappa < EXP_CAP else EXP_CAP),
        math.exp,
        math.tan,
        math.log,
        math.isfinite,
    )
    for t in range(T):
        qo = q_obs[t]
        qt = q_tilde[t]
        if (valid_mask is not None and not valid_mask[t]) or not (isfinite(qo) and qo >= 0.0 and isfinite(qt)):
            u_out[t] = float("nan")
            continue
        z = err_sum * log(n_seen + 2.0) / ((n_seen + 1.0) * 0.5)
        n_seen += 1
        z = 1.48 if z > 1.48 else (-1.48 if z < -1.48 else z)
        th = q_p + k_i * tan(z)
        if th < 0.0:
            th = 0.0
        u_t = (
            ((qt + EPS_LOG) * exp(th if th < EXP_CAP else EXP_CAP) - EPS_LOG)
            if th <= kappa
            else ((qt + EPS_LOG) * exp_k - EPS_LOG + scale * (th - kappa))
        )
        u_out[t] = u_t
        d = qo - u_t
        l_t = 0.0 if d <= 0.0 else (b_cap if d * inv_s > b_cap else d * inv_s)
        err_sum += l_t - alpha
        nxt = q_p + eta_p * (l_t - alpha)
        q_p = nxt if nxt > 0.0 else 0.0
    return u_out


def run_gated_pid(
    q_obs: Sequence[float],
    q_tilde: Sequence[float],
    w_val: Sequence[float],
    scale: float,
    th0_cal: float,
    th1_cal: float,
    alpha: float,
    eta_p: float = 0.05,
    k_i: float = 1.5,
    clamp_u_nonneg: bool = False,
    kappa: float = 1.0,
    b_cap: float = 1.0,
    valid_mask: Sequence[bool] | None = None,
) -> list[float]:
    """Same-info-set Gated-Scorecaster Conformal PID (q_hat_t = th0 + w_t*(th1-th0))."""
    T = len(q_obs)
    u_out = [0.0] * T
    u_p = 0.0
    err_sum = 0.0
    n_seen = 0
    inv_s, exp_k, exp, tan, log, isfinite = (
        1.0 / scale,
        math.exp(kappa if kappa < EXP_CAP else EXP_CAP),
        math.exp,
        math.tan,
        math.log,
        math.isfinite,
    )
    delta_th = th1_cal - th0_cal
    for t in range(T):
        qo = q_obs[t]
        qt = q_tilde[t]
        wt = w_val[t]
        if (valid_mask is not None and not valid_mask[t]) or not (
            isfinite(qo) and qo >= 0.0 and isfinite(qt) and isfinite(wt)
        ):
            u_out[t] = float("nan")
            continue
        q_hat_t = th0_cal + wt * delta_th
        z = err_sum * log(n_seen + 2.0) / ((n_seen + 1.0) * 0.5)
        n_seen += 1
        z = 1.48 if z > 1.48 else (-1.48 if z < -1.48 else z)
        u_ctrl = u_p + k_i * tan(z)
        if clamp_u_nonneg and u_ctrl < 0.0:
            u_ctrl = 0.0
        th = q_hat_t + u_ctrl
        if th < 0.0:
            th = 0.0
        u_t = (
            ((qt + EPS_LOG) * exp(th if th < EXP_CAP else EXP_CAP) - EPS_LOG)
            if th <= kappa
            else ((qt + EPS_LOG) * exp_k - EPS_LOG + scale * (th - kappa))
        )
        u_out[t] = u_t
        d = qo - u_t
        l_t = 0.0 if d <= 0.0 else (b_cap if d * inv_s > b_cap else d * inv_s)
        err_sum += l_t - alpha
        u_p += eta_p * (l_t - alpha)
        if clamp_u_nonneg and u_p < 0.0:
            u_p = 0.0
    return u_out


def run_offline_dual_crc(
    q_tilde_eval: Sequence[float],
    w_eval: Sequence[float],
    scale: float,
    t0: float,
    t1: float,
    kappa: float = 1.0,
    valid_mask: Sequence[bool] | None = None,
) -> list[float]:
    isfinite = math.isfinite
    out: list[float] = []
    for t, (x, w) in enumerate(zip(q_tilde_eval, w_eval)):
        if (valid_mask is not None and not valid_mask[t]) or not (isfinite(x) and isfinite(w)):
            out.append(float("nan"))
        else:
            out.append(upper_bound_u(x, t0 + w * (t1 - t0), scale, kappa=kappa))
    return out


def run_rolling_rc_original(
    q_obs: Sequence[float],
    q_tilde: Sequence[float],
    scale: float,
    theta_init: float,
    alpha_risk: float = 0.02,
    alpha_cov: float = ALPHA_01,
    eta_risk: float = 0.05,
    eta_cov: float = 0.05,
    kappa: float = 1.0,
    b_cap: float = 1.0,
    valid_mask: Sequence[bool] | None = None,
) -> list[float]:
    """Literature-faithful original Rolling Risk Control (Feldman et al., 2023 Sec. 3.3).

    Maintains two UNGATED, UNPROJECTED scalar thresholds (risk channel + 0-1 miscoverage
    channel) aggregated via max(theta_1, theta_2) with constant step sizes (no exogenous
    active-support gating, explicitly distinguished from our gated unprojected ablations
    p6_explicit_unproj / p6_eq3_unproj).
    """
    T = len(q_obs)
    u_out = [0.0] * T
    th_r = theta_init
    th_c = theta_init
    inv_s, isfinite = 1.0 / scale, math.isfinite
    for t in range(T):
        qo = q_obs[t]
        qt = q_tilde[t]
        if (valid_mask is not None and not valid_mask[t]) or not (isfinite(qo) and qo >= 0.0 and isfinite(qt)):
            u_out[t] = float("nan")
            continue
        th = th_r if th_r >= th_c else th_c
        u_t = upper_bound_u(qt, th, scale, kappa=kappa)
        u_out[t] = u_t
        d = qo - u_t
        l_t = 0.0 if d <= 0.0 else (b_cap if d * inv_s > b_cap else d * inv_s)
        e_t = 1.0 if qo > u_t else 0.0
        th_r += eta_risk * (l_t - alpha_risk)
        th_c += eta_cov * (e_t - alpha_cov)
    return u_out


def run_rolling_residual_recal(
    q_obs_cal: Sequence[float],
    q_tilde_cal: Sequence[float],
    q_obs_eval: Sequence[float],
    q_tilde_eval: Sequence[float],
    scale: float,
    alpha_target: float = 0.02,
    window_days: int = 365,
    recal_stride: int = 30,
    kappa: float = 1.0,
    b_cap: float = 1.0,
    valid_mask_cal: Sequence[bool] | None = None,
    valid_mask: Sequence[bool] | None = None,
) -> list[float]:
    """Strictly causal rolling historical residual recalibration baseline (windowed CRC).

    Recalibrates offline CRC every `recal_stride` valid days on the trailing `window_days` of
    strictly past valid (q_obs, q_tilde) observations (seeded from the tail of calibration split).
    """
    isfinite = math.isfinite
    if valid_mask_cal is not None:
        cal_pairs = [
            (qo, qt)
            for qo, qt, vc in zip(q_obs_cal, q_tilde_cal, valid_mask_cal)
            if vc and isfinite(qo) and qo >= 0.0 and isfinite(qt)
        ]
    else:
        cal_pairs = [
            (qo, qt)
            for qo, qt in zip(q_obs_cal, q_tilde_cal)
            if isfinite(qo) and qo >= 0.0 and isfinite(qt)
        ]
    hist_qo = [p[0] for p in cal_pairs[-window_days:]]
    hist_qt = [p[1] for p in cal_pairs[-window_days:]]
    th = max(0.0, calibrate_offline_crc(hist_qo, hist_qt, scale, alpha_target, kappa=kappa, b_cap=b_cap))
    T = len(q_obs_eval)
    u_out = [0.0] * T
    n_seen = 0
    for t in range(T):
        qo = q_obs_eval[t]
        qt = q_tilde_eval[t]
        if (valid_mask is not None and not valid_mask[t]) or not (isfinite(qo) and qo >= 0.0 and isfinite(qt)):
            u_out[t] = float("nan")
            continue
        if n_seen > 0 and (n_seen % recal_stride == 0):
            th = max(
                0.0,
                calibrate_offline_crc(
                    hist_qo[-window_days:], hist_qt[-window_days:], scale, alpha_target, kappa=kappa, b_cap=b_cap
                ),
            )
        u_out[t] = upper_bound_u(qt, th, scale, kappa=kappa)
        hist_qo.append(qo)
        hist_qt.append(qt)
        n_seen += 1
    return u_out
