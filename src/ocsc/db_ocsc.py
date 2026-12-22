"""Dual-Budget Online Conformal Shortfall Control (DB-OCSC).

Frozen production entrypoint: src/ocsc/db_ocsc.py::run_db_ocsc_basin
Implements the core dual-budget online controller (Section 3.1-3.2 of the manuscript).
"""
from __future__ import annotations

import math
from typing import Sequence

from .envelope import EPS_LOG, EXP_CAP, capped_exp_k20_u, upper_bound_u


def calibrate_offline_crc(
    q_obs_cal: Sequence[float],
    q_tilde_cal: Sequence[float],
    scale: float,
    alpha_target: float,
    kappa: float = 1.0,
    b_cap: float = 1.0,
    bisect_iters: int = 38,
) -> float:
    """Empirical causal calibration-period conformal risk control bisection solver."""
    n = len(q_obs_cal)
    if n == 0:
        return 0.0
    lo, hi = -0.5, 20.0
    inv_scale = 1.0 / scale
    exp_k = math.exp(kappa if kappa < EXP_CAP else EXP_CAP)
    for _ in range(bisect_iters):
        mid = 0.5 * (lo + hi)
        s_loss = 0.0
        if mid <= 0.0:
            shift = scale * mid
            for qo, qt in zip(q_obs_cal, q_tilde_cal):
                u = qt + shift
                if u < 0.0:
                    u = 0.0
                d = qo - u
                if d > 0.0:
                    v = d * inv_scale
                    s_loss += b_cap if v > b_cap else v
        elif mid <= kappa:
            em = math.exp(mid if mid < EXP_CAP else EXP_CAP)
            for qo, qt in zip(q_obs_cal, q_tilde_cal):
                u = (qt + EPS_LOG) * em - EPS_LOG
                d = qo - u
                if d > 0.0:
                    v = d * inv_scale
                    s_loss += b_cap if v > b_cap else v
        else:
            add = scale * (mid - kappa)
            for qo, qt in zip(q_obs_cal, q_tilde_cal):
                u = (qt + EPS_LOG) * exp_k - EPS_LOG + add
                d = qo - u
                if d > 0.0:
                    v = d * inv_scale
                    s_loss += b_cap if v > b_cap else v
        r_hat = s_loss / n
        if (n / (n + 1.0)) * r_hat + b_cap / (n + 1.0) <= alpha_target:
            hi = mid
        else:
            lo = mid
    return hi


def run_db_ocsc_basin(
    q_obs: Sequence[float],
    q_tilde: Sequence[float],
    w_val: Sequence[float],
    scale: float,
    lam_b1: float,
    lam_g1: float,
    alpha_base: float = 0.02,
    alpha_gate: float = 0.03,
    eta_base: float = 0.05,
    eta_gate: float = 0.10,
    coupling: str = "max_eq3",
    projected: bool = True,
    kappa: float = 1.0,
    b_cap: float = 1.0,
    envelope: str = "piecewise_k1",
    valid_mask: Sequence[bool] | None = None,
    return_traces: bool = False,
) -> tuple[list[float], dict]:
    """Run unified Dual-Budget OCSC on a single basin trajectory.

    Supports:
      - coupling='max_eq3':      theta_t = max(lam_b, w_t * lam_g)
      - coupling='max_explicit': theta_t = lam_b if w_t == 0 else max(lam_b, lam_g)
      - coupling='add':          theta_t = lam_b + w_t * lam_g
      - projected=True|False:    lower projection [.]_+ onto R_{>=0}
      - envelope='piecewise_k1' | 'capped_exp_k20'
      - valid_mask: optional per-day validity boolean; invalid days skip state updates
        and are excluded from pathwise shortfall ledger support counts N_b, N_g (Eq. 5).
    """
    T = len(q_obs)
    u_out = [0.0] * T
    lam_b = max(0.0, lam_b1) if projected else lam_b1
    lam_g = max(0.0, lam_g1) if projected else lam_g1
    lam_b_init = lam_b
    lam_g_init = lam_g
    lam_b_min, lam_b_max = lam_b, lam_b
    lam_g_min, lam_g_max = lam_g, lam_g
    inv_s = 1.0 / scale
    half = T // 2
    lam_b_mid, lam_g_mid = lam_b, lam_g
    neg_windup_days = 0
    exp_cap_hits = 0
    n_valid = 0
    sum_rb = 0.0
    sum_rg = 0.0
    sum_l = 0.0
    sum_wl = 0.0
    sum_w = 0.0
    gate_dom_days = 0
    active_days = 0

    lam_b_trace = [0.0] * (T + 1) if return_traces else None
    lam_g_trace = [0.0] * (T + 1) if return_traces else None
    rb_trace = [0.0] * T if return_traces else None
    rg_trace = [0.0] * T if return_traces else None
    if return_traces:
        lam_b_trace[0] = lam_b
        lam_g_trace[0] = lam_g

    use_capped_exp = envelope == "capped_exp_k20"
    if envelope not in ("piecewise_k1", "capped_exp_k20"):
        raise ValueError(f"Unknown envelope: {envelope!r}")

    for t in range(T):
        if t == half:
            lam_b_mid, lam_g_mid = lam_b, lam_g
        if valid_mask is not None and not valid_mask[t]:
            u_out[t] = float("nan")
            if return_traces:
                lam_b_trace[t + 1] = lam_b
                lam_g_trace[t + 1] = lam_g
                rb_trace[t] = 0.0
                rg_trace[t] = 0.0
            continue

        n_valid += 1
        if lam_b < -0.5:
            neg_windup_days += 1
        wt = w_val[t]
        if wt > 0.0:
            active_days += 1
            if wt * lam_g > lam_b:
                gate_dom_days += 1

        if coupling == "max_eq3":
            wg = wt * lam_g
            th = lam_b if lam_b >= wg else wg
        elif coupling == "max_explicit":
            th = (lam_b if lam_b >= lam_g else lam_g) if wt > 0.0 else lam_b
        elif coupling == "add":
            th = lam_b + wt * lam_g
        else:
            raise ValueError(f"Unknown coupling: {coupling!r}")

        if th >= EXP_CAP:
            exp_cap_hits += 1

        if use_capped_exp:
            u_t = capped_exp_k20_u(q_tilde[t], th, scale, eps=EPS_LOG)
        else:
            u_t = upper_bound_u(q_tilde[t], th, scale, kappa=kappa, eps=EPS_LOG)
        u_out[t] = u_t

        d = q_obs[t] - u_t
        l_t = 0.0 if d <= 0.0 else (b_cap if d * inv_s > b_cap else d * inv_s)
        sum_l += l_t
        sum_wl += wt * l_t
        sum_w += wt

        nb = lam_b + eta_base * (l_t - alpha_base)
        ng = lam_g + eta_gate * wt * (l_t - alpha_gate)
        if projected:
            rb = -nb if nb < 0.0 else 0.0
            rg = -ng if ng < 0.0 else 0.0
            lam_b = 0.0 if nb < 0.0 else nb
            lam_g = 0.0 if ng < 0.0 else ng
        else:
            rb = 0.0
            rg = 0.0
            lam_b = nb
            lam_g = ng

        sum_rb += rb
        sum_rg += rg
        if return_traces:
            lam_b_trace[t + 1] = lam_b
            lam_g_trace[t + 1] = lam_g
            rb_trace[t] = rb
            rg_trace[t] = rg

        if lam_b < lam_b_min:
            lam_b_min = lam_b
        if lam_b > lam_b_max:
            lam_b_max = lam_b
        if lam_g < lam_g_min:
            lam_g_min = lam_g
        if lam_g > lam_g_max:
            lam_g_max = lam_g

    # Exact pathwise shortfall ledger residuals over valid days (Eq. 5; <1e-12)
    uncond_mean = sum_l / n_valid if n_valid > 0 else 0.0
    uncond_rhs_exact = alpha_base + (lam_b - lam_b_init - sum_rb) / (eta_base * n_valid) if n_valid > 0 else 0.0
    uncond_slack = (lam_b - lam_b_init) / (eta_base * n_valid) if n_valid > 0 else 0.0
    gated_mean = sum_wl / sum_w if sum_w > 0.0 else 0.0
    gated_rhs_exact = alpha_gate + (lam_g - lam_g_init - sum_rg) / (eta_gate * sum_w) if sum_w > 0.0 else 0.0
    gated_slack = (lam_g - lam_g_init) / (eta_gate * sum_w) if sum_w > 0.0 else 0.0

    state = {
        "n_valid_days": n_valid,
        "lam_b_init": lam_b_init,
        "lam_g_init": lam_g_init,
        "lam_b_mid": lam_b_mid,
        "lam_g_mid": lam_g_mid,
        "lam_b_final": lam_b,
        "lam_g_final": lam_g,
        "lam_b_min": lam_b_min,
        "lam_b_max": lam_b_max,
        "lam_g_min": lam_g_min,
        "lam_g_max": lam_g_max,
        "sum_rb": sum_rb,
        "sum_rg": sum_rg,
        "neg_windup_frac": (neg_windup_days / n_valid) if n_valid > 0 else 0.0,
        "exp_cap_hit_rate": (exp_cap_hits / n_valid) if n_valid > 0 else 0.0,
        "active_frac": (active_days / n_valid) if n_valid > 0 else 0.0,
        "gate_dominance_rate": (gate_dom_days / n_valid) if n_valid > 0 else 0.0,
        "gate_dominance_given_active": (gate_dom_days / active_days) if active_days > 0 else 0.0,
        "layer_a_uncond_identity_err": abs(uncond_mean - uncond_rhs_exact),
        "layer_a_gated_identity_err": abs(gated_mean - gated_rhs_exact) if sum_w > 0.0 else 0.0,
        "uncond_slack": uncond_slack,
        "gated_slack": gated_slack,
        "uncond_bound": alpha_base + uncond_slack,
        "gated_bound": alpha_gate + gated_slack,
    }
    if return_traces:
        state["lam_b_trace"] = lam_b_trace
        state["lam_g_trace"] = lam_g_trace
        state["rb_trace"] = rb_trace
        state["rg_trace"] = rg_trace
    return u_out, state
