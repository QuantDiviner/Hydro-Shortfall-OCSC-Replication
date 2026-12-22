"""Frozen piecewise-Lipschitz log-linear envelope and bounded shortfall decomposition.

Implements the continuous piecewise log-linear safety-margin envelope (Eq. 1, Section 3.1).
"""
from __future__ import annotations

import math

EPS_LOG: float = 0.01
C0_SCALE: float = 0.05
ALPHA_01: float = 0.10
EXP_CAP: float = 20.0


def upper_bound_u(
    q_tilde: float,
    theta: float,
    scale: float,
    kappa: float = 1.0,
    eps: float = EPS_LOG,
) -> float:
    """Continuous piecewise-Lipschitz upper safety bound U_t(theta).

    - theta <= 0:  max(0, q_tilde + scale * theta)   (explicit negative continuation)
    - 0 < theta <= kappa: (q_tilde + eps) * exp(min(theta, 20)) - eps
    - theta > kappa:      (q_tilde + eps) * exp(min(kappa, 20)) - eps + scale * (theta - kappa)
    """
    if theta <= 0.0:
        val = q_tilde + scale * theta
        return val if val > 0.0 else 0.0
    if theta <= kappa:
        return (q_tilde + eps) * math.exp(theta if theta < EXP_CAP else EXP_CAP) - eps
    return (q_tilde + eps) * math.exp(kappa if kappa < EXP_CAP else EXP_CAP) - eps + scale * (theta - kappa)


def capped_exp_k20_u(
    q_tilde: float,
    theta: float,
    scale: float,
    eps: float = EPS_LOG,
) -> float:
    """Pure exponential ablation with floating-point cap EXP_CAP=20.0 (capped_exp_k20).

    Equivalent to upper_bound_u(..., kappa=100.0) for all theta <= 20.0, with explicit
    cap-hit tracking in callers.
    """
    if theta <= 0.0:
        val = q_tilde + scale * theta
        return val if val > 0.0 else 0.0
    return (q_tilde + eps) * math.exp(theta if theta < EXP_CAP else EXP_CAP) - eps


def bounded_shortfall_loss(
    q_obs: float,
    u_val: float,
    scale: float,
    b_cap: float = 1.0,
) -> float:
    """Bounded normalized excess shortfall ell_t = min((q_obs - u_val)_+ / scale, b_cap)."""
    d = q_obs - u_val
    if d <= 0.0:
        return 0.0
    z = d / scale
    return b_cap if z > b_cap else z


def untruncated_decomposition(
    q_obs: float,
    u_val: float,
    scale: float,
    b_cap: float = 1.0,
) -> tuple[float, float, float, int]:
    """Return exact identity components (Z_t, ell_t, tail_residual=(Z_t-B)_+, saturated_flag).

    Satisfies Z_t == ell_t + tail_residual identically.
    """
    d = q_obs - u_val
    if d <= 0.0:
        return 0.0, 0.0, 0.0, 0
    z = d / scale
    if z > b_cap:
        return z, b_cap, z - b_cap, 1
    return z, z, 0.0, 0
