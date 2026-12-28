"""Stateful operational streaming controller and checkpoint persistence for DB-OCSC.

Provides a pure Python standard-library incremental controller (`OnlineShortfallController`)
for real-time or delayed-telemetry daily gauge assimilation and multi-day forecast lead-time
workflows. Delegates envelope evaluation, bounded shortfall accounting, and offline calibration
bisection directly to the core `envelope`, `gates`, and `db_ocsc` routines so that sequential
step-by-step execution matches batch replay to IEEE-754 floating-point precision (<1e-15).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from .db_ocsc import calibrate_offline_crc
from .envelope import (
    C0_SCALE,
    EPS_LOG,
    EXP_CAP,
    bounded_shortfall_loss,
    capped_exp_k20_u,
    untruncated_decomposition,
    upper_bound_u,
)
from .gates import compute_causal_proxies, quantile_unsorted

CHECKPOINT_SCHEMA = "hydro-shortfall-ocsc-checkpoint/1.1"


@dataclass(frozen=True, slots=True)
class CalibrationArtifact:
    """Immutable per-watershed calibration thresholds and controller hyperparameters."""

    basin_id: str
    scale: float
    cal_q95: float
    cal_q85_pred: float
    cal_p90_p3d: float
    cal_m85_m3d: float | None
    zero_snow_guarded: bool
    lam_b_init: float
    lam_g_init: float
    alpha_base: float = 0.02
    alpha_gate: float = 0.03
    eta_base: float = 0.05
    eta_gate: float = 0.10
    kappa: float = 1.0
    b_cap: float = 1.0
    coupling: str = "max_eq3"
    projected: bool = True
    envelope: str = "piecewise_k1"
    delay_days: int = 0
    n_cal_valid: int = 0
    n_cal_active: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "basin_id": self.basin_id,
            "scale": float(self.scale),
            "cal_q95": float(self.cal_q95),
            "cal_q85_pred": float(self.cal_q85_pred),
            "cal_p90_p3d": float(self.cal_p90_p3d),
            "cal_m85_m3d": None if self.cal_m85_m3d is None else float(self.cal_m85_m3d),
            "zero_snow_guarded": bool(self.zero_snow_guarded),
            "lam_b_init": float(self.lam_b_init),
            "lam_g_init": float(self.lam_g_init),
            "alpha_base": float(self.alpha_base),
            "alpha_gate": float(self.alpha_gate),
            "eta_base": float(self.eta_base),
            "eta_gate": float(self.eta_gate),
            "kappa": float(self.kappa),
            "b_cap": float(self.b_cap),
            "coupling": str(self.coupling),
            "projected": bool(self.projected),
            "envelope": str(self.envelope),
            "delay_days": int(self.delay_days),
            "n_cal_valid": int(self.n_cal_valid),
            "n_cal_active": int(self.n_cal_active),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CalibrationArtifact:
        m85_raw = data.get("cal_m85_m3d")
        return cls(
            basin_id=str(data.get("basin_id", "default_basin")),
            scale=float(data["scale"]),
            cal_q95=float(data["cal_q95"]),
            cal_q85_pred=float(data["cal_q85_pred"]),
            cal_p90_p3d=float(data["cal_p90_p3d"]),
            cal_m85_m3d=None if m85_raw is None else float(m85_raw),
            zero_snow_guarded=bool(data["zero_snow_guarded"]),
            lam_b_init=float(data["lam_b_init"]),
            lam_g_init=float(data["lam_g_init"]),
            alpha_base=float(data.get("alpha_base", 0.02)),
            alpha_gate=float(data.get("alpha_gate", 0.03)),
            eta_base=float(data.get("eta_base", 0.05)),
            eta_gate=float(data.get("eta_gate", 0.10)),
            kappa=float(data.get("kappa", 1.0)),
            b_cap=float(data.get("b_cap", 1.0)),
            coupling=str(data.get("coupling", "max_eq3")),
            projected=bool(data.get("projected", True)),
            envelope=str(data.get("envelope", "piecewise_k1")),
            delay_days=int(data.get("delay_days", 0)),
            n_cal_valid=int(data.get("n_cal_valid", 0)),
            n_cal_active=int(data.get("n_cal_active", 0)),
        )


@dataclass(frozen=True, slots=True)
class StepResult:
    """Per-step operational output emitted by `OnlineShortfallController`."""

    step_index: int
    upper_bound: float
    margin_width: float
    q_tilde: float
    w_gate: float
    theta_eff: float
    lam_b_issued: float
    lam_g_issued: float
    lam_b_next: float
    lam_g_next: float
    assimilated_step_index: int | None
    assimilated_loss: float | None
    valid_forecast: bool
    assimilated_valid_obs: bool


class OnlineShortfallController:
    """Constant-memory O(d+1) stateful controller for real-time & delayed streamflow assimilation.

    Supports two operational workflows:
      1. Split forecast/assimilation lifecycle:
         - Call `predict_bound(...)` at forecast issuance time on day `t` to obtain `U_t` before
           realized streamflow is observed.
         - Call `assimilate(q_obs_lagged, ...)` when the gauge observation for day `t - delay_days`
           arrives to advance `(lam_b, lam_g)`.
      2. Unified daily cycle:
         - Call `step(q_tilde_t, q_obs_t_or_lagged, ...)` once per calendar day.

    Checkpointing via `to_state_dict()` / `from_state_dict()` serializes all floating-point states,
    the 3-day forcing history window, and the `O(d+1)` delayed-observation ring buffer so daily
    scheduled workflows resume with zero numerical drift.
    """

    def __init__(
        self,
        calibration: CalibrationArtifact,
        *,
        initial_prcp_tail: Sequence[float] = (),
        initial_swe_tail: Sequence[float] = (),
    ) -> None:
        if calibration.scale <= 0.0 or not math.isfinite(calibration.scale):
            raise ValueError(f"Calibration scale must be positive and finite, got {calibration.scale!r}")
        if calibration.delay_days < 0:
            raise ValueError(f"delay_days must be >= 0, got {calibration.delay_days!r}")
        if calibration.coupling not in ("max_eq3", "max_explicit", "add"):
            raise ValueError(f"Unsupported coupling mode: {calibration.coupling!r}")
        if calibration.envelope not in ("piecewise_k1", "capped_exp_k20"):
            raise ValueError(f"Unsupported envelope mode: {calibration.envelope!r}")

        self.calibration = calibration
        proj = calibration.projected
        self._lam_b = max(0.0, calibration.lam_b_init) if proj else float(calibration.lam_b_init)
        self._lam_g = max(0.0, calibration.lam_g_init) if proj else float(calibration.lam_g_init)
        self._lam_b_init = self._lam_b
        self._lam_g_init = self._lam_g
        self._lam_b_min = self._lam_b
        self._lam_b_max = self._lam_b
        self._lam_g_min = self._lam_g
        self._lam_g_max = self._lam_g

        # Rolling 3-day causal hydrometeorological forcing buffers (O(1) memory)
        self._prcp_hist: deque[float] = deque((float(x) for x in initial_prcp_tail[-2:]), maxlen=2)
        self._swe_hist: deque[float] = deque((float(x) for x in initial_swe_tail[-3:]), maxlen=3)
        self._first_swe: float | None = float(initial_swe_tail[0]) if len(initial_swe_tail) > 0 else None

        # O(d+1) pending forecast ring buffer mapping step_index -> issued metadata
        self._pending_slots: dict[int, dict[str, Any]] = {}
        self._step_cursor: int = 0
        self._awaiting_assimilation_for_cursor: bool = False

        # Pathwise ledger & finite-window risk diagnostic accumulators
        self._n_valid_issued: int = 0
        self._n_assimilated: int = 0
        self._active_issued_days: int = 0
        self._gate_dom_days: int = 0
        self._neg_windup_days: int = 0
        self._exp_cap_hits: int = 0
        self._sum_l_assim: float = 0.0
        self._sum_wl_assim: float = 0.0
        self._sum_w_assim: float = 0.0
        self._sum_rb: float = 0.0
        self._sum_rg: float = 0.0
        self._r_max_empirical: float = 0.0

    @classmethod
    def from_calibration(
        cls,
        q_obs_cal: Sequence[float],
        q_tilde_cal: Sequence[float],
        *,
        prcp_cal: Sequence[float] | None = None,
        tmax_cal: Sequence[float] | None = None,
        swe_cal: Sequence[float] | None = None,
        p3_cal: Sequence[float] | None = None,
        m3_cal: Sequence[float] | None = None,
        valid_mask_cal: Sequence[bool] | None = None,
        basin_id: str = "default_basin",
        alpha_base: float = 0.02,
        alpha_gate: float = 0.03,
        eta_base: float = 0.05,
        eta_gate: float = 0.10,
        kappa: float = 1.0,
        b_cap: float = 1.0,
        coupling: str = "max_eq3",
        projected: bool = True,
        envelope: str = "piecewise_k1",
        delay_days: int = 0,
        c0_scale: float = C0_SCALE,
        scale_quantile_method: str = "gates",
    ) -> OnlineShortfallController:
        """Calibrate thresholds and warm-start states causally from historical calibration records."""
        n = len(q_obs_cal)
        if len(q_tilde_cal) != n:
            raise ValueError("q_obs_cal and q_tilde_cal must have identical lengths")
        if n == 0:
            raise ValueError("Calibration series cannot be empty")

        if p3_cal is None or m3_cal is None:
            if prcp_cal is None:
                prcp_cal = [0.0] * n
            if tmax_cal is None:
                tmax_cal = [0.0] * n
            if swe_cal is None:
                swe_cal = [0.0] * n
            if not (len(prcp_cal) == n and len(tmax_cal) == n and len(swe_cal) == n):
                raise ValueError("prcp_cal, tmax_cal, and swe_cal must match q_obs_cal length")
            p3_full, m3_full = compute_causal_proxies(prcp_cal, tmax_cal, swe_cal)
        else:
            if len(p3_cal) != n or len(m3_cal) != n:
                raise ValueError("p3_cal and m3_cal must match q_obs_cal length")
            p3_full = [float(x) for x in p3_cal]
            m3_full = [float(x) for x in m3_cal]

        qo_v: list[float] = []
        qt_v: list[float] = []
        p3_v: list[float] = []
        m3_v: list[float] = []

        for i in range(n):
            if valid_mask_cal is not None:
                ok = bool(valid_mask_cal[i])
            else:
                qo_i = float(q_obs_cal[i])
                qt_i = float(q_tilde_cal[i])
                ok = (
                    math.isfinite(qo_i)
                    and qo_i >= 0.0
                    and math.isfinite(qt_i)
                    and math.isfinite(p3_full[i])
                    and math.isfinite(m3_full[i])
                )
            if ok:
                qo_v.append(float(q_obs_cal[i]))
                qt_raw = float(q_tilde_cal[i])
                qt_v.append(qt_raw if qt_raw > 0.0 else 0.0)
                p3_v.append(float(p3_full[i]))
                m3_v.append(float(m3_full[i]))

        if not qo_v:
            raise ValueError("No valid calibration days available after applying observation/forcing validity mask")

        if scale_quantile_method == "linear":
            # Matches numpy.quantile(..., 0.95) linear interpolation when desired
            s_qo = sorted(qo_v)
            pos = 0.95 * (len(s_qo) - 1)
            lo_idx = int(math.floor(pos))
            hi_idx = min(len(s_qo) - 1, lo_idx + 1)
            frac = pos - lo_idx
            cal_q95 = s_qo[lo_idx] + frac * (s_qo[hi_idx] - s_qo[lo_idx])
        else:
            cal_q95 = quantile_unsorted(qo_v, 0.95)
        scale = cal_q95 + float(c0_scale)

        q85 = quantile_unsorted(qt_v, 0.85)
        p90 = quantile_unsorted(p3_v, 0.90)
        pos_m = [m for m in m3_v if m > 0.0]
        zero_snow = len(pos_m) < 30
        m85: float | None = None if zero_snow else quantile_unsorted(m3_v, 0.85)
        m85_eff = float("inf") if m85 is None else m85

        wc_bin = [
            1.0
            if (qt >= q85) or (p >= p90 and p > 0.0) or (m >= m85_eff and m > 0.0)
            else 0.0
            for qt, p, m in zip(qt_v, p3_v, m3_v)
        ]
        qo_g = [o for o, w in zip(qo_v, wc_bin) if w > 0.0]
        qt_g = [q for q, w in zip(qt_v, wc_bin) if w > 0.0]

        kap_cal = 100.0 if envelope == "capped_exp_k20" else kappa
        th0 = max(
            0.0,
            calibrate_offline_crc(
                qo_v, qt_v, scale, alpha_base, kappa=kap_cal, b_cap=b_cap
            ),
        )
        if qo_g:
            th1_raw = calibrate_offline_crc(
                qo_g, qt_g, scale, alpha_gate, kappa=kap_cal, b_cap=b_cap
            )
            th1 = max(th0, th1_raw)
        else:
            # Empty-active-set warm-start fallback
            th1 = th0

        lam_b1 = th0
        lam_g1 = th1 if coupling != "add" else max(0.0, th1 - lam_b1)

        art = CalibrationArtifact(
            basin_id=basin_id,
            scale=scale,
            cal_q95=cal_q95,
            cal_q85_pred=q85,
            cal_p90_p3d=p90,
            cal_m85_m3d=m85,
            zero_snow_guarded=zero_snow,
            lam_b_init=lam_b1,
            lam_g_init=lam_g1,
            alpha_base=alpha_base,
            alpha_gate=alpha_gate,
            eta_base=eta_base,
            eta_gate=eta_gate,
            kappa=kappa,
            b_cap=b_cap,
            coupling=coupling,
            projected=projected,
            envelope=envelope,
            delay_days=delay_days,
            n_cal_valid=len(qo_v),
            n_cal_active=len(qo_g),
        )

        prcp_tail = list(prcp_cal[-2:]) if prcp_cal is not None else []
        swe_tail = list(swe_cal[-3:]) if swe_cal is not None else []
        return cls(art, initial_prcp_tail=prcp_tail, initial_swe_tail=swe_tail)

    @property
    def lam_b(self) -> float:
        return self._lam_b

    @property
    def lam_g(self) -> float:
        return self._lam_g

    @property
    def step_cursor(self) -> int:
        return self._step_cursor

    def compute_gate_from_forcings(
        self,
        q_tilde_t: float,
        prcp_t: float,
        tmax_t: float = 0.0,
        swe_t: float = 0.0,
    ) -> tuple[float, bool]:
        """Advance rolling 3-day forcing window by 1 day and evaluate binary gate `w_t`."""
        sw_val = float(swe_t)
        pr_val = float(prcp_t)
        tm_val = float(tmax_t)
        qt_fin = math.isfinite(q_tilde_t)

        if self._first_swe is None:
            self._first_swe = sw_val

        p3_t = pr_val + sum(self._prcp_hist)
        swe_prev3 = self._swe_hist[0] if len(self._swe_hist) == 3 else self._first_swe
        assert swe_prev3 is not None

        forcing_ok = (
            qt_fin
            and math.isfinite(pr_val)
            and math.isfinite(tm_val)
            and math.isfinite(sw_val)
            and math.isfinite(p3_t)
            and math.isfinite(swe_prev3)
        )
        m3_t = max(0.0, swe_prev3 - sw_val) if (forcing_ok and tm_val > 0.0) else (
            0.0 if forcing_ok else float("nan")
        )

        self._prcp_hist.append(pr_val)
        self._swe_hist.append(sw_val)

        if not forcing_ok:
            return 0.0, False

        qt_nonneg = q_tilde_t if q_tilde_t > 0.0 else 0.0
        cal = self.calibration
        m85_eff = float("inf") if cal.cal_m85_m3d is None else cal.cal_m85_m3d
        cq = qt_nonneg >= cal.cal_q85_pred
        cp = (p3_t >= cal.cal_p90_p3d) and (p3_t > 0.0)
        cm = (m3_t >= m85_eff) and (m3_t > 0.0)
        return (1.0 if (cq or cp or cm) else 0.0), True

    def predict_bound(
        self,
        q_tilde_t: float,
        *,
        w_t: float | None = None,
        prcp_t: float | None = None,
        tmax_t: float = 0.0,
        swe_t: float = 0.0,
        is_valid: bool = True,
    ) -> dict[str, Any]:
        """Issue causal upper safety bound `U_t` for the current day prior to observing `Q_t`."""
        t = self._step_cursor
        cal = self.calibration

        if w_t is None:
            if prcp_t is None:
                raise ValueError("Either precomputed `w_t` or daily `prcp_t` must be supplied")
            wt_val, forcing_ok = self.compute_gate_from_forcings(
                q_tilde_t, prcp_t=prcp_t, tmax_t=tmax_t, swe_t=swe_t
            )
            step_valid = bool(is_valid and forcing_ok)
        else:
            wt_val = float(w_t)
            step_valid = bool(is_valid and math.isfinite(q_tilde_t) and math.isfinite(wt_val))

        lam_b_cur = self._lam_b
        lam_g_cur = self._lam_g

        if not step_valid:
            self._pending_slots[t] = {
                "u_t": float("nan"),
                "q_tilde": float("nan"),
                "w_t": 0.0,
                "valid_forecast": False,
                "lam_b_issued": lam_b_cur,
                "lam_g_issued": lam_g_cur,
                "theta_eff": float("nan"),
            }
            self._awaiting_assimilation_for_cursor = True
            return {
                "step_index": t,
                "upper_bound": float("nan"),
                "margin_width": float("nan"),
                "q_tilde": float("nan"),
                "w_gate": 0.0,
                "theta_eff": float("nan"),
                "lam_b_issued": lam_b_cur,
                "lam_g_issued": lam_g_cur,
                "valid_forecast": False,
            }

        qt_clean = float(q_tilde_t)
        if cal.delay_days == 0 and lam_b_cur < -0.5:
            self._neg_windup_days += 1

        if cal.coupling == "max_eq3":
            wg = wt_val * lam_g_cur
            th = lam_b_cur if lam_b_cur >= wg else wg
        elif cal.coupling == "max_explicit":
            th = (lam_b_cur if lam_b_cur >= lam_g_cur else lam_g_cur) if wt_val > 0.0 else lam_b_cur
        else:
            th = lam_b_cur + wt_val * lam_g_cur

        if th >= EXP_CAP:
            self._exp_cap_hits += 1

        if cal.envelope == "capped_exp_k20":
            u_t = capped_exp_k20_u(qt_clean, th, cal.scale, eps=EPS_LOG)
        else:
            u_t = upper_bound_u(qt_clean, th, cal.scale, kappa=cal.kappa, eps=EPS_LOG)

        width_t = max(0.0, u_t - qt_clean)
        self._pending_slots[t] = {
            "u_t": u_t,
            "q_tilde": qt_clean,
            "w_t": wt_val,
            "valid_forecast": True,
            "lam_b_issued": lam_b_cur,
            "lam_g_issued": lam_g_cur,
            "theta_eff": th,
        }
        self._awaiting_assimilation_for_cursor = True
        return {
            "step_index": t,
            "upper_bound": u_t,
            "margin_width": width_t,
            "q_tilde": qt_clean,
            "w_gate": wt_val,
            "theta_eff": th,
            "lam_b_issued": lam_b_cur,
            "lam_g_issued": lam_g_cur,
            "valid_forecast": True,
        }

    def assimilate(
        self,
        q_obs_lagged: float | None,
        *,
        is_valid_obs: bool = True,
    ) -> StepResult:
        """Assimilate the gauge observation arriving at end of current step (`tau = t - delay_days`)."""
        if not self._awaiting_assimilation_for_cursor:
            raise RuntimeError("Call `predict_bound(...)` before `assimilate(...)` for each step")

        t = self._step_cursor
        cal = self.calibration
        cur_slot = self._pending_slots[t]
        tau = t - cal.delay_days

        assim_idx: int | None = None
        assim_loss: float | None = None
        assim_ok = False

        if tau >= 0 and tau in self._pending_slots:
            tau_slot = self._pending_slots.pop(tau)
            obs_val = float("nan") if q_obs_lagged is None else float(q_obs_lagged)
            obs_valid = bool(
                is_valid_obs
                and tau_slot["valid_forecast"]
                and math.isfinite(obs_val)
                and (obs_val >= 0.0)
            )
            if obs_valid:
                assim_ok = True
                assim_idx = tau
                u_tau = float(tau_slot["u_t"])
                qt_tau = float(tau_slot["q_tilde"])
                w_tau = float(tau_slot["w_t"])
                inv_s = 1.0 / cal.scale

                self._n_valid_issued += 1
                self._n_assimilated += 1
                if cal.delay_days > 0 and float(tau_slot["lam_b_issued"]) < -0.5:
                    self._neg_windup_days += 1
                if w_tau > 0.0:
                    self._active_issued_days += 1
                    if w_tau * float(tau_slot["lam_g_issued"]) > float(tau_slot["lam_b_issued"]):
                        self._gate_dom_days += 1

                raw_res = (obs_val - qt_tau) * inv_s if obs_val > qt_tau else 0.0
                if raw_res > self._r_max_empirical:
                    self._r_max_empirical = raw_res

                diff = obs_val - u_tau
                l_tau = (
                    0.0
                    if diff <= 0.0
                    else (cal.b_cap if diff * inv_s > cal.b_cap else diff * inv_s)
                )
                assim_loss = l_tau
                self._sum_l_assim += l_tau
                self._sum_wl_assim += w_tau * l_tau
                self._sum_w_assim += w_tau

                nb = self._lam_b + cal.eta_base * (l_tau - cal.alpha_base)
                ng = self._lam_g + cal.eta_gate * w_tau * (l_tau - cal.alpha_gate)
                if cal.projected:
                    rb = -nb if nb < 0.0 else 0.0
                    rg = -ng if ng < 0.0 else 0.0
                    self._lam_b = 0.0 if nb < 0.0 else nb
                    self._lam_g = 0.0 if ng < 0.0 else ng
                else:
                    rb = 0.0
                    rg = 0.0
                    self._lam_b = nb
                    self._lam_g = ng

                self._sum_rb += rb
                self._sum_rg += rg
                if self._lam_b < self._lam_b_min:
                    self._lam_b_min = self._lam_b
                if self._lam_b > self._lam_b_max:
                    self._lam_b_max = self._lam_b
                if self._lam_g < self._lam_g_min:
                    self._lam_g_min = self._lam_g
                if self._lam_g > self._lam_g_max:
                    self._lam_g_max = self._lam_g

        self._step_cursor += 1
        self._awaiting_assimilation_for_cursor = False

        u_cur = float(cur_slot["u_t"])
        qt_cur = float(cur_slot["q_tilde"])
        mw_cur = max(0.0, u_cur - qt_cur) if cur_slot["valid_forecast"] else float("nan")
        return StepResult(
            step_index=t,
            upper_bound=u_cur,
            margin_width=mw_cur,
            q_tilde=qt_cur,
            w_gate=float(cur_slot["w_t"]),
            theta_eff=float(cur_slot["theta_eff"]),
            lam_b_issued=float(cur_slot["lam_b_issued"]),
            lam_g_issued=float(cur_slot["lam_g_issued"]),
            lam_b_next=self._lam_b,
            lam_g_next=self._lam_g,
            assimilated_step_index=assim_idx,
            assimilated_loss=assim_loss,
            valid_forecast=bool(cur_slot["valid_forecast"]),
            assimilated_valid_obs=assim_ok,
        )

    def step(
        self,
        q_tilde_t: float,
        q_obs_lagged: float | None,
        *,
        w_t: float | None = None,
        prcp_t: float | None = None,
        tmax_t: float = 0.0,
        swe_t: float = 0.0,
        is_valid_step: bool = True,
        is_valid_obs: bool = True,
    ) -> StepResult:
        """Execute one complete daily forecast-issuance and lagged-observation assimilation cycle."""
        self.predict_bound(
            q_tilde_t,
            w_t=w_t,
            prcp_t=prcp_t,
            tmax_t=tmax_t,
            swe_t=swe_t,
            is_valid=is_valid_step,
        )
        return self.assimilate(q_obs_lagged, is_valid_obs=is_valid_obs)

    def replay_series(
        self,
        q_obs: Sequence[float],
        q_tilde: Sequence[float],
        *,
        w_val: Sequence[float] | None = None,
        prcp: Sequence[float] | None = None,
        tmax: Sequence[float] | None = None,
        swe: Sequence[float] | None = None,
        valid_mask: Sequence[bool] | None = None,
    ) -> tuple[list[float], dict[str, Any]]:
        """Replay a multi-day series sequentially through the streaming engine (supports `delay_days >= 0`)."""
        n = len(q_obs)
        if len(q_tilde) != n:
            raise ValueError("q_obs and q_tilde must have identical lengths")
        if w_val is not None and len(w_val) != n:
            raise ValueError("w_val must match q_obs length")
        if w_val is None and (prcp is None or len(prcp) != n):
            raise ValueError("Provide either w_val or daily prcp matching q_obs length")

        d = self.calibration.delay_days
        u_out = [float("nan")] * n
        for t in range(n):
            v_t = True if valid_mask is None else bool(valid_mask[t])
            qo_t = float(q_obs[t])
            # In batch arrays with a unified per-day valid_mask (matching run_db_ocsc_basin / run_db_ocsc_delayed),
            # invalid days skip both bound issuance and future delayed assimilation.
            step_ok = bool(v_t and math.isfinite(qo_t) and qo_t >= 0.0) if valid_mask is None else v_t
            if w_val is not None:
                self.predict_bound(q_tilde[t], w_t=w_val[t], is_valid=step_ok)
            else:
                assert prcp is not None
                tm_t = 0.0 if tmax is None else float(tmax[t])
                sw_t = 0.0 if swe is None else float(swe[t])
                self.predict_bound(
                    q_tilde[t], prcp_t=prcp[t], tmax_t=tm_t, swe_t=sw_t, is_valid=step_ok
                )

            tau = t - d
            if tau >= 0:
                v_tau = True if valid_mask is None else bool(valid_mask[tau])
                q_lag = float(q_obs[tau]) if v_tau else float("nan")
                res = self.assimilate(q_lag, is_valid_obs=v_tau)
            else:
                res = self.assimilate(None, is_valid_obs=False)
            u_out[t] = res.upper_bound

        return u_out, self.diagnostics()

    def diagnostics(self) -> dict[str, Any]:
        """Return exact pathwise shortfall ledger closure and finite-window conservative bounds."""
        cal = self.calibration
        n_a = self._n_assimilated
        w_s = self._sum_w_assim

        uncond_mean = (self._sum_l_assim / n_a) if n_a > 0 else 0.0
        uncond_rhs_exact = (
            cal.alpha_base + (self._lam_b - self._lam_b_init - self._sum_rb) / (cal.eta_base * n_a)
            if n_a > 0
            else 0.0
        )
        uncond_slack = (
            (self._lam_b - self._lam_b_init) / (cal.eta_base * n_a) if n_a > 0 else 0.0
        )

        gated_mean = (self._sum_wl_assim / w_s) if w_s > 0.0 else 0.0
        gated_rhs_exact = (
            cal.alpha_gate + (self._lam_g - self._lam_g_init - self._sum_rg) / (cal.eta_gate * w_s)
            if w_s > 0.0
            else 0.0
        )
        gated_slack = (
            (self._lam_g - self._lam_g_init) / (cal.eta_gate * w_s) if w_s > 0.0 else 0.0
        )

        # Finite-window conservative bound B_c(T) including d-day delayed feedback multiplier (d + 1)
        d_mult = float(cal.delay_days + 1)
        th_star = cal.kappa + max(0.0, self._r_max_empirical - min(cal.alpha_base, cal.alpha_gate))
        lam_b_max_bound = max(self._lam_b_init, th_star + d_mult * cal.eta_base * (cal.b_cap - cal.alpha_base))
        lam_g_max_bound = max(self._lam_g_init, th_star + d_mult * cal.eta_gate * (cal.b_cap - cal.alpha_gate))
        b_uncond_cons = (
            cal.alpha_base + (lam_b_max_bound - self._lam_b_init) / (cal.eta_base * n_a)
            if n_a > 0
            else None
        )
        b_gated_cons = (
            cal.alpha_gate + (lam_g_max_bound - self._lam_g_init) / (cal.eta_gate * w_s)
            if w_s > 0.0
            else None
        )

        return {
            "basin_id": cal.basin_id,
            "delay_days": cal.delay_days,
            "steps_elapsed": self._step_cursor,
            "pending_buffer_len": len(self._pending_slots),
            "n_valid_days": n_a,
            "lam_b_init": self._lam_b_init,
            "lam_g_init": self._lam_g_init,
            "lam_b_final": self._lam_b,
            "lam_g_final": self._lam_g,
            "lam_b_min": self._lam_b_min,
            "lam_b_max": self._lam_b_max,
            "lam_g_min": self._lam_g_min,
            "lam_g_max": self._lam_g_max,
            "sum_rb": self._sum_rb,
            "sum_rg": self._sum_rg,
            "neg_windup_frac": (self._neg_windup_days / n_a) if n_a > 0 else 0.0,
            "exp_cap_hit_rate": (self._exp_cap_hits / max(self._step_cursor, 1)),
            "active_frac": (self._active_issued_days / n_a) if n_a > 0 else 0.0,
            "gate_dominance_rate": (self._gate_dom_days / n_a) if n_a > 0 else 0.0,
            "gate_dominance_given_active": (
                (self._gate_dom_days / self._active_issued_days)
                if self._active_issued_days > 0
                else 0.0
            ),
            "uncond_mean_shortfall": uncond_mean,
            "gated_mean_shortfall": gated_mean if w_s > 0.0 else None,
            "pathwise_uncond_identity_err": abs(uncond_mean - uncond_rhs_exact),
            "pathwise_gated_identity_err": abs(gated_mean - gated_rhs_exact) if w_s > 0.0 else 0.0,
            "uncond_slack": uncond_slack,
            "gated_slack": gated_slack,
            "uncond_bound": cal.alpha_base + uncond_slack,
            "gated_bound": cal.alpha_gate + gated_slack,
            "finite_window_B_uncond": b_uncond_cons,
            "finite_window_B_gated": b_gated_cons,
        }

    def to_state_dict(self) -> dict[str, Any]:
        """Serialize complete controller state (including O(d+1) ring buffer) for operational checkpointing."""
        pending_serialized = {}
        for k, slot in sorted(self._pending_slots.items()):
            pending_serialized[str(k)] = {
                "u_t": None if math.isnan(slot["u_t"]) else float(slot["u_t"]),
                "q_tilde": None if math.isnan(slot["q_tilde"]) else float(slot["q_tilde"]),
                "w_t": float(slot["w_t"]),
                "valid_forecast": bool(slot["valid_forecast"]),
                "lam_b_issued": float(slot["lam_b_issued"]),
                "lam_g_issued": float(slot["lam_g_issued"]),
                "theta_eff": None if math.isnan(slot["theta_eff"]) else float(slot["theta_eff"]),
            }

        core_payload = {
            "schema": CHECKPOINT_SCHEMA,
            "calibration": self.calibration.to_dict(),
            "runtime_state": {
                "lam_b": self._lam_b,
                "lam_g": self._lam_g,
                "lam_b_init": self._lam_b_init,
                "lam_g_init": self._lam_g_init,
                "lam_b_min": self._lam_b_min,
                "lam_b_max": self._lam_b_max,
                "lam_g_min": self._lam_g_min,
                "lam_g_max": self._lam_g_max,
                "prcp_hist": [None if math.isnan(x) else float(x) for x in self._prcp_hist],
                "swe_hist": [None if math.isnan(x) else float(x) for x in self._swe_hist],
                "first_swe": (
                    None
                    if (self._first_swe is None or math.isnan(self._first_swe))
                    else float(self._first_swe)
                ),
                "first_swe_is_nan": bool(self._first_swe is not None and math.isnan(self._first_swe)),
                "pending_slots": pending_serialized,
                "step_cursor": self._step_cursor,
                "awaiting_assimilation_for_cursor": self._awaiting_assimilation_for_cursor,
                "n_valid_issued": self._n_valid_issued,
                "n_assimilated": self._n_assimilated,
                "active_issued_days": self._active_issued_days,
                "gate_dom_days": self._gate_dom_days,
                "neg_windup_days": self._neg_windup_days,
                "exp_cap_hits": self._exp_cap_hits,
                "sum_l_assim": self._sum_l_assim,
                "sum_wl_assim": self._sum_wl_assim,
                "sum_w_assim": self._sum_w_assim,
                "sum_rb": self._sum_rb,
                "sum_rg": self._sum_rg,
                "r_max_empirical": self._r_max_empirical,
            },
        }
        canonical = json.dumps(core_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        core_payload["checksum_sha256"] = hashlib.sha256(canonical).hexdigest()
        return core_payload

    @classmethod
    def from_state_dict(cls, payload: Mapping[str, Any], *, verify_checksum: bool = True) -> OnlineShortfallController:
        """Restore an `OnlineShortfallController` bit-identically from a serialized state dict."""
        if payload.get("schema") != CHECKPOINT_SCHEMA:
            raise ValueError(f"Unsupported checkpoint schema: {payload.get('schema')!r}")

        if verify_checksum and "checksum_sha256" in payload:
            check_copy = {k: v for k, v in payload.items() if k != "checksum_sha256"}
            canonical = json.dumps(check_copy, sort_keys=True, separators=(",", ":")).encode("utf-8")
            actual = hashlib.sha256(canonical).hexdigest()
            if actual != payload["checksum_sha256"]:
                raise ValueError(
                    f"Checkpoint SHA-256 mismatch: expected {payload['checksum_sha256']}, got {actual}"
                )

        cal = CalibrationArtifact.from_dict(payload["calibration"])
        obj = cls(cal)
        rs = payload["runtime_state"]

        obj._lam_b = float(rs["lam_b"])
        obj._lam_g = float(rs["lam_g"])
        obj._lam_b_init = float(rs["lam_b_init"])
        obj._lam_g_init = float(rs["lam_g_init"])
        obj._lam_b_min = float(rs["lam_b_min"])
        obj._lam_b_max = float(rs["lam_b_max"])
        obj._lam_g_min = float(rs["lam_g_min"])
        obj._lam_g_max = float(rs["lam_g_max"])
        obj._prcp_hist = deque(
            (float("nan") if x is None else float(x) for x in rs["prcp_hist"]),
            maxlen=2,
        )
        obj._swe_hist = deque(
            (float("nan") if x is None else float(x) for x in rs["swe_hist"]),
            maxlen=3,
        )
        if rs.get("first_swe_is_nan"):
            obj._first_swe = float("nan")
        elif rs.get("first_swe") is None:
            obj._first_swe = None
        else:
            obj._first_swe = float(rs["first_swe"])

        obj._pending_slots = {}
        for k_str, slot in rs["pending_slots"].items():
            obj._pending_slots[int(k_str)] = {
                "u_t": float("nan") if slot["u_t"] is None else float(slot["u_t"]),
                "q_tilde": float("nan") if slot["q_tilde"] is None else float(slot["q_tilde"]),
                "w_t": float(slot["w_t"]),
                "valid_forecast": bool(slot["valid_forecast"]),
                "lam_b_issued": float(slot["lam_b_issued"]),
                "lam_g_issued": float(slot["lam_g_issued"]),
                "theta_eff": float("nan") if slot["theta_eff"] is None else float(slot["theta_eff"]),
            }

        obj._step_cursor = int(rs["step_cursor"])
        obj._awaiting_assimilation_for_cursor = bool(rs["awaiting_assimilation_for_cursor"])
        obj._n_valid_issued = int(rs["n_valid_issued"])
        obj._n_assimilated = int(rs["n_assimilated"])
        obj._active_issued_days = int(rs["active_issued_days"])
        obj._gate_dom_days = int(rs["gate_dom_days"])
        obj._neg_windup_days = int(rs["neg_windup_days"])
        obj._exp_cap_hits = int(rs["exp_cap_hits"])
        obj._sum_l_assim = float(rs["sum_l_assim"])
        obj._sum_wl_assim = float(rs["sum_wl_assim"])
        obj._sum_w_assim = float(rs["sum_w_assim"])
        obj._sum_rb = float(rs["sum_rb"])
        obj._sum_rg = float(rs["sum_rg"])
        obj._r_max_empirical = float(rs["r_max_empirical"])
        return obj

    def save_checkpoint(self, path: str | Path) -> Path:
        """Write atomic JSON checkpoint to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_state_dict(), indent=2) + "\n", encoding="utf-8")
        tmp.replace(target)
        return target

    @classmethod
    def load_checkpoint(cls, path: str | Path, *, verify_checksum: bool = True) -> OnlineShortfallController:
        """Load controller state from a saved JSON checkpoint."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_state_dict(raw, verify_checksum=verify_checksum)
