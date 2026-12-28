"""Coupled multipurpose reservoir flood-control & water-supply decision-support simulator.

Couples causal `L`-day lead-time streamflow upper safety bounds `U_{t+l|t}` from
`Hydro-Shortfall-OCSC` into a daily physical mass-balance reservoir routing model
evaluating anticipatory flood-control pre-release against water-supply conservation
reliability (Hashimoto et al., 1982; Turner et al., 2020).

Uses only the Python standard library so it runs inside minimal operational environments.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence


@dataclass(frozen=True, slots=True)
class ReservoirSpec:
    """Physical storage zones, outlet capacity, and demand parameters for a reservoir."""

    dam_id: str
    dam_name: str
    inflow_gauge_id: str
    drainage_area_km2: float
    v_max_mm3: float
    v_cons_mm3: float
    v_hedge_mm3: float
    v_min_mm3: float
    v_init_mm3: float
    r_safe_mm3_d: float
    demand_monthly_mm3_d: tuple[float, ...]

    def __post_init__(self) -> None:
        if not (0.0 <= self.v_min_mm3 < self.v_hedge_mm3 <= self.v_cons_mm3 < self.v_max_mm3):
            raise ValueError(
                "Storage thresholds must satisfy 0 <= v_min < v_hedge <= v_cons < v_max, got "
                f"({self.v_min_mm3}, {self.v_hedge_mm3}, {self.v_cons_mm3}, {self.v_max_mm3})"
            )
        if self.r_safe_mm3_d <= 0.0:
            raise ValueError("r_safe_mm3_d must be strictly positive")
        if len(self.demand_monthly_mm3_d) not in (1, 12):
            raise ValueError("demand_monthly_mm3_d must have length 1 (constant) or 12 (monthly)")

    def demand_for_month(self, month: int) -> float:
        if len(self.demand_monthly_mm3_d) == 1:
            return float(self.demand_monthly_mm3_d[0])
        idx = max(0, min(11, int(month) - 1))
        return float(self.demand_monthly_mm3_d[idx])

    def to_dict(self) -> dict[str, Any]:
        return {
            "dam_id": self.dam_id,
            "dam_name": self.dam_name,
            "inflow_gauge_id": self.inflow_gauge_id,
            "drainage_area_km2": float(self.drainage_area_km2),
            "v_max_mm3": float(self.v_max_mm3),
            "v_cons_mm3": float(self.v_cons_mm3),
            "v_hedge_mm3": float(self.v_hedge_mm3),
            "v_min_mm3": float(self.v_min_mm3),
            "v_init_mm3": float(self.v_init_mm3),
            "r_safe_mm3_d": float(self.r_safe_mm3_d),
            "demand_monthly_mm3_d": [float(x) for x in self.demand_monthly_mm3_d],
        }


def specific_discharge_to_mm3_d(q_mm_d: float, area_km2: float) -> float:
    """Convert daily specific runoff depth (`mm d-1`) over `area_km2` into volume flux (`Mm3 d-1`)."""
    return 1e-3 * float(area_km2) * float(q_mm_d)


def simulate_reservoir_edss(
    spec: ReservoirSpec,
    inflow_obs_mm3_d: Sequence[float],
    horizon_upper_bounds_mm3_d: Sequence[Sequence[float]] | Sequence[float],
    *,
    lead_horizon_days: int = 1,
    months: Sequence[int] | None = None,
    evap_loss_mm3_d: Sequence[float] | None = None,
    valid_mask: Sequence[bool] | None = None,
    return_traces: bool = False,
) -> dict[str, Any]:
    """Simulate daily anticipatory flood-control pre-release & water-supply operations.

    Parameters
    ----------
    spec:
        Physical reservoir zone thresholds and safe downstream channel capacity.
    inflow_obs_mm3_d:
        Realized daily reservoir inflow `I_t` (`Mm3 d-1`) of length `T`.
    horizon_upper_bounds_mm3_d:
        Either:
        - A length-`T` sequence of length-`L` tuples `[U_{t|t-1}, ..., U_{t+L-1|t-1}]` giving
          causal upper inflow volume bounds (`Mm3 d-1`) across the next `L` days issued prior
          to day-`t` release scheduling, OR
        - A length-`T` 1-D sequence of daily upper bounds `U_t` (`Mm3 d-1`), multiplied by
          `lead_horizon_days` when representing constant-horizon projected volume.
    lead_horizon_days:
        Forecast lookahead window `L >= 1` (days) over which projected flood surcharge above
        `v_cons_mm3` is evacuated within safe channel capacity `r_safe_mm3_d`.
    """
    n_days = len(inflow_obs_mm3_d)
    if n_days == 0:
        raise ValueError("inflow_obs_mm3_d cannot be empty")
    if len(horizon_upper_bounds_mm3_d) != n_days:
        raise ValueError("horizon_upper_bounds_mm3_d must match inflow_obs_mm3_d length")
    if lead_horizon_days < 1:
        raise ValueError("lead_horizon_days must be >= 1")

    v_cur = min(spec.v_max_mm3, max(spec.v_min_mm3, float(spec.v_init_mm3)))
    l_float = float(lead_horizon_days)

    uncontrolled_spill_mm3 = 0.0
    spill_days = 0
    channel_exceed_mm3 = 0.0
    channel_exceed_days = 0
    flood_pool_encroach_days = 0
    peak_release_mm3_d = 0.0

    total_demand_mm3 = 0.0
    total_delivered_mm3 = 0.0
    supply_deficit_mm3 = 0.0
    supply_shortfall_days = 0
    total_prerelease_mm3 = 0.0
    false_prerelease_mm3 = 0.0

    storage_sum = 0.0
    n_valid = 0
    max_mass_err = 0.0

    v_trace: list[float] | None = [v_cur] if return_traces else None
    r_ctrl_trace: list[float] | None = [] if return_traces else None
    spill_trace: list[float] | None = [] if return_traces else None
    r_tot_trace: list[float] | None = [] if return_traces else None

    for t in range(n_days):
        is_ok = True if valid_mask is None else bool(valid_mask[t])
        inflow_raw = float(inflow_obs_mm3_d[t])
        if (not is_ok) or (not math.isfinite(inflow_raw)) or (inflow_raw < 0.0):
            if return_traces:
                assert v_trace is not None and r_ctrl_trace is not None
                assert spill_trace is not None and r_tot_trace is not None
                v_trace.append(v_cur)
                r_ctrl_trace.append(float("nan"))
                spill_trace.append(0.0)
                r_tot_trace.append(float("nan"))
            continue

        n_valid += 1
        inflow_t = inflow_raw
        evap_raw = 0.0 if evap_loss_mm3_d is None else float(evap_loss_mm3_d[t])
        evap_t = evap_raw if (math.isfinite(evap_raw) and evap_raw > 0.0) else 0.0
        mo_t = 1 if months is None else int(months[t])
        demand_t = max(0.0, spec.demand_for_month(mo_t))

        # Sum causal L-day projected upper inflow volume
        ub_entry = horizon_upper_bounds_mm3_d[t]
        if isinstance(ub_entry, (int, float)):
            ub_val = float(ub_entry)
            v_in_upper = (l_float * max(0.0, ub_val)) if math.isfinite(ub_val) else (l_float * demand_t)
        else:
            vals = [max(0.0, float(x)) for x in ub_entry[:lead_horizon_days] if math.isfinite(float(x))]
            if not vals:
                v_in_upper = l_float * demand_t
            elif len(vals) < lead_horizon_days:
                v_in_upper = sum(vals) + (lead_horizon_days - len(vals)) * (sum(vals) / len(vals))
            else:
                v_in_upper = sum(vals)

        # Future L-day demand sum
        if months is None:
            demand_l_sum = l_float * demand_t
        else:
            demand_l_sum = 0.0
            for ell in range(lead_horizon_days):
                idx_f = min(n_days - 1, t + ell)
                demand_l_sum += max(0.0, spec.demand_for_month(int(months[idx_f])))

        # 1. Hedged water-supply target release
        if v_cur >= spec.v_hedge_mm3:
            r_sup_target = demand_t
        else:
            hedge_span = max(1e-9, spec.v_hedge_mm3 - spec.v_min_mm3)
            hedge_frac = max(0.0, min(1.0, (v_cur - spec.v_min_mm3) / hedge_span))
            r_sup_target = demand_t * hedge_frac

        # 2. Anticipatory flood-control pre-release within safe channel capacity
        proj_surcharge = max(0.0, v_cur + v_in_upper - demand_l_sum - spec.v_cons_mm3)
        cur_flood_zone = max(0.0, v_cur - spec.v_cons_mm3)
        evac_rate = max(cur_flood_zone, proj_surcharge / l_float)
        r_desired = r_sup_target + evac_rate
        # Pre-release when V_t <= V_cons does not draw reservoir below conservation hedge V_hedge
        max_prerelease_above_hedge = r_sup_target + max(0.0, v_cur - spec.v_hedge_mm3)
        r_bounded = max(r_sup_target, min(r_desired, max_prerelease_above_hedge))
        r_sched_ctrl = min(spec.r_safe_mm3_d, r_bounded)

        # 3. Exact physical mass-balance update
        gross_water = v_cur + inflow_t
        actual_evap = min(evap_t, max(0.0, gross_water - spec.v_min_mm3))
        avail_above_min = max(0.0, gross_water - actual_evap - spec.v_min_mm3)

        r_real_ctrl = min(r_sched_ctrl, avail_above_min)
        v_tentative = v_cur + inflow_t - actual_evap - r_real_ctrl

        if v_tentative > spec.v_max_mm3:
            spill_t = v_tentative - spec.v_max_mm3
            v_next = spec.v_max_mm3
        else:
            spill_t = 0.0
            v_next = max(spec.v_min_mm3, v_tentative)

        r_total_t = r_real_ctrl + spill_t
        mass_err = abs((v_next - v_cur) - (inflow_t - actual_evap - r_total_t))
        if mass_err > max_mass_err:
            max_mass_err = mass_err

        # 4. Accumulate flood-safety & water-supply performance metrics
        if spill_t > 1e-9:
            uncontrolled_spill_mm3 += spill_t
            spill_days += 1
        if r_total_t > spec.r_safe_mm3_d + 1e-9:
            channel_exceed_mm3 += r_total_t - spec.r_safe_mm3_d
            channel_exceed_days += 1
        if v_next > spec.v_cons_mm3 + 1e-9:
            flood_pool_encroach_days += 1
        if r_total_t > peak_release_mm3_d:
            peak_release_mm3_d = r_total_t

        delivered_t = min(r_real_ctrl, demand_t)
        deficit_t = max(0.0, demand_t - delivered_t)
        total_demand_mm3 += demand_t
        total_delivered_mm3 += delivered_t
        supply_deficit_mm3 += deficit_t
        if deficit_t > 1e-6 * max(1.0, demand_t):
            supply_shortfall_days += 1

        prerelease_t = max(0.0, r_real_ctrl - demand_t)
        total_prerelease_mm3 += prerelease_t
        if prerelease_t > 1e-9 and v_cur <= spec.v_cons_mm3:
            # Ex-post diagnostic: realized L-day net inflow without pre-release
            real_in_l = 0.0
            for ell in range(lead_horizon_days):
                idx_f = t + ell
                if idx_f < n_days:
                    q_f = float(inflow_obs_mm3_d[idx_f])
                    if math.isfinite(q_f) and q_f >= 0.0:
                        real_in_l += q_f
            if (v_cur + real_in_l - demand_l_sum) <= spec.v_cons_mm3:
                false_prerelease_mm3 += prerelease_t

        storage_sum += v_next
        v_cur = v_next

        if return_traces:
            assert v_trace is not None and r_ctrl_trace is not None
            assert spill_trace is not None and r_tot_trace is not None
            v_trace.append(v_cur)
            r_ctrl_trace.append(r_real_ctrl)
            spill_trace.append(spill_t)
            r_tot_trace.append(r_total_t)

    vol_reliability = (total_delivered_mm3 / total_demand_mm3) if total_demand_mm3 > 0.0 else 1.0
    time_reliability = (
        1.0 - (supply_shortfall_days / n_valid) if n_valid > 0 else 1.0
    )

    summary: dict[str, Any] = {
        "dam_id": spec.dam_id,
        "inflow_gauge_id": spec.inflow_gauge_id,
        "lead_horizon_days": int(lead_horizon_days),
        "n_valid_days": int(n_valid),
        "uncontrolled_spill_mm3": float(uncontrolled_spill_mm3),
        "spill_days": int(spill_days),
        "channel_exceed_mm3": float(channel_exceed_mm3),
        "channel_exceed_days": int(channel_exceed_days),
        "flood_pool_encroach_days": int(flood_pool_encroach_days),
        "peak_release_mm3_d": float(peak_release_mm3_d),
        "total_demand_mm3": float(total_demand_mm3),
        "total_delivered_mm3": float(total_delivered_mm3),
        "supply_deficit_mm3": float(supply_deficit_mm3),
        "supply_shortfall_days": int(supply_shortfall_days),
        "volumetric_supply_reliability": float(vol_reliability),
        "time_supply_reliability": float(time_reliability),
        "total_prerelease_mm3": float(total_prerelease_mm3),
        "false_prerelease_mm3": float(false_prerelease_mm3),
        "mean_storage_frac": float((storage_sum / n_valid) / spec.v_max_mm3) if n_valid > 0 else 0.0,
        "terminal_storage_frac": float(v_cur / spec.v_max_mm3),
        "mass_balance_max_err_mm3": float(max_mass_err),
    }
    if return_traces:
        summary["traces"] = {
            "storage_mm3": v_trace,
            "controlled_release_mm3_d": r_ctrl_trace,
            "uncontrolled_spill_mm3_d": spill_trace,
            "total_release_mm3_d": r_tot_trace,
        }
    return summary
