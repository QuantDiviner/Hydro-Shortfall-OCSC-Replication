"""Frozen confirmatory statistical engine for Hydro-Shortfall-OCSC (Supplementary Section S2.6).

Implements:
  - Strict common-support iso-width matching (H1, H2) and risk-constrained discrete
    od_sweep matching (H4; tau_r=0.0, zero quantile interpolation, risk-gap reporting)
  - All 21 directional component statistics across H1-H6 with 5% shifted NI margins
    (H3.2, H3.4, H6.norm.3, H6.shk.3) and zero-denominator guard (<1e-12)
  - Dual-dimension bootstrap: HUC-02 cluster bootstrap + post-run synchronized water-year
    trajectory block bootstrap (infeasible draws retained; >=0.95 entry gate;
    feasibility-implied p_min reporting)
  - Conservative dual-calibrated one-sided bootstrap p-value max(pct_p, cent_p),
    intra-family IUT max-p, Holm-Bonferroni across H1-H6 at alpha_FWER_one=0.025,
    and family-level dual-dimension Holm-Bonferroni evaluation (Supplementary Table S5)
  - 4-scenario data-layer boundary-H0 coarse-grained pipeline diagnostics (DGP-Comp-Match,
    DGP-Comp-NI, DGP-IUT-LFC-H4, DGP-IUT-LFC-H3) with exact Clopper-Pearson 95% CIs
  - 3 deterministic inestimable-exit injection tests & conditional MDE calculator.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import beta as beta_dist

DENOM_EPS = 1e-12
ALPHA_FWER_ONE = 0.025
# Small-cluster (G_HUC=18, G_WY=14) conservative per-dimension rejection threshold
# (exact Bonferroni split ALPHA_FWER_ONE / 2 = 0.0125 per Supplementary Section S2.6).
ALPHA_DIM_CONSERVATIVE = 0.0125
FEASIBILITY_ENTRY_GATE = 0.95


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact Clopper-Pearson two-sided (1-alpha) binomial confidence interval."""
    if n <= 0:
        return (0.0, 1.0)
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (lo, hi)


def holm_bonferroni(p_map: dict[str, float | None]) -> dict[str, float | None]:
    """Holm-Bonferroni step-down adjusted p-values with FIXED pre-registered family size m=len(p_map).

    Inestimable (None) families are retained in the family size m by ranking them conservatively
    at p=1.0 internally so non-inestimable families never receive a relaxed multiplier, while
    None is preserved in the returned map for inestimable entries.
    """
    m = len(p_map)
    out: dict[str, float | None] = {k: None for k in p_map}
    if m == 0:
        return out
    ranked = sorted(
        ((k, 1.0 if v is None else float(v), v is None) for k, v in p_map.items()),
        key=lambda item: (item[1], item[2], item[0]),
    )
    running_max = 0.0
    for idx, (k, p, is_none) in enumerate(ranked):
        adj = min(1.0, (m - idx) * p)
        if adj > running_max:
            running_max = adj
        if not is_none:
            out[k] = running_max
    return out


def match_isowidth_strict(
    grid_points: list[tuple[float, float, str]],
    x_star: float,
) -> dict[str, Any]:
    """Strict common-support iso-width linear interpolation on basin-mean hf95.

    grid_points: list of (mean_w, hf95, label).
    Exits with status='inestimable_out_of_common_support' if x_star outside [min_x, max_x].
    Exact ties in mean_w keep the lower hf95 (conservative for DB-OCSC).
    """
    if not grid_points:
        return {"feasible": False, "status": "inestimable_out_of_common_support", "y_interp": None}
    pts = sorted(grid_points, key=lambda p: (p[0], p[1]))
    # Deduplicate exact mean_w ties conservatively (keep lowest hf95)
    dedup: list[tuple[float, float, str]] = []
    for x, y, lbl in pts:
        if dedup and abs(x - dedup[-1][0]) < 1e-12:
            if y < dedup[-1][1]:
                dedup[-1] = (x, y, lbl)
        else:
            dedup.append((x, y, lbl))

    x_min, x_max = dedup[0][0], dedup[-1][0]
    nearest = min(dedup, key=lambda p: abs(p[0] - x_star))
    if x_star < x_min - 1e-12 or x_star > x_max + 1e-12:
        return {
            "feasible": False,
            "status": "inestimable_out_of_common_support",
            "y_interp": None,
            "support_range": [x_min, x_max],
            "x_star": x_star,
            "nearest_descriptive": {"label": nearest[2], "mean_w": nearest[0], "hf95": nearest[1]},
        }

    x_clamped = min(max(x_star, x_min), x_max)
    y_interp = dedup[-1][1]
    for i in range(len(dedup) - 1):
        x0, y0, _ = dedup[i]
        x1, y1, _ = dedup[i + 1]
        if x0 - 1e-12 <= x_clamped <= x1 + 1e-12:
            if abs(x1 - x0) < 1e-12:
                y_interp = min(y0, y1)
            else:
                y_interp = y0 + ((x_clamped - x0) / (x1 - x0)) * (y1 - y0)
            break

    return {
        "feasible": True,
        "status": "ok",
        "y_interp": float(y_interp),
        "support_range": [x_min, x_max],
        "x_star": x_star,
        "nearest_descriptive": {"label": nearest[2], "mean_w": nearest[0], "hf95": nearest[1]},
    }


def match_od_risk_constrained_strict(
    od_points: list[dict[str, Any]],
    r_star: float,
    tau_r: float = 0.0,
) -> dict[str, Any]:
    """Strict risk-constrained discrete comparison for H4 vs od_sweep (zero quantile interp).

    Feasible set F(r*) = {g in od_sweep : hf95(g) <= r* + tau_r}.
    If F(r*) is empty -> exits with status='inestimable_out_of_common_support'.
    Otherwise selects argmin mean_w(g), breaking ties (<1e-12) by smaller p95_w_p95,
    smaller gated_exceed_1p5x_frac, smaller alpha_g.
    """
    if not od_points:
        return {"feasible": False, "status": "inestimable_out_of_common_support", "selected": None}

    feasible = [g for g in od_points if g["hf95"] <= r_star + tau_r]
    lowest_risk = min(od_points, key=lambda g: (g["hf95"], g["mean_w"]))
    if not feasible:
        return {
            "feasible": False,
            "status": "inestimable_out_of_common_support",
            "selected": None,
            "r_star": r_star,
            "min_grid_hf95": lowest_risk["hf95"],
            "boundary_descriptive_only": {
                "label": lowest_risk["label"],
                "hf95": lowest_risk["hf95"],
                "mean_w": lowest_risk["mean_w"],
                "p95_w_p95": lowest_risk["p95_w_p95"],
            },
        }

    # Exact tie-breaking: mean_w (rounded at 1e-12), p95_w_p95, ex15, alpha_g
    min_mw = min(g["mean_w"] for g in feasible)
    tied = [g for g in feasible if abs(g["mean_w"] - min_mw) < 1e-12]
    selected = min(
        tied,
        key=lambda g: (g["p95_w_p95"], g["gated_exceed_1p5x_frac"], g.get("alpha_g", 0.0)),
    )
    return {
        "feasible": True,
        "status": "ok",
        "selected": selected,
        "selected_label": selected["label"],
        "r_star": r_star,
        "selected_hf95": selected["hf95"],
        "realized_risk_gap": float(r_star - selected["hf95"]),
        "n_feasible_grid_points": len(feasible),
    }


def _safe_ni_stat(db_val: float, comp_val: float, margin: float = 0.05) -> tuple[float | None, float | None]:
    """Return (Delta_NI = margin - (db-comp)/comp, rel_inc) or (None, None) if denom < 1e-12."""
    if abs(comp_val) < DENOM_EPS:
        return None, None
    rel_inc = (db_val - comp_val) / comp_val
    return float(margin - rel_inc), float(rel_inc)


def _safe_rel_drop(comp_val: float, db_val: float) -> float | None:
    if abs(comp_val) < DENOM_EPS:
        return None
    return float((comp_val - db_val) / comp_val)


def _agg_subset_from_basin_records(
    records: list[dict[str, Any]],
    weights: np.ndarray | None = None,
) -> dict[str, dict[str, Any]]:
    """Aggregate per-basin summary metrics for a weighted/resampled list of basin records.

    Handles None (inestimable/empty support) entries without zero-filling.
    """
    n = len(records)
    if n == 0:
        return {}
    methods = list(records[0]["methods"].keys())
    tiers = [r["tier"] for r in records]
    tier_names = ("dry", "semi_arid", "humid", "snow")
    tier_idx = {tr: [i for i, t in enumerate(tiers) if t == tr] for tr in tier_names}

    def _arr(m: str, key: str) -> np.ndarray:
        return np.array(
            [np.nan if r["methods"][m].get(key) is None else float(r["methods"][m][key]) for r in records],
            dtype=float,
        )

    def _nanmean(a: np.ndarray) -> float:
        fin = a[np.isfinite(a)]
        return float(np.mean(fin)) if fin.size > 0 else float("nan")

    def _nanq(a: np.ndarray, q: float) -> float:
        fin = a[np.isfinite(a)]
        return float(np.quantile(fin, q)) if fin.size > 0 else float("nan")

    out: dict[str, dict[str, Any]] = {}
    for m in methods:
        hf95 = _arr(m, "hf95")
        zh = _arr(m, "hf95_untruncated")
        mw = _arr(m, "mean_w")
        p95w = _arr(m, "p95_w")
        p99w = _arr(m, "p99_w")
        maxw = _arr(m, "max_w")
        ex15 = _arr(m, "ex15")

        thf = {}
        for tr, idxs in tier_idx.items():
            if idxs:
                sub = hf95[idxs]
                fin = sub[np.isfinite(sub)]
                if fin.size > 0:
                    thf[tr] = float(np.mean(fin))
        tr_vals = list(thf.values()) if thf else [float("nan")]
        zh_fin = zh[np.isfinite(zh)]
        maxw_fin = maxw[np.isfinite(maxw)]
        out[m] = {
            "hf95": _nanmean(hf95),
            "hf95_untruncated": _nanmean(zh),
            "hf95_log1p_z": float(np.mean(np.log1p(zh_fin))) if zh_fin.size > 0 else float("nan"),
            "mean_w": _nanmean(mw),
            "p95_w_p95": _nanq(p95w, 0.95),
            "p99_w_p95": _nanq(p99w, 0.95),
            "single_day_max_w": float(np.max(maxw_fin)) if maxw_fin.size > 0 else float("nan"),
            "gated_exceed_1p5x_frac": _nanmean(ex15),
            "tier_hf95_range": float(max(tr_vals) - min(tr_vals)),
            "worst_tier_R_max": float(max(tr_vals)),
            "tier_hf95": thf,
        }
    return out


def build_exact_wy_q_table(
    widths_wy_b: list[list[list[float]]],
    q: float,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]]:
    """Precompute rank-pruned exact cumulative count tables for concatenated WY daily quantiles.

    widths_wy_b: [y][b] -> sequence of daily widths for basin b in water year y.
    Guarantees 0.0 (bit-exact) parity with np.quantile(np.concatenate([widths[y][b] for y in yp]), q).
    """
    n_wy = len(widths_wy_b)
    n_b = len(widths_wy_b[0]) if n_wy > 0 else 0
    tables = []
    q_lo = max(0.0, q - 0.005)
    for b in range(n_b):
        yr_sorted = [np.sort(np.asarray(widths_wy_b[y][b], dtype=np.float64)) for y in range(n_wy)]
        yr_lens = np.array([len(a) for a in yr_sorted], dtype=np.int32)
        non_empty = [a for a in yr_sorted if len(a) > 0]
        if not non_empty:
            tables.append((yr_lens, np.zeros(n_wy, dtype=np.int32), np.array([0.0]), np.zeros((n_wy, 1), dtype=np.int32), yr_sorted))
            continue
        low_cut = min(float(np.quantile(a, q_lo)) for a in non_empty)
        tails = [a[a >= low_cut] for a in yr_sorted]
        base_cnt = np.array([len(a) - len(t) for a, t in zip(yr_sorted, tails)], dtype=np.int32)
        tail_nonempty = [t for t in tails if len(t) > 0]
        uniq = np.unique(np.concatenate(tail_nonempty)) if tail_nonempty else np.array([0.0])
        cum = np.zeros((n_wy, len(uniq)), dtype=np.int32)
        for y, t in enumerate(tails):
            if len(t) > 0:
                idx = np.searchsorted(uniq, t)
                cnt = np.bincount(idx, minlength=len(uniq))
                cum[y] = np.cumsum(cnt)
        tables.append((yr_lens, base_cnt, uniq, cum, yr_sorted))
    return tables


def exact_concat_wy_quantile(
    tables: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]],
    y_picks: np.ndarray,
    q: float,
) -> np.ndarray:
    """Compute exact concatenated-trajectory quantile q for every basin under WY draw y_picks."""
    n_wy = len(tables[0][0])
    c = np.bincount(y_picks, minlength=n_wy)
    out = np.empty(len(tables), dtype=np.float64)
    for b, (yr_lens, base_cnt, uniq, cum, yr_sorted) in enumerate(tables):
        tot = int(c @ yr_lens)
        if tot == 0:
            out[b] = np.nan
            continue
        pos = q * (tot - 1)
        lo_rank = int(math.floor(pos)) + 1
        hi_rank = int(math.ceil(pos)) + 1
        frac = pos - math.floor(pos)
        base = int(c @ base_cnt)
        if lo_rank <= base:
            # Defensive exact fallback if a degenerate draw hits below rank-pruning cut
            concat = np.concatenate([yr_sorted[int(y)] for y in y_picks if len(yr_sorted[int(y)]) > 0])
            out[b] = float(np.quantile(concat, q))
            continue
        tot_cum = c @ cum
        j_lo = int(np.searchsorted(tot_cum, lo_rank - base, side="left"))
        j_hi = int(np.searchsorted(tot_cum, hi_rank - base, side="left"))
        v_lo = uniq[j_lo]
        v_hi = uniq[j_hi]
        out[b] = v_lo + frac * (v_hi - v_lo)
    return out


def pack_wy_sufficient_stats(
    wy_map: dict[int, list[dict[str, Any]]],
    wys: list[int],
    alpha_gate_map: dict[str, float] | None = None,
    build_p95_methods: set[str] | None = None,
    build_p99_methods: set[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Pack per-(wy, basin) exact sufficient daily statistics + exact daily width quantile tables.

    Enables exact concatenated-trajectory WY block bootstrap (no averaging of annual summaries).
    """
    n_wy = len(wys)
    first_y = wys[0]
    n_basins = len(wy_map[first_y])
    methods = list(wy_map[first_y][0]["methods"].keys())
    ag_map = alpha_gate_map or {}
    p95_set = build_p95_methods if build_p95_methods is not None else set(methods)
    p99_set = build_p99_methods if build_p99_methods is not None else set(methods)

    packed: dict[str, dict[str, Any]] = {}
    for m in methods:
        def _mat(key: str, default: float = 0.0) -> np.ndarray:
            return np.array(
                [
                    [
                        default if wy_map[y][b]["methods"][m].get(key) is None else float(wy_map[y][b]["methods"][m][key])
                        for b in range(n_basins)
                    ]
                    for y in wys
                ],
                dtype=np.float64,
            )

        entry: dict[str, Any] = {
            "hf95_sum": _mat("hf95_sum"),
            "hf95_z_sum": _mat("hf95_z_sum"),
            "n_hf95": _mat("n_hf95"),
            "gated_loss_sum": _mat("gated_loss_sum"),
            "gated_w_sum": _mat("gated_w_sum"),
            "w_sum": _mat("w_sum"),
            "n_valid": _mat("n_valid"),
            "max_w": _mat("max_w", default=-1.0),
            "alpha_gate_ref": float(ag_map.get(m, 0.03)),
            "p95_table": None,
            "p99_table": None,
        }
        has_widths = "widths_list" in wy_map[first_y][0]["methods"][m]
        if has_widths and (m in p95_set or m in p99_set):
            w_wy_b = [[wy_map[y][b]["methods"][m]["widths_list"] for b in range(n_basins)] for y in wys]
            if m in p95_set:
                entry["p95_table"] = build_exact_wy_q_table(w_wy_b, 0.95)
            if m in p99_set:
                entry["p99_table"] = build_exact_wy_q_table(w_wy_b, 0.99)
        packed[m] = entry
    return packed


def _eval_wy_method_concat(
    entry: dict[str, Any],
    y_picks: np.ndarray,
    need_p95: bool = False,
    need_p99: bool = False,
    hf95_scale: float = 1.0,
    hf95_shift: float = 0.0,
    zh_scale: float = 1.0,
    mw_scale: float = 1.0,
    p95_scale: float = 1.0,
    gated_scale: float = 1.0,
) -> dict[str, np.ndarray]:
    """Compute exact per-basin vectors on concatenated resampled water-year daily trajectories."""
    c = np.bincount(y_picks, minlength=entry["n_valid"].shape[0]).astype(np.float64)
    n_hf = c @ entry["n_hf95"]
    hf_sum = c @ entry["hf95_sum"]
    zh_sum = c @ entry["hf95_z_sum"]
    with np.errstate(divide="ignore", invalid="ignore"):
        hf95_b = np.where(n_hf > 0.0, (hf_sum / n_hf) * hf95_scale + hf95_shift, np.nan)
        zh_b = np.where(n_hf > 0.0, (zh_sum / n_hf) * zh_scale, np.nan)

    g_w = c @ entry["gated_w_sum"]
    g_l = c @ entry["gated_loss_sum"]
    ag = entry["alpha_gate_ref"]
    with np.errstate(divide="ignore", invalid="ignore"):
        gated_b = np.where(g_w > 0.0, (g_l / g_w) * gated_scale, np.nan)
    ex15_b = np.where(np.isfinite(gated_b), (gated_b > 1.5 * ag).astype(np.float64), np.nan)

    n_val = c @ entry["n_valid"]
    w_s = c @ entry["w_sum"]
    with np.errstate(divide="ignore", invalid="ignore"):
        mw_b = np.where(n_val > 0.0, (w_s / n_val) * mw_scale, np.nan)

    max_w_b = np.max(entry["max_w"][y_picks], axis=0)
    max_w_b = np.where(max_w_b >= 0.0, max_w_b, np.nan)

    res: dict[str, np.ndarray] = {
        "hf95_b": hf95_b,
        "zh_b": zh_b,
        "log1p_zh_b": np.where(np.isfinite(zh_b), np.log1p(np.maximum(0.0, zh_b)), np.nan),
        "mw_b": mw_b,
        "ex15_b": ex15_b,
        "max_w_b": max_w_b,
    }
    if need_p95 and entry["p95_table"] is not None:
        res["p95_b"] = exact_concat_wy_quantile(entry["p95_table"], y_picks, 0.95) * p95_scale
    if need_p99 and entry["p99_table"] is not None:
        res["p99_b"] = exact_concat_wy_quantile(entry["p99_table"], y_picks, 0.99)
    return res


def aggregate_wy_concatenated(
    wy_packed: dict[str, dict[str, Any]],
    y_picks: np.ndarray,
    tier_idx: dict[str, list[int]],
    p95_methods: set[str],
    p99_methods: set[str],
) -> dict[str, dict[str, Any]]:
    """Aggregate exact concatenated-trajectory WY resample across all methods for compute_all_21_components."""
    out: dict[str, dict[str, Any]] = {}
    for m, entry in wy_packed.items():
        v = _eval_wy_method_concat(
            entry, y_picks,
            need_p95=(m in p95_methods),
            need_p99=(m in p99_methods),
        )
        hf_b = v["hf95_b"]
        zh_b = v["zh_b"]
        lzh_b = v["log1p_zh_b"]
        mw_b = v["mw_b"]
        ex_b = v["ex15_b"]
        mx_b = v["max_w_b"]
        thf = {}
        for tr, idxs in tier_idx.items():
            if idxs:
                sub = hf_b[idxs]
                fin = sub[np.isfinite(sub)]
                if fin.size > 0:
                    thf[tr] = float(np.mean(fin))
        tv = list(thf.values()) if thf else [float("nan")]

        def _fm(a: np.ndarray) -> float:
            fin = a[np.isfinite(a)]
            return float(np.mean(fin)) if fin.size > 0 else float("nan")

        def _fq(a: np.ndarray, q: float) -> float:
            fin = a[np.isfinite(a)]
            return float(np.quantile(fin, q)) if fin.size > 0 else float("nan")

        mx_fin = mx_b[np.isfinite(mx_b)]
        out[m] = {
            "hf95": _fm(hf_b),
            "hf95_untruncated": _fm(zh_b),
            "hf95_log1p_z": _fm(lzh_b),
            "mean_w": _fm(mw_b),
            "p95_w_p95": _fq(v["p95_b"], 0.95) if "p95_b" in v else 0.0,
            "p99_w_p95": _fq(v["p99_b"], 0.95) if "p99_b" in v else 0.0,
            "single_day_max_w": float(np.max(mx_fin)) if mx_fin.size > 0 else float("nan"),
            "gated_exceed_1p5x_frac": _fm(ex_b),
            "tier_hf95_range": float(max(tv) - min(tv)),
            "worst_tier_R_max": float(max(tv)),
        }
    return out


def _solve_log1p_ni_power(zh_db: np.ndarray, target_mean_log1p: float) -> float:
    """Exact unique positive exponent c for Z' = (1 + Z)^c - 1 so mean(log1p(Z')) == target.

    Since log(1 + ((1 + Z)^c - 1)) = c * log(1 + Z) for all Z >= 0, the unique closed-form
    exponent per Supplementary Section S2.6 is c = target_mean_log1p / mean(log1p(Z_db)).
    """
    fin = zh_db[np.isfinite(zh_db) & (zh_db >= 0.0)]
    if fin.size == 0:
        return 1.0
    base_mean = float(np.mean(np.log1p(fin)))
    if base_mean <= DENOM_EPS:
        return 1.0
    return float(target_mean_log1p / base_mean)


def _apply_log1p_power_map(z: np.ndarray, power_c: float) -> np.ndarray:
    """Monotone power map Z' = (1 + Z)^c - 1 computed via expm1(c * log1p(Z))."""
    if abs(power_c - 1.0) < 1e-15:
        return z
    return np.where(np.isfinite(z), np.expm1(power_c * np.log1p(np.maximum(0.0, z))), np.nan)


def compute_all_21_components(
    agg_norm: dict[str, dict[str, Any]],
    agg_shk: dict[str, dict[str, Any]],
    sb_keys: list[str],
    pid_keys: list[str],
    od_keys: list[tuple[str, float]],
) -> dict[str, Any]:
    """Evaluate all 21 directional component statistics across H1-H6 on one sample/replicate."""
    db_n = agg_norm["db_ocsc_max"]
    db_s = agg_shk["db_ocsc_max"]

    # H1: iso-width vs sb_ocsc
    sb_pts = [(agg_norm[k]["mean_w"], agg_norm[k]["hf95"], k) for k in sb_keys]
    h1_m = match_isowidth_strict(sb_pts, db_n["mean_w"])
    if h1_m["feasible"]:
        h1_delta = float(h1_m["y_interp"] - db_n["hf95"])
        h1_rel = _safe_rel_drop(h1_m["y_interp"], db_n["hf95"])
        h1_status = "inestimable_zero_denominator" if h1_rel is None else "ok"
    else:
        h1_delta, h1_rel, h1_status = None, None, h1_m["status"]

    # H2: iso-width vs pid_risk
    pid_pts = [(agg_norm[k]["mean_w"], agg_norm[k]["hf95"], k) for k in pid_keys]
    h2_m = match_isowidth_strict(pid_pts, db_n["mean_w"])
    if h2_m["feasible"]:
        h2_delta = float(h2_m["y_interp"] - db_n["hf95"])
        h2_rel = _safe_rel_drop(h2_m["y_interp"], db_n["hf95"])
        h2_status = "inestimable_zero_denominator" if h2_rel is None else "ok"
    else:
        h2_delta, h2_rel, h2_status = None, None, h2_m["status"]

    # H3: 4 components vs Gated-PID
    # Note: H3.4 uses variance-stabilized mean(log(1 + Z_H)) for calibrated cluster-bootstrap
    # inference under heavy-tailed untruncated deficits, while practical_pass checks BOTH raw
    # arithmetic mean Z_H <= 5% and log1p(Z_H) <= 5%.
    gpu_n = agg_norm["gpid_unclamped_0.015"]
    gpl_s = agg_shk["gpid_clamped_loose_0.020"]
    h3_1 = float(gpu_n["hf95"] - db_n["hf95"])
    h3_2, h3_2_rel = _safe_ni_stat(db_n["mean_w"], gpu_n["mean_w"], 0.05)
    h3_3 = float(gpl_s["gated_exceed_1p5x_frac"] - db_s["gated_exceed_1p5x_frac"])
    h3_4, h3_4_log_rel = _safe_ni_stat(db_s["hf95_log1p_z"], gpl_s["hf95_log1p_z"], 0.05)
    _, h3_4_raw_rel = _safe_ni_stat(db_s["hf95_untruncated"], gpl_s["hf95_untruncated"], 0.05)
    h3_status = "inestimable_zero_denominator" if (h3_2 is None or h3_4 is None or h3_4_raw_rel is None) else "ok"

    # H4: risk-constrained discrete comparison vs od_sweep
    od_pts = [
        {
            "label": k,
            "alpha_g": ag,
            "hf95": agg_norm[k]["hf95"],
            "mean_w": agg_norm[k]["mean_w"],
            "p95_w_p95": agg_norm[k]["p95_w_p95"],
            "gated_exceed_1p5x_frac": agg_norm[k]["gated_exceed_1p5x_frac"],
        }
        for k, ag in od_keys
    ]
    h4_m = match_od_risk_constrained_strict(od_pts, db_n["hf95"], tau_r=0.0)
    if h4_m["feasible"]:
        sel = h4_m["selected"]
        h4_1 = float(sel["p95_w_p95"] - db_n["p95_w_p95"])
        h4_2 = float(sel["mean_w"] - db_n["mean_w"])
        h4_3 = float(sel["gated_exceed_1p5x_frac"] - db_n["gated_exceed_1p5x_frac"])
        h4_1_rel = _safe_rel_drop(sel["p95_w_p95"], db_n["p95_w_p95"])
        h4_2_rel = _safe_rel_drop(sel["mean_w"], db_n["mean_w"])
        h4_3_rel = _safe_rel_drop(sel["gated_exceed_1p5x_frac"], db_n["gated_exceed_1p5x_frac"])
        h4_status = (
            "inestimable_zero_denominator"
            if (h4_1_rel is None or h4_2_rel is None or h4_3_rel is None)
            else "ok"
        )
    else:
        h4_1 = h4_2 = h4_3 = None
        h4_1_rel = h4_2_rel = h4_3_rel = None
        h4_status = h4_m["status"]

    # H5: 6 components vs 3 0-1 coverage families
    fams = ("split_cp_basin", "dtaci_01", "agaci_01")
    h5_comps: dict[str, float | None] = {}
    h5_rels: list[float | None] = []
    for fam in fams:
        h5_comps[f"H5.{fam}.range"] = float(agg_norm[fam]["tier_hf95_range"] - db_n["tier_hf95_range"])
        h5_comps[f"H5.{fam}.rmax"] = float(agg_norm[fam]["worst_tier_R_max"] - db_n["worst_tier_R_max"])
        h5_rels.append(_safe_rel_drop(agg_norm[fam]["tier_hf95_range"], db_n["tier_hf95_range"]))
    h5_status = "inestimable_zero_denominator" if any(r is None for r in h5_rels) else "ok"

    # H6: 6 components vs capped_exp_k20 (normal & shock)
    # H6.s.3 uses variance-stabilized mean(log(1 + Z_H)) for calibrated cluster-bootstrap NI
    # inference while practical_pass requires BOTH raw arithmetic mean Z_H <= 5% and log1p <= 5%.
    ce_n = agg_norm["capped_exp_k20"]
    ce_s = agg_shk["capped_exp_k20"]
    h6_n1 = float(ce_n["p99_w_p95"] - db_n["p99_w_p95"])
    h6_n2 = float(ce_n["single_day_max_w"] - db_n["single_day_max_w"])
    h6_n3, h6_n3_log_rel = _safe_ni_stat(db_n["hf95_log1p_z"], ce_n["hf95_log1p_z"], 0.05)
    _, h6_n3_raw_rel = _safe_ni_stat(db_n["hf95_untruncated"], ce_n["hf95_untruncated"], 0.05)
    h6_s1 = float(ce_s["p99_w_p95"] - db_s["p99_w_p95"])
    h6_s2 = float(ce_s["single_day_max_w"] - db_s["single_day_max_w"])
    h6_s3, h6_s3_log_rel = _safe_ni_stat(db_s["hf95_log1p_z"], ce_s["hf95_log1p_z"], 0.05)
    _, h6_s3_raw_rel = _safe_ni_stat(db_s["hf95_untruncated"], ce_s["hf95_untruncated"], 0.05)
    h6_status = (
        "inestimable_zero_denominator"
        if (h6_n3 is None or h6_s3 is None or h6_n3_raw_rel is None or h6_s3_raw_rel is None)
        else "ok"
    )

    return {
        "H1": {
            "status": h1_status,
            "feasible": h1_status == "ok",
            "match_info": h1_m,
            "components": {"H1.1": h1_delta},
            "practical_pass": bool(h1_status == "ok" and h1_rel is not None and h1_rel >= 0.15),
            "practical_detail": {"rel_drop": h1_rel},
        },
        "H2": {
            "status": h2_status,
            "feasible": h2_status == "ok",
            "match_info": h2_m,
            "components": {"H2.1": h2_delta},
            "practical_pass": bool(h2_status == "ok" and h2_rel is not None and h2_rel >= 0.15),
            "practical_detail": {"rel_drop": h2_rel},
        },
        "H3": {
            "status": h3_status,
            "feasible": h3_status == "ok",
            "components": {"H3.1": h3_1, "H3.2": h3_2, "H3.3": h3_3, "H3.4": h3_4},
            "practical_pass": bool(
                h3_status == "ok"
                and h3_1 > 0.0
                and h3_2_rel is not None and h3_2_rel <= 0.05
                and h3_3 > 0.0
                and h3_4_log_rel is not None and h3_4_log_rel <= 0.05
                and h3_4_raw_rel is not None and h3_4_raw_rel <= 0.05
            ),
            "practical_detail": {
                "h3_2_rel_inc": h3_2_rel,
                "h3_4_log1p_rel_inc": h3_4_log_rel,
                "h3_4_raw_ZH_rel_inc": h3_4_raw_rel,
            },
        },
        "H4": {
            "status": h4_status,
            "feasible": h4_status == "ok",
            "match_info": h4_m,
            "components": {"H4.1": h4_1, "H4.2": h4_2, "H4.3": h4_3},
            "practical_pass": bool(
                h4_status == "ok"
                and h4_1_rel is not None and h4_1_rel >= 0.20
                and h4_2_rel is not None and h4_2_rel >= 0.10
                and h4_3_rel is not None and h4_3_rel >= 0.50
            ),
            "practical_detail": {
                "p95p95w_rel_drop": h4_1_rel,
                "mean_w_rel_drop": h4_2_rel,
                "ex15_rel_drop": h4_3_rel,
                "selected_label": h4_m.get("selected_label"),
                "realized_risk_gap": h4_m.get("realized_risk_gap"),
            },
        },
        "H5": {
            "status": h5_status,
            "feasible": h5_status == "ok",
            "components": h5_comps,
            "practical_pass": bool(
                h5_status == "ok"
                and min(r for r in h5_rels if r is not None) >= 0.40
                and all((v is not None and v > 0.0) for v in h5_comps.values())
            ),
            "practical_detail": {
                "min_family_range_rel_drop": min(r for r in h5_rels if r is not None) if h5_status == "ok" else None
            },
        },
        "H6": {
            "status": h6_status,
            "feasible": h6_status == "ok",
            "components": {
                "H6.norm.1": h6_n1,
                "H6.norm.2": h6_n2,
                "H6.norm.3": h6_n3,
                "H6.shk.1": h6_s1,
                "H6.shk.2": h6_s2,
                "H6.shk.3": h6_s3,
            },
            "practical_pass": bool(
                h6_status == "ok"
                and h6_n1 > 0.0
                and h6_n2 > 0.0
                and h6_n3_log_rel is not None and h6_n3_log_rel <= 0.05
                and h6_n3_raw_rel is not None and h6_n3_raw_rel <= 0.05
                and h6_s1 > 0.0
                and h6_s2 > 0.0
                and h6_s3_log_rel is not None and h6_s3_log_rel <= 0.05
                and h6_s3_raw_rel is not None and h6_s3_raw_rel <= 0.05
            ),
            "practical_detail": {
                "norm_log1p_ZH_rel_inc": h6_n3_log_rel,
                "norm_raw_ZH_rel_inc": h6_n3_raw_rel,
                "shk_log1p_ZH_rel_inc": h6_s3_log_rel,
                "shk_raw_ZH_rel_inc": h6_s3_raw_rel,
            },
        },
    }


def compute_dual_bootstrap_p_and_ci(
    delta_obs: float | None,
    boot_vals: list[float | None],
) -> dict[str, Any]:
    """Compute conservative dual-calibrated one-sided bootstrap p-value & two-sided 95% CI.

    Infeasible replicates (None) are not dropped: they count as +1 in both p-value
    numerators and are mapped to -inf for the lower 2.5% percentile CI bound.
    """
    B = len(boot_vals)
    if delta_obs is None or B == 0:
        return {
            "obs": delta_obs,
            "p_pct": None,
            "p_cent": None,
            "p_cons": None,
            "ci95_lo": None,
            "ci95_hi": None,
            "feasible_rate": 0.0,
            "p_min_implied": 1.0,
        }
    n_infeas = sum(1 for v in boot_vals if v is None)
    feas_rate = (B - n_infeas) / B
    p_min = (1 + n_infeas) / (B + 1)

    cnt_pct = n_infeas + sum(1 for v in boot_vals if (v is not None and v <= 0.0))
    cnt_cent = n_infeas + sum(1 for v in boot_vals if (v is not None and (v - delta_obs) >= delta_obs))
    p_pct = (1 + cnt_pct) / (B + 1)
    p_cent = (1 + cnt_cent) / (B + 1)
    p_cons = max(p_pct, p_cent)

    sorted_lo = sorted(-math.inf if v is None else float(v) for v in boot_vals)
    sorted_hi = sorted(math.inf if v is None else float(v) for v in boot_vals)
    idx_lo = max(0, min(B - 1, int(math.floor(0.025 * (B - 1)))))
    idx_hi = max(0, min(B - 1, int(math.ceil(0.975 * (B - 1)))))
    ci_lo = sorted_lo[idx_lo]
    ci_hi = sorted_hi[idx_hi]
    return {
        "obs": float(delta_obs),
        "p_pct": float(p_pct),
        "p_cent": float(p_cent),
        "p_cons": float(p_cons),
        "ci95_lo": None if math.isinf(ci_lo) else ci_lo,
        "ci95_hi": None if math.isinf(ci_hi) else ci_hi,
        "ci95_lo_gt_0": bool((not math.isinf(ci_lo)) and ci_lo > 0.0),
        "feasible_rate": float(feas_rate),
        "p_min_implied": float(p_min),
    }


def evaluate_confirmation_families(
    obs_res: dict[str, Any],
    boot_huc_res: list[dict[str, Any]],
    boot_wy_res: list[dict[str, Any]],
    alpha_fwer_one: float = ALPHA_FWER_ONE,
) -> dict[str, Any]:
    """Aggregate component bootstrap replicates into IUT -> Holm-Bonferroni -> 4-state verdicts."""
    fams = ("H1", "H2", "H3", "H4", "H5", "H6")
    fam_iut_huc: dict[str, float | None] = {}
    fam_iut_wy: dict[str, float | None] = {}
    detail: dict[str, Any] = {}

    for fk in fams:
        fo = obs_res[fk]
        comp_ids = list(fo["components"].keys())
        B_huc = len(boot_huc_res)
        B_wy = len(boot_wy_res)
        feas_huc = sum(1 for r in boot_huc_res if r[fk]["feasible"]) / B_huc if B_huc else 0.0
        feas_wy = sum(1 for r in boot_wy_res if r[fk]["feasible"]) / B_wy if B_wy else 0.0
        p_min_huc = (1 + B_huc * (1.0 - feas_huc)) / (B_huc + 1) if B_huc else 1.0
        p_min_wy = (1 + B_wy * (1.0 - feas_wy)) / (B_wy + 1) if B_wy else 1.0

        comp_stats_huc = {}
        comp_stats_wy = {}
        for cid in comp_ids:
            obs_val = fo["components"][cid]
            bh = [r[fk]["components"][cid] if r[fk]["feasible"] else None for r in boot_huc_res]
            bw = [r[fk]["components"][cid] if r[fk]["feasible"] else None for r in boot_wy_res]
            comp_stats_huc[cid] = compute_dual_bootstrap_p_and_ci(obs_val, bh)
            comp_stats_wy[cid] = compute_dual_bootstrap_p_and_ci(obs_val, bw)

        if not fo["feasible"]:
            inest_reason = fo["status"]
            fam_iut_huc[fk] = None
            fam_iut_wy[fk] = None
        elif min(feas_huc, feas_wy) < FEASIBILITY_ENTRY_GATE:
            inest_reason = "inestimable_bootstrap_support_instability"
            fam_iut_huc[fk] = None
            fam_iut_wy[fk] = None
        else:
            inest_reason = None
            fam_iut_huc[fk] = max(comp_stats_huc[c]["p_cons"] for c in comp_ids)
            fam_iut_wy[fk] = max(comp_stats_wy[c]["p_cons"] for c in comp_ids)

        detail[fk] = {
            "inestimable_reason": inest_reason,
            "practical_pass": fo["practical_pass"],
            "practical_detail": fo.get("practical_detail", {}),
            "match_feasible_rate_huc": float(feas_huc),
            "match_feasible_rate_wy": float(feas_wy),
            "p_min_implied_huc": float(p_min_huc),
            "p_min_implied_wy": float(p_min_wy),
            "p_iut_huc": fam_iut_huc[fk],
            "p_iut_wy": fam_iut_wy[fk],
            "components_huc": comp_stats_huc,
            "components_wy": comp_stats_wy,
        }

    holm_huc = holm_bonferroni(fam_iut_huc)
    holm_wy = holm_bonferroni(fam_iut_wy)

    for fk in fams:
        d = detail[fk]
        d["p_holm_huc"] = holm_huc[fk]
        d["p_holm_wy"] = holm_wy[fk]
        if d["inestimable_reason"] is not None:
            d["verdict"] = "Inestimable"
            continue
        p_merged = max(d["p_holm_huc"], d["p_holm_wy"])
        d["p_holm_merged"] = float(p_merged)
        all_ci_gt_0 = all(c["ci95_lo_gt_0"] for c in d["components_huc"].values()) and all(
            c["ci95_lo_gt_0"] for c in d["components_wy"].values()
        )
        d["all_component_ci95_lo_gt_0"] = all_ci_gt_0
        if d["practical_pass"] and (p_merged < alpha_fwer_one) and all_ci_gt_0:
            d["verdict"] = "Full Statistical Support"
        elif d["practical_pass"]:
            d["verdict"] = "Gray Zone"
        else:
            d["verdict"] = "Unsupported"

    return detail


def run_boundary_h0_diagnostics(
    basin_records_norm: list[dict[str, Any]],
    basin_records_shk: list[dict[str, Any]],
    wy_basin_norm: dict[int, list[dict[str, Any]]],
    wy_basin_shk: dict[int, list[dict[str, Any]]],
    sb_keys: list[str],
    pid_keys: list[str],
    od_keys: list[tuple[str, float]],
    outer_M: int = 200,
    inner_B: int = 200,
    seed: int = 42,
    alpha_level: float = ALPHA_FWER_ONE,
    reject_alpha: float = ALPHA_DIM_CONSERVATIVE,
) -> dict[str, Any]:
    """Run all 4 frozen data-layer boundary-H0 coarse-grained pipeline diagnostic scenarios.

    Scenarios (run in BOTH HUC-02 cluster and synchronized WY block dimensions; NO sign-flip
    symmetry assumption; full grid matching & ratio recomputation inside every outer MC draw
    and inner bootstrap replicate):
      1. DGP-Comp-Match-H1  (iso-width matching with data-layer rescaled hf95 at exact H0=0)
      2. DGP-Comp-Match-H41 (risk-constrained od_sweep matching with data-layer rescaled p95_w at H0=0)
      3. DGP-Comp-NI        (H6.norm.3 exact +5% shifted NI boundary via 1.05x data-layer scaling)
      4. DGP-IUT-LFC-H4     (least-favorable IUT: H4.1 at 0, H4.2/H4.3 strongly under H1 via 0.25x)
      5. DGP-IUT-LFC-H3     (least-favorable IUT: H3.2 at +5% NI boundary 0, H3.1/3.3/3.4 strongly H1)
    """
    rng = np.random.Generator(np.random.PCG64(seed))

    # Build base HUC-02 cluster map
    huc_groups: dict[str, list[int]] = {}
    for idx, rec in enumerate(basin_records_norm):
        huc_groups.setdefault(rec["huc02"], []).append(idx)
    huc_ids = sorted(huc_groups.keys())
    n_huc = len(huc_ids)

    wys = sorted(wy_basin_norm.keys())
    n_wy = len(wys)
    n_basins = len(basin_records_norm)

    metrics_list = ("hf95", "hf95_untruncated", "mean_w", "p95_w", "ex15")

    def _pack_basin_arrays(recs: list[dict[str, Any]]) -> dict[str, dict[str, np.ndarray]]:
        packed: dict[str, dict[str, np.ndarray]] = {}
        for m in recs[0]["methods"].keys():
            d = {
                k: np.array(
                    [np.nan if r["methods"][m].get(k) is None else float(r["methods"][m][k]) for r in recs],
                    dtype=float,
                )
                for k in metrics_list
            }
            d["hf95_log1p_z"] = np.where(np.isfinite(d["hf95_untruncated"]), np.log1p(np.maximum(0.0, d["hf95_untruncated"])), np.nan)
            packed[m] = d
        return packed

    bn = _pack_basin_arrays(basin_records_norm)
    bs = _pack_basin_arrays(basin_records_shk)

    # Pack exact concatenated-WY sufficient stats + exact daily width quantile tables
    # (100% identical functional to the actual confirmation WY block bootstrap!)
    alpha_gate_map = {k: ag for k, ag in od_keys}
    p95_needed = {"db_ocsc_max"} | {k for k, _ in od_keys}
    wn = pack_wy_sufficient_stats(wy_basin_norm, wys, alpha_gate_map=alpha_gate_map, build_p95_methods=p95_needed, build_p99_methods=set())
    ws = pack_wy_sufficient_stats(wy_basin_shk, wys, alpha_gate_map=alpha_gate_map, build_p95_methods=set(), build_p99_methods=set())

    # Full-sample anchor values for exact data-layer null rescaling
    db_mw0 = float(np.nanmean(bn["db_ocsc_max"]["mean_w"]))
    db_hf0 = float(np.nanmean(bn["db_ocsc_max"]["hf95"]))
    sb_pts0 = [(float(np.nanmean(bn[k]["mean_w"])), float(np.nanmean(bn[k]["hf95"])), k) for k in sb_keys]
    h1_m0 = match_isowidth_strict(sb_pts0, db_mw0)
    h1_scale = (h1_m0["y_interp"] / max(db_hf0, DENOM_EPS)) if h1_m0["feasible"] else 1.0

    od_pts0 = [
        {
            "label": k,
            "alpha_g": ag,
            "hf95": float(np.nanmean(bn[k]["hf95"])),
            "mean_w": float(np.nanmean(bn[k]["mean_w"])),
            "p95_w_p95": float(np.nanquantile(bn[k]["p95_w"], 0.95)),
            "gated_exceed_1p5x_frac": float(np.nanmean(bn[k]["ex15"])),
        }
        for k, ag in od_keys
    ]
    h4_m0 = match_od_risk_constrained_strict(od_pts0, db_hf0, tau_r=0.0)
    if h4_m0["feasible"]:
        sel0 = h4_m0["selected"]
        h41_scale = sel0["p95_w_p95"] / max(float(np.nanquantile(bn["db_ocsc_max"]["p95_w"], 0.95)), DENOM_EPS)
        h4_base_feasible = True
    else:
        min_g = min(od_pts0, key=lambda g: g["hf95"])
        h41_scale = min_g["p95_w_p95"] / max(float(np.nanquantile(bn["db_ocsc_max"]["p95_w"], 0.95)), DENOM_EPS)
        h4_base_feasible = False
    h4_hf_shift = 0.0 if h4_base_feasible else (min(g["hf95"] for g in od_pts0) - db_hf0 + 1e-4)

    # Exact declared monotone power map Z' = (1 + Z)^c - 1 so mean(log1p(Z'_db)) == 1.05 * mean(log1p(Z_exp))
    target_log1p_h6 = 1.05 * float(np.nanmean(bn["capped_exp_k20"]["hf95_log1p_z"]))
    ni_h6_power_c = _solve_log1p_ni_power(bn["db_ocsc_max"]["hf95_untruncated"], target_log1p_h6)

    mw_gpu0 = float(np.nanmean(bn["gpid_unclamped_0.015"]["mean_w"]))
    ni_h32_scale = 1.05 * (mw_gpu0 / max(db_mw0, DENOM_EPS))

    # Helper to compute one-sided dual-calibrated p-value from obs & inner boot draws
    def _dual_p(obs_val: float | None, inner_vals: list[float | None]) -> float:
        if obs_val is None or not math.isfinite(obs_val):
            return 1.0
        n_inf = sum(1 for v in inner_vals if v is None or not math.isfinite(v))
        B = len(inner_vals)
        p_pct = (1 + n_inf + sum(1 for v in inner_vals if v is not None and math.isfinite(v) and v <= 0.0)) / (B + 1)
        p_cnt = (1 + n_inf + sum(1 for v in inner_vals if v is not None and math.isfinite(v) and (v - obs_val) >= obs_val)) / (B + 1)
        return max(p_pct, p_cnt)

    # Precompute cluster index list for fast HUC resampling
    huc_idx_lists = [huc_groups[h] for h in huc_ids]

    def _draw_huc_indices(cluster_pool: list[list[int]]) -> np.ndarray:
        picks = rng.integers(0, len(cluster_pool), size=len(cluster_pool))
        out_idx: list[int] = []
        for p in picks:
            out_idx.extend(cluster_pool[int(p)])
        return np.array(out_idx, dtype=int)

    def _run_scenario_huc(scen: str) -> dict[str, Any]:
        # Build data-layer null-modified population arrays (length n_basins)
        db_hf = bn["db_ocsc_max"]["hf95"].copy()
        db_mw = bn["db_ocsc_max"]["mean_w"].copy()
        db_p95 = bn["db_ocsc_max"]["p95_w"].copy()
        db_ex = bn["db_ocsc_max"]["ex15"].copy()
        db_zh_raw = bn["db_ocsc_max"]["hf95_untruncated"].copy()
        db_s_ex = bs["db_ocsc_max"]["ex15"].copy()
        db_s_zh_raw = bs["db_ocsc_max"]["hf95_untruncated"].copy()

        if scen == "DGP-Comp-Match-H1":
            db_hf = db_hf * h1_scale
        elif scen == "DGP-Comp-Match-H41":
            db_hf = db_hf + h4_hf_shift
            db_p95 = db_p95 * h41_scale
        elif scen == "DGP-Comp-NI":
            db_zh_raw = _apply_log1p_power_map(db_zh_raw, ni_h6_power_c)
        elif scen == "DGP-IUT-LFC-H4":
            db_hf = db_hf + h4_hf_shift
            db_p95 = db_p95 * h41_scale
            db_mw = db_mw * 0.25
            db_ex = db_ex * 0.25
        elif scen == "DGP-IUT-LFC-H3":
            db_mw = db_mw * ni_h32_scale
            db_hf = db_hf * 0.25
            db_s_ex = db_s_ex * 0.25
            db_s_zh_raw = db_s_zh_raw * 0.25

        db_log1p_zh = np.where(np.isfinite(db_zh_raw), np.log1p(np.maximum(0.0, db_zh_raw)), np.nan)
        db_s_log1p_zh = np.where(np.isfinite(db_s_zh_raw), np.log1p(np.maximum(0.0, db_s_zh_raw)), np.nan)

        def _eval_vec(idx: np.ndarray) -> tuple[bool, list[float | None]]:
            if scen == "DGP-Comp-Match-H1":
                xs = float(np.nanmean(db_mw[idx]))
                pts = [(float(np.nanmean(bn[k]["mean_w"][idx])), float(np.nanmean(bn[k]["hf95"][idx])), k) for k in sb_keys]
                m = match_isowidth_strict(pts, xs)
                if not m["feasible"]:
                    return False, [None]
                return True, [float(m["y_interp"] - np.nanmean(db_hf[idx]))]
            if scen in ("DGP-Comp-Match-H41", "DGP-IUT-LFC-H4"):
                rs = float(np.nanmean(db_hf[idx]))
                opts = [
                    {
                        "label": k,
                        "alpha_g": ag,
                        "hf95": float(np.nanmean(bn[k]["hf95"][idx])),
                        "mean_w": float(np.nanmean(bn[k]["mean_w"][idx])),
                        "p95_w_p95": float(np.nanquantile(bn[k]["p95_w"][idx], 0.95)),
                        "gated_exceed_1p5x_frac": float(np.nanmean(bn[k]["ex15"][idx])),
                    }
                    for k, ag in od_keys
                ]
                m = match_od_risk_constrained_strict(opts, rs, tau_r=0.0)
                if not m["feasible"]:
                    return False, [None] if scen == "DGP-Comp-Match-H41" else [None, None, None]
                sel = m["selected"]
                d41 = float(sel["p95_w_p95"] - np.nanquantile(db_p95[idx], 0.95))
                if scen == "DGP-Comp-Match-H41":
                    return True, [d41]
                d42 = float(sel["mean_w"] - np.nanmean(db_mw[idx]))
                d43 = float(sel["gated_exceed_1p5x_frac"] - np.nanmean(db_ex[idx]))
                return True, [d41, d42, d43]
            if scen == "DGP-Comp-NI":
                d, _ = _safe_ni_stat(float(np.nanmean(db_log1p_zh[idx])), float(np.nanmean(bn["capped_exp_k20"]["hf95_log1p_z"][idx])), 0.05)
                return (d is not None), [d]
            # DGP-IUT-LFC-H3
            d31 = float(np.nanmean(bn["gpid_unclamped_0.015"]["hf95"][idx]) - np.nanmean(db_hf[idx]))
            d32, _ = _safe_ni_stat(float(np.nanmean(db_mw[idx])), float(np.nanmean(bn["gpid_unclamped_0.015"]["mean_w"][idx])), 0.05)
            d33 = float(np.nanmean(bs["gpid_clamped_loose_0.020"]["ex15"][idx]) - np.nanmean(db_s_ex[idx]))
            d34, _ = _safe_ni_stat(float(np.nanmean(db_s_log1p_zh[idx])), float(np.nanmean(bs["gpid_clamped_loose_0.020"]["hf95_log1p_z"][idx])), 0.05)
            ok = (d32 is not None) and (d34 is not None)
            return ok, [d31, d32, d33, d34]

        rejections = 0
        inestimable_outer = 0
        for _ in range(outer_M):
            outer_picks = rng.integers(0, n_huc, size=n_huc)
            pseudo_clusters = [huc_idx_lists[int(p)] for p in outer_picks]
            outer_idx = np.array([i for cl in pseudo_clusters for i in cl], dtype=int)
            ok_o, obs_vec = _eval_vec(outer_idx)
            if not ok_o:
                inestimable_outer += 1
                continue
            n_c = len(obs_vec)
            inner_lists: list[list[float | None]] = [[] for _ in range(n_c)]
            feas_in = 0
            for _b in range(inner_B):
                in_idx = _draw_huc_indices(pseudo_clusters)
                ok_i, iv = _eval_vec(in_idx)
                if ok_i:
                    feas_in += 1
                    for j in range(n_c):
                        inner_lists[j].append(iv[j])
                else:
                    for j in range(n_c):
                        inner_lists[j].append(None)
            if (feas_in / inner_B) < FEASIBILITY_ENTRY_GATE:
                inestimable_outer += 1
                continue
            p_iut = max(_dual_p(obs_vec[j], inner_lists[j]) for j in range(n_c))
            if p_iut < reject_alpha:
                rejections += 1

        rate = rejections / outer_M
        ci_lo, ci_hi = clopper_pearson_ci(rejections, outer_M, alpha=0.05)
        passed = bool((rate <= 0.06) and (ci_lo <= alpha_level))
        return {
            "dimension": "HUC-02",
            "scenario": scen,
            "outer_M": outer_M,
            "inner_B": inner_B,
            "reject_alpha": reject_alpha,
            "rejections": rejections,
            "inestimable_outer": inestimable_outer,
            "empirical_type1_rate": float(rate),
            "clopper_pearson_95_ci": [float(ci_lo), float(ci_hi)],
            "pass_gate": passed,
        }

    def _exact_p95_batch(
        tables: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]],
        y_draws_2d: np.ndarray,
        scale: float = 1.0,
    ) -> np.ndarray:
        """Vectorized bit-exact concatenated WY 95th quantile across a batch of draws (shape B x n_wy).

        Returns array of shape (B,) containing cross-basin 95th quantile of basin p95_w for each draw.
        """
        B_n = y_draws_2d.shape[0]
        n_b_l = len(tables)
        C = np.zeros((B_n, n_wy), dtype=np.int32)
        for y in range(n_wy):
            C[:, y] = np.sum(y_draws_2d == y, axis=1)
        basin_p95 = np.empty((B_n, n_b_l), dtype=np.float64)
        for b, (yr_lens, base_cnt, uniq, cum, yr_sorted) in enumerate(tables):
            tot = C @ yr_lens
            pos = 0.95 * (tot - 1)
            lo_rank = np.floor(pos).astype(np.int32) + 1
            hi_rank = np.ceil(pos).astype(np.int32) + 1
            frac = pos - np.floor(pos)
            base = C @ base_cnt
            tot_cum = C @ cum
            lo_need = (lo_rank - base)[:, None]
            hi_need = (hi_rank - base)[:, None]
            j_lo = np.argmax(tot_cum >= lo_need, axis=1)
            j_hi = np.argmax(tot_cum >= hi_need, axis=1)
            vals = uniq[j_lo] + frac * (uniq[j_hi] - uniq[j_lo])
            bad = (tot == 0) | (lo_rank <= base)
            if np.any(bad):
                for r in np.where(bad)[0]:
                    if tot[r] == 0:
                        vals[r] = np.nan
                    else:
                        concat = np.concatenate([yr_sorted[int(y)] for y in y_draws_2d[r] if len(yr_sorted[int(y)]) > 0])
                        vals[r] = float(np.quantile(concat, 0.95))
            basin_p95[:, b] = vals * scale
        return np.nanquantile(basin_p95, 0.95, axis=1)

    def _run_scenario_wy(scen: str) -> dict[str, Any]:
        # Exact concatenated-WY population anchor on full set y_all = [0, 1, ..., n_wy-1]
        # Identical functional to actual WY block bootstrap:
        #   hf95 = sum(hf95_sum)/sum(n_hf95); log1p(Z_H) = mean_b(log1p(sum(zh_sum)/sum(n_hf95)));
        #   ex15 = mean_b(1{sum(gated_loss_sum)/sum(gated_w_sum) > 1.5*ag}); p95_w = exact concatenated daily quantile.
        y_all = np.arange(n_wy, dtype=int)
        db0 = _eval_wy_method_concat(wn["db_ocsc_max"], y_all, need_p95=True)
        wy_db_mw0 = float(np.nanmean(db0["mw_b"]))
        wy_db_hf0 = float(np.nanmean(db0["hf95_b"]))
        wy_db_p95_0 = float(np.nanquantile(db0["p95_b"], 0.95))

        wy_sb_pts0 = []
        for k in sb_keys:
            evk = _eval_wy_method_concat(wn[k], y_all)
            wy_sb_pts0.append((float(np.nanmean(evk["mw_b"])), float(np.nanmean(evk["hf95_b"])), k))
        wy_h1_m0 = match_isowidth_strict(wy_sb_pts0, wy_db_mw0)
        wy_h1_scale = (wy_h1_m0["y_interp"] / max(wy_db_hf0, DENOM_EPS)) if wy_h1_m0["feasible"] else 1.0

        wy_od_pts0 = []
        for k, ag in od_keys:
            evk = _eval_wy_method_concat(wn[k], y_all, need_p95=True)
            wy_od_pts0.append({
                "label": k,
                "alpha_g": ag,
                "hf95": float(np.nanmean(evk["hf95_b"])),
                "mean_w": float(np.nanmean(evk["mw_b"])),
                "p95_w_p95": float(np.nanquantile(evk["p95_b"], 0.95)),
                "gated_exceed_1p5x_frac": float(np.nanmean(evk["ex15_b"])),
            })
        wy_h4_m0 = match_od_risk_constrained_strict(wy_od_pts0, wy_db_hf0, tau_r=0.0)
        if wy_h4_m0["feasible"]:
            wy_h41_scale = wy_h4_m0["selected"]["p95_w_p95"] / max(wy_db_p95_0, DENOM_EPS)
            wy_h4_hf_shift = 0.0
        else:
            min_g = min(wy_od_pts0, key=lambda g: g["hf95"])
            wy_h41_scale = min_g["p95_w_p95"] / max(wy_db_p95_0, DENOM_EPS)
            wy_h4_hf_shift = min_g["hf95"] - wy_db_hf0 + 1e-4

        ce0 = _eval_wy_method_concat(wn["capped_exp_k20"], y_all)
        wy_ni_h6_power_c = _solve_log1p_ni_power(db0["zh_b"], 1.05 * float(np.nanmean(ce0["log1p_zh_b"])))
        gpu0 = _eval_wy_method_concat(wn["gpid_unclamped_0.015"], y_all)
        wy_ni_h32_scale = 1.05 * (float(np.nanmean(gpu0["mw_b"])) / max(wy_db_mw0, DENOM_EPS))

        # Scenario-specific data-layer transforms per Supplementary Section S2.6:
        # - DGP-Comp-NI: exact power map Z' = (1 + Z)^c - 1 on concatenated basin Z_H
        # - DGP-IUT-LFC-H4 / H3: direct ex15 * 0.25 scaling on concatenated basin ex15
        db_hf_sc = wy_h1_scale if scen == "DGP-Comp-Match-H1" else (0.25 if scen == "DGP-IUT-LFC-H3" else 1.0)
        db_hf_sh = wy_h4_hf_shift if scen in ("DGP-Comp-Match-H41", "DGP-IUT-LFC-H4") else 0.0
        db_p95_sc = wy_h41_scale if scen in ("DGP-Comp-Match-H41", "DGP-IUT-LFC-H4") else 1.0
        db_mw_sc = 0.25 if scen == "DGP-IUT-LFC-H4" else (wy_ni_h32_scale if scen == "DGP-IUT-LFC-H3" else 1.0)
        db_ex15_mult = 0.25 if scen == "DGP-IUT-LFC-H4" else 1.0
        db_zh_pow = wy_ni_h6_power_c if scen == "DGP-Comp-NI" else 1.0
        db_s_ex15_mult = 0.25 if scen == "DGP-IUT-LFC-H3" else 1.0
        db_s_zh_sc = 0.25 if scen == "DGP-IUT-LFC-H3" else 1.0

        def _eval_wy_batch(y_draws_2d: np.ndarray) -> tuple[list[bool], list[list[float | None]]]:
            B_n = y_draws_2d.shape[0]
            # Vectorized multiplicity matrix (B_n, n_wy)
            C = np.zeros((B_n, n_wy), dtype=np.float64)
            for y in range(n_wy):
                C[:, y] = np.sum(y_draws_2d == y, axis=1)

            def _concat_hf(ent: dict[str, Any], sc: float = 1.0, sh: float = 0.0) -> np.ndarray:
                nh = C @ ent["n_hf95"]
                hs = C @ ent["hf95_sum"]
                with np.errstate(divide="ignore", invalid="ignore"):
                    b = np.where(nh > 0.0, (hs / nh) * sc + sh, np.nan)
                return np.nanmean(b, axis=1)

            def _concat_log1p_zh(ent: dict[str, Any], sc: float = 1.0, power_c: float = 1.0) -> np.ndarray:
                nh = C @ ent["n_hf95"]
                zs = C @ ent["hf95_z_sum"]
                with np.errstate(divide="ignore", invalid="ignore"):
                    zb = np.where(nh > 0.0, (zs / nh) * sc, np.nan)
                    if abs(power_c - 1.0) >= 1e-15:
                        zb = np.where(np.isfinite(zb), np.expm1(power_c * np.log1p(np.maximum(0.0, zb))), np.nan)
                    lzb = np.where(np.isfinite(zb), np.log1p(np.maximum(0.0, zb)), np.nan)
                return np.nanmean(lzb, axis=1)

            def _concat_mw(ent: dict[str, Any], sc: float = 1.0) -> np.ndarray:
                nv = C @ ent["n_valid"]
                ws_m = C @ ent["w_sum"]
                with np.errstate(divide="ignore", invalid="ignore"):
                    b = np.where(nv > 0.0, (ws_m / nv) * sc, np.nan)
                return np.nanmean(b, axis=1)

            def _concat_ex15(ent: dict[str, Any], ex15_mult: float = 1.0) -> np.ndarray:
                gw = C @ ent["gated_w_sum"]
                gl = C @ ent["gated_loss_sum"]
                ag = ent["alpha_gate_ref"]
                with np.errstate(divide="ignore", invalid="ignore"):
                    gb = np.where(gw > 0.0, gl / gw, np.nan)
                ex = np.where(np.isfinite(gb), (gb > 1.5 * ag).astype(np.float64) * ex15_mult, np.nan)
                return np.nanmean(ex, axis=1)

            oks: list[bool] = []
            vecs: list[list[float | None]] = []

            if scen == "DGP-Comp-Match-H1":
                db_mw_v = _concat_mw(wn["db_ocsc_max"], db_mw_sc)
                db_hf_v = _concat_hf(wn["db_ocsc_max"], db_hf_sc)
                sb_mw = {k: _concat_mw(wn[k]) for k in sb_keys}
                sb_hf = {k: _concat_hf(wn[k]) for k in sb_keys}
                for r in range(B_n):
                    pts = [(float(sb_mw[k][r]), float(sb_hf[k][r]), k) for k in sb_keys]
                    m = match_isowidth_strict(pts, float(db_mw_v[r]))
                    if not m["feasible"]:
                        oks.append(False)
                        vecs.append([None])
                    else:
                        oks.append(True)
                        vecs.append([float(m["y_interp"] - db_hf_v[r])])
                return oks, vecs

            if scen in ("DGP-Comp-Match-H41", "DGP-IUT-LFC-H4"):
                db_hf_v = _concat_hf(wn["db_ocsc_max"], 1.0, db_hf_sh)
                db_p95_v = _exact_p95_batch(wn["db_ocsc_max"]["p95_table"], y_draws_2d, scale=db_p95_sc)
                db_mw_v = _concat_mw(wn["db_ocsc_max"], db_mw_sc) if scen == "DGP-IUT-LFC-H4" else None
                db_ex_v = _concat_ex15(wn["db_ocsc_max"], ex15_mult=db_ex15_mult) if scen == "DGP-IUT-LFC-H4" else None
                od_hf = {k: _concat_hf(wn[k]) for k, _ in od_keys}
                od_mw = {k: _concat_mw(wn[k]) for k, _ in od_keys}
                od_p95 = {k: _exact_p95_batch(wn[k]["p95_table"], y_draws_2d) for k, _ in od_keys}
                od_ex = {k: _concat_ex15(wn[k]) for k, _ in od_keys}
                for r in range(B_n):
                    opts = [
                        {
                            "label": k,
                            "alpha_g": ag,
                            "hf95": float(od_hf[k][r]),
                            "mean_w": float(od_mw[k][r]),
                            "p95_w_p95": float(od_p95[k][r]),
                            "gated_exceed_1p5x_frac": float(od_ex[k][r]),
                        }
                        for k, ag in od_keys
                    ]
                    m = match_od_risk_constrained_strict(opts, float(db_hf_v[r]), tau_r=0.0)
                    if not m["feasible"]:
                        oks.append(False)
                        vecs.append([None] if scen == "DGP-Comp-Match-H41" else [None, None, None])
                        continue
                    sel = m["selected"]
                    d41 = float(sel["p95_w_p95"] - db_p95_v[r])
                    if scen == "DGP-Comp-Match-H41":
                        oks.append(True)
                        vecs.append([d41])
                    else:
                        d42 = float(sel["mean_w"] - db_mw_v[r])
                        d43 = float(sel["gated_exceed_1p5x_frac"] - db_ex_v[r])
                        oks.append(True)
                        vecs.append([d41, d42, d43])
                return oks, vecs

            if scen == "DGP-Comp-NI":
                db_lzh = _concat_log1p_zh(wn["db_ocsc_max"], sc=1.0, power_c=db_zh_pow)
                ce_lzh = _concat_log1p_zh(wn["capped_exp_k20"], sc=1.0, power_c=1.0)
                for r in range(B_n):
                    d, _ = _safe_ni_stat(float(db_lzh[r]), float(ce_lzh[r]), 0.05)
                    oks.append(d is not None)
                    vecs.append([d])
                return oks, vecs

            # DGP-IUT-LFC-H3
            db_hf_v = _concat_hf(wn["db_ocsc_max"], db_hf_sc)
            gpu_hf_v = _concat_hf(wn["gpid_unclamped_0.015"])
            db_mw_v = _concat_mw(wn["db_ocsc_max"], db_mw_sc)
            gpu_mw_v = _concat_mw(wn["gpid_unclamped_0.015"])
            db_sex_v = _concat_ex15(ws["db_ocsc_max"], ex15_mult=db_s_ex15_mult)
            gpl_sex_v = _concat_ex15(ws["gpid_clamped_loose_0.020"])
            db_szh_v = _concat_log1p_zh(ws["db_ocsc_max"], sc=db_s_zh_sc)
            gpl_szh_v = _concat_log1p_zh(ws["gpid_clamped_loose_0.020"])
            for r in range(B_n):
                d31 = float(gpu_hf_v[r] - db_hf_v[r])
                d32, _ = _safe_ni_stat(float(db_mw_v[r]), float(gpu_mw_v[r]), 0.05)
                d33 = float(gpl_sex_v[r] - db_sex_v[r])
                d34, _ = _safe_ni_stat(float(db_szh_v[r]), float(gpl_szh_v[r]), 0.05)
                ok = (d32 is not None) and (d34 is not None)
                oks.append(ok)
                vecs.append([d31, d32, d33, d34])
            return oks, vecs

        rejections = 0
        inestimable_outer = 0
        outer_draws = rng.integers(0, n_wy, size=(outer_M, n_wy))
        outer_oks, outer_vecs = _eval_wy_batch(outer_draws)
        for m_idx in range(outer_M):
            if not outer_oks[m_idx]:
                inestimable_outer += 1
                continue
            obs_vec = outer_vecs[m_idx]
            outer_y = outer_draws[m_idx]
            inner_idx_sel = rng.integers(0, n_wy, size=(inner_B, n_wy))
            inner_draws = outer_y[inner_idx_sel]
            in_oks, in_vecs = _eval_wy_batch(inner_draws)
            feas_in = sum(1 for o in in_oks if o)
            if (feas_in / inner_B) < FEASIBILITY_ENTRY_GATE:
                inestimable_outer += 1
                continue
            n_c = len(obs_vec)
            inner_lists: list[list[float | None]] = [
                [in_vecs[b][j] if in_oks[b] else None for b in range(inner_B)]
                for j in range(n_c)
            ]
            p_iut = max(_dual_p(obs_vec[j], inner_lists[j]) for j in range(n_c))
            if p_iut < reject_alpha:
                rejections += 1

        rate = rejections / outer_M
        ci_lo, ci_hi = clopper_pearson_ci(rejections, outer_M, alpha=0.05)
        passed = bool((rate <= 0.06) and (ci_lo <= alpha_level))
        return {
            "dimension": "WY-block",
            "scenario": scen,
            "outer_M": outer_M,
            "inner_B": inner_B,
            "reject_alpha": reject_alpha,
            "rejections": rejections,
            "inestimable_outer": inestimable_outer,
            "empirical_type1_rate": float(rate),
            "clopper_pearson_95_ci": [float(ci_lo), float(ci_hi)],
            "pass_gate": passed,
        }

    scenarios = (
        "DGP-Comp-Match-H1",
        "DGP-Comp-Match-H41",
        "DGP-Comp-NI",
        "DGP-IUT-LFC-H4",
        "DGP-IUT-LFC-H3",
    )
    results_huc = [_run_scenario_huc(s) for s in scenarios]
    results_wy = [_run_scenario_wy(s) for s in scenarios]
    all_runs = results_huc + results_wy
    max_rate = max(r["empirical_type1_rate"] for r in all_runs)
    all_passed = all(r["pass_gate"] for r in all_runs)
    return {
        "role": "coarse_grained_pipeline_calibration_diagnostic_not_asymptotic_proof",
        "wy_aggregation_mode": "exact_concatenated_daily_trajectory_sufficient_stats_and_exact_daily_width_quantiles",
        "outer_M": outer_M,
        "inner_B": inner_B,
        "nominal_alpha_one_sided": alpha_level,
        "per_dimension_conservative_reject_alpha": reject_alpha,
        "dev48_huc02_clusters_observed": n_huc,
        "dev48_water_years_observed": n_wy,
        "huc02_results": results_huc,
        "wy_results": results_wy,
        "max_empirical_type1_rate": float(max_rate),
        "all_scenarios_passed": all_passed,
    }


def run_inestimable_injection_tests(loader_fn: Any = None) -> dict[str, Any]:
    """Deterministic injection tests verifying all 3 statistical exits AND full end-to-end data-entry contracts."""
    import csv
    import datetime as _dt
    import pathlib as _pl
    import tempfile as _tf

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
    from src.evaluation.metrics import eval_basin
    from src.ocsc.db_ocsc import calibrate_offline_crc, run_db_ocsc_basin
    from src.ocsc.envelope import ALPHA_01, EPS_LOG
    from src.ocsc.gates import build_fixed_seasonal_gate, build_hydro_gates

    # Test 1: out of common support (all od_sweep risks > r_star)
    fake_od = [
        {"label": "od_a", "alpha_g": 0.05, "hf95": 0.09, "mean_w": 3.0, "p95_w_p95": 10.0, "gated_exceed_1p5x_frac": 0.1},
        {"label": "od_b", "alpha_g": 0.03, "hf95": 0.08, "mean_w": 4.0, "p95_w_p95": 12.0, "gated_exceed_1p5x_frac": 0.05},
    ]
    t1 = match_od_risk_constrained_strict(fake_od, r_star=0.05, tau_r=0.0)
    t1_pass = (not t1["feasible"]) and (t1["status"] == "inestimable_out_of_common_support")

    # Test 2: bootstrap feasibility < 0.95 (6% infeasible)
    dummy_obs = {
        fk: {
            "status": "ok",
            "feasible": True,
            "components": {f"{fk}.1": 0.05},
            "practical_pass": True,
            "practical_detail": {},
        }
        for fk in ("H1", "H2", "H3", "H4", "H5", "H6")
    }
    boot_ok = [dummy_obs for _ in range(100)]
    boot_corrupt = []
    for i in range(100):
        item = {fk: dict(dummy_obs[fk]) for fk in dummy_obs}
        if i < 6:
            item["H4"] = {
                "status": "inestimable_out_of_common_support",
                "feasible": False,
                "components": {"H4.1": None},
                "practical_pass": False,
                "practical_detail": {},
            }
        boot_corrupt.append(item)
    res_t2 = evaluate_confirmation_families(dummy_obs, boot_corrupt, boot_ok)
    t2_pass = (
        res_t2["H4"]["verdict"] == "Inestimable"
        and res_t2["H4"]["inestimable_reason"] == "inestimable_bootstrap_support_instability"
        and abs(res_t2["H4"]["match_feasible_rate_huc"] - 0.94) < 1e-12
    )

    # Test 3: zero denominator (<1e-12)
    d_ni, r_inc = _safe_ni_stat(db_val=0.01, comp_val=1e-15, margin=0.05)
    r_drop = _safe_rel_drop(comp_val=1e-15, db_val=0.0)
    t3_pass = (d_ni is None) and (r_inc is None) and (r_drop is None)

    # Test 4 (real entry-point B2): eval_basin returns None (not 0.0) on empty high-flow set
    ev_empty_hf = eval_basin(
        q_obs=[1.0, 2.0, 1.5, 2.5],
        q_tilde=[1.0, 1.8, 1.5, 2.0],
        u_out=[2.0, 2.5, 2.0, 3.0],
        w_val=[0.0, 1.0, 0.0, 1.0],
        scale=10.0,
        cal_q95=50.0,
        cal_q99=80.0,
    )
    t4_pass = (
        ev_empty_hf["n_hf95"] == 0
        and ev_empty_hf["hf95"] is None
        and ev_empty_hf["hf95_untruncated"] is None
        and ev_empty_hf["hf95_sat_freq"] is None
        and ev_empty_hf["hf95_tail_residual"] is None
        and ev_empty_hf["hf99"] is None
    )

    # Test 5 (real entry-point B2): eval_basin returns None (not 0.0) on zero gated support
    ev_zero_gate = eval_basin(
        q_obs=[1.0, 60.0, 1.5, 2.5],
        q_tilde=[1.0, 10.0, 1.5, 2.0],
        u_out=[2.0, 20.0, 2.0, 3.0],
        w_val=[0.0, 0.0, 0.0, 0.0],
        scale=10.0,
        cal_q95=50.0,
        cal_q99=80.0,
    )
    t5_pass = (ev_zero_gate["gated_w_sum"] == 0.0) and (ev_zero_gate["gated"] is None)

    # Test 6 (end-to-end B2): real load_dev48_basins on temp CSV with injected NaN Q_obs,
    # negative USGS Q_obs (-999.0), NaN Q_hat, and NaN meteorological forcing (prcp, tmax, swe)
    # in BOTH cal and val_dev splits -> filtered calibration -> DB-OCSC + ALL 9 baseline runners
    # (verified zero state mutation by exact parity vs compressed valid-only trajectories) -> eval_basin.
    if loader_fn is None:
        from experiments.exp001_theory_and_dev48_freeze.run_exp001 import load_dev48_basins as loader_fn

    fieldnames = [
        "basin_id", "date", "split", "water_year", "tier_regime", "huc_02",
        "q_obs_mm_d", "q_hat_mm_d", "prcp_mm_d", "tmax_c", "swe_mm",
        "cal_q95_mm_d", "cal_q99_mm_d", "area_gages2_km2",
    ]
    rows_csv: list[dict[str, Any]] = []
    # 40 cal days (2000-01-01..2000-02-09) with injected invalid obs/pred/forcing
    d0 = _dt.date(2000, 1, 1)
    for i in range(40):
        dt_s = (d0 + _dt.timedelta(days=i)).isoformat()
        qo = 1.5 + 0.2 * (i % 7)
        qh = 1.4 + 0.15 * (i % 5)
        prcp = 2.0 if (i % 4 == 0) else 0.1
        tmax = 5.0
        swe = max(0.0, 20.0 - 0.3 * i)
        if i == 5:
            qo = float("nan")
        elif i == 10:
            qo = -999.0
        elif i == 15:
            qh = float("nan")
        elif i == 20:
            prcp = float("nan")
        elif i == 28:
            tmax = float("nan")
        elif i == 32:
            swe = float("nan")
        rows_csv.append({
            "basin_id": "99999999", "date": dt_s, "split": "cal", "water_year": 2000,
            "tier_regime": "humid", "huc_02": "01",
            "q_obs_mm_d": qo, "q_hat_mm_d": qh, "prcp_mm_d": prcp, "tmax_c": tmax, "swe_mm": swe,
            "cal_q95_mm_d": 5.0, "cal_q99_mm_d": 10.0, "area_gages2_km2": 100.0,
        })
    # 12 val_dev days (2000-10-01..2000-10-12) with injected invalid obs/pred/forcing
    # Note: prcp NaN at j=5 propagates to p3 at j=5,6,7; swe NaN at j=9 affects swe[9] (and swe_prev at j=12, out of range)
    d1 = _dt.date(2000, 10, 1)
    for j in range(12):
        dt_s = (d1 + _dt.timedelta(days=j)).isoformat()
        qo = 2.0 + (6.0 if j == 10 else 0.2 * j)
        qh = 1.8 + 0.1 * j
        prcp = 5.0 if j in (0, 10) else 0.2
        tmax = 6.0
        swe = max(0.0, 10.0 - 0.5 * j)
        if j == 1:
            qo = float("nan")
        elif j == 2:
            qo = -999.0
        elif j == 3:
            qh = float("nan")
        elif j == 5:
            prcp = float("nan")
        elif j == 8:
            tmax = float("nan")
        elif j == 9:
            swe = float("nan")
        rows_csv.append({
            "basin_id": "99999999", "date": dt_s, "split": "val_dev", "water_year": 2001,
            "tier_regime": "humid", "huc_02": "01",
            "q_obs_mm_d": qo, "q_hat_mm_d": qh, "prcp_mm_d": prcp, "tmax_c": tmax, "swe_mm": swe,
            "cal_q95_mm_d": 5.0, "cal_q99_mm_d": 10.0, "area_gages2_km2": 100.0,
        })

    with _tf.TemporaryDirectory(prefix="b2_e2e_inj_") as tmpd:
        csv_p = _pl.Path(tmpd) / "synthetic_invalid.csv"
        with csv_p.open("w", encoding="utf-8", newline="") as f:
            w_csv = csv.DictWriter(f, fieldnames=fieldnames)
            w_csv.writeheader()
            w_csv.writerows(rows_csv)
        loaded = loader_fn(csv_p)

    b = loaded["99999999"]
    vc = b["valid_cal"]
    vv = b["valid_val"]
    # Verify loader detected all invalid cal & val_dev entries and kept NaN q_hat as NaN (not 0.0)
    expected_vv = [True, False, False, False, True, False, False, False, False, False, True, True]
    loader_ok = (
        vv == expected_vv
        and (not vc[5]) and (not vc[10]) and (not vc[15])
        and (not vc[20]) and (not vc[21]) and (not vc[22])
        and (not vc[28]) and (not vc[32]) and (not vc[35])
        and math.isnan(b["q_tilde_cal"][15])
        and math.isnan(b["q_tilde_val"][3])
    )

    # Filtered calibration (identical to run_exp001.py)
    qo_cv = [x for x, m in zip(b["q_obs_cal"], vc) if m]
    qt_cv = [x for x, m in zip(b["q_tilde_cal"], vc) if m]
    p3_cv = [x for x, m in zip(b["p3_cal"], vc) if m]
    m3_cv = [x for x, m in zip(b["m3_cal"], vc) if m]
    dt_cv = [x for x, m in zip(b["dates_cal"], vc) if m]
    gi = build_hydro_gates(qt_cv, p3_cv, m3_cv, b["q_tilde_val"], b["p3_val"], b["m3_val"])
    cs = sorted(math.log(o + EPS_LOG) - math.log(q + EPS_LOG) for o, q in zip(qo_cv, qt_cv))
    q_bscp = empirical_quantile_sorted(cs, 1.0 - ALPHA_01)
    th0 = max(0.0, calibrate_offline_crc(qo_cv, qt_cv, b["scale"], 0.02))
    qo_g = [o for o, w in zip(qo_cv, gi["wc_bin"]) if w > 0.0]
    qt_g = [q for q, w in zip(qt_cv, gi["wc_bin"]) if w > 0.0]
    th1 = max(th0, calibrate_offline_crc(qo_g, qt_g, b["scale"], 0.03)) if qo_g else th0
    wf_seas = build_fixed_seasonal_gate(dt_cv, qo_cv, b["dates_val"], 0.3)
    cal_ok = (
        all(math.isfinite(x) for x in cs)
        and math.isfinite(q_bscp)
        and math.isfinite(th0)
        and math.isfinite(th1)
        and math.isfinite(gi["thresholds"]["q85"])
        and math.isfinite(gi["thresholds"]["p90"])
        and all(math.isfinite(w) for w in wf_seas)
    )

    qo_v, qt_v, w_v, sc = b["q_obs_val"], b["q_tilde_val"], gi["we_bin"], b["scale"]
    valid_idxs = [i for i, m in enumerate(vv) if m]
    qo_c = [qo_v[i] for i in valid_idxs]
    qt_c = [qt_v[i] for i in valid_idxs]
    w_c = [w_v[i] for i in valid_idxs]

    # DB-OCSC end-to-end check
    u_db, st_db = run_db_ocsc_basin(qo_v, qt_v, w_v, sc, th0, th1, valid_mask=vv, return_traces=True)
    u_db_comp, _ = run_db_ocsc_basin(qo_c, qt_c, w_c, sc, th0, th1)
    lb_tr, lg_tr = st_db["lam_b_trace"], st_db["lam_g_trace"]
    db_state_skipped = all(
        lb_tr[i + 1] == lb_tr[i] and lg_tr[i + 1] == lg_tr[i]
        for i, m in enumerate(vv) if not m
    )
    ev_db = eval_basin(qo_v, qt_v, u_db, w_v, sc, b["cal_q95"], b["cal_q99"], valid_mask=vv)
    db_ok = (
        db_state_skipped
        and st_db["n_valid_days"] == len(valid_idxs)
        and st_db["layer_a_uncond_identity_err"] < 1e-12
        and st_db["layer_a_gated_identity_err"] < 1e-12
        and all(math.isnan(u_db[i]) for i, m in enumerate(vv) if not m)
        and all(math.isfinite(u_db[i]) and abs(u_db[i] - uc) < 1e-12 for i, uc in zip(valid_idxs, u_db_comp))
        and ev_db["n_valid"] == len(valid_idxs)
        and ev_db["mean_w"] is not None and math.isfinite(ev_db["mean_w"])
    )

    # ALL 9 baseline runners: exact parity vs compressed valid-only trajectory proves ZERO state update on invalid days
    baseline_pairs = {
        "aci_01_log": (
            run_aci_logspace(qo_v, qt_v, q_bscp, valid_mask=vv),
            run_aci_logspace(qo_c, qt_c, q_bscp),
        ),
        "dtaci_01": (
            run_dtaci(qo_v, qt_v, cs, valid_mask=vv),
            run_dtaci(qo_c, qt_c, cs),
        ),
        "agaci_01": (
            run_agaci(qo_v, qt_v, cs, sc, valid_mask=vv),
            run_agaci(qo_c, qt_c, cs, sc),
        ),
        "sb_ocsc": (
            run_sb_ocsc(qo_v, qt_v, sc, th0, 0.02, valid_mask=vv),
            run_sb_ocsc(qo_c, qt_c, sc, th0, 0.02),
        ),
        "pid_risk": (
            run_pid_risk(qo_v, qt_v, sc, th0, 0.02, valid_mask=vv),
            run_pid_risk(qo_c, qt_c, sc, th0, 0.02),
        ),
        "gated_pid_unclamped": (
            run_gated_pid(qo_v, qt_v, w_v, sc, th0, th1, 0.015, clamp_u_nonneg=False, valid_mask=vv),
            run_gated_pid(qo_c, qt_c, w_c, sc, th0, th1, 0.015, clamp_u_nonneg=False),
        ),
        "gated_pid_clamped": (
            run_gated_pid(qo_v, qt_v, w_v, sc, th0, th1, 0.020, clamp_u_nonneg=True, valid_mask=vv),
            run_gated_pid(qo_c, qt_c, w_c, sc, th0, th1, 0.020, clamp_u_nonneg=True),
        ),
        "offline_dual_crc": (
            run_offline_dual_crc(qt_v, w_v, sc, th0, th1, valid_mask=vv),
            run_offline_dual_crc(qt_c, w_c, sc, th0, th1),
        ),
        "rolling_rc_original": (
            run_rolling_rc_original(qo_v, qt_v, sc, th0, valid_mask=vv),
            run_rolling_rc_original(qo_c, qt_c, sc, th0),
        ),
        "rolling_residual_recal": (
            run_rolling_residual_recal(b["q_obs_cal"], b["q_tilde_cal"], qo_v, qt_v, sc, 0.02, recal_stride=2, valid_mask_cal=vc, valid_mask=vv),
            run_rolling_residual_recal(qo_cv, qt_cv, qo_c, qt_c, sc, 0.02, recal_stride=2),
        ),
    }
    baselines_e2e_status: dict[str, bool] = {}
    for bname, (u_full, u_comp) in baseline_pairs.items():
        ev_b = eval_basin(qo_v, qt_v, u_full, w_v, sc, b["cal_q95"], b["cal_q99"], valid_mask=vv)
        ok_b = (
            all(math.isnan(u_full[i]) for i, m in enumerate(vv) if not m)
            and all(math.isfinite(u_full[i]) and abs(u_full[i] - uc) < 1e-12 for i, uc in zip(valid_idxs, u_comp))
            and ev_b["n_valid"] == len(valid_idxs)
            and ev_b["mean_w"] is not None and math.isfinite(ev_b["mean_w"])
        )
        baselines_e2e_status[bname] = ok_b

    t6_pass = bool(loader_ok and cal_ok and db_ok and all(baselines_e2e_status.values()))

    all_ok = bool(t1_pass and t2_pass and t3_pass and t4_pass and t5_pass and t6_pass)
    return {
        "out_of_common_support_exit_passed": t1_pass,
        "bootstrap_support_instability_exit_passed": t2_pass,
        "zero_denominator_exit_passed": t3_pass,
        "empty_highflow_eval_basin_null_passed": t4_pass,
        "zero_gated_support_eval_basin_null_passed": t5_pass,
        "invalid_day_nan_negative_forcing_e2e_passed": t6_pass,
        "invalid_day_e2e_detail": {
            "loader_nan_neg_forcing_mask_passed": loader_ok,
            "filtered_calibration_passed": cal_ok,
            "db_ocsc_zero_state_mutation_passed": db_ok,
            "baselines_zero_state_mutation_passed": baselines_e2e_status,
        },
        "all_injection_tests_passed": all_ok,
    }


def compute_conditional_mde(
    rehearsal_detail: dict[str, Any],
    n_huc_dev: int,
    n_wy_dev: int,
    power: float = 0.80,
    alpha_one: float = ALPHA_FWER_ONE,
) -> dict[str, Any]:
    """Compute conditional procedural MDE on dev48 (explicitly NOT an unconditional 623 guarantee)."""
    from scipy.stats import norm

    z_mult = float(norm.ppf(1.0 - alpha_one) + norm.ppf(power))
    mde_table: dict[str, Any] = {}
    for fk, fd in rehearsal_detail.items():
        comps = {}
        for cid in fd["components_huc"]:
            ch = fd["components_huc"][cid]
            cw = fd["components_wy"][cid]
            # Approximate SE from two-sided 95% CI width / (2 * 1.96) when finite
            se_h = (
                (ch["ci95_hi"] - ch["ci95_lo"]) / (2.0 * 1.959964)
                if (ch["ci95_lo"] is not None and ch["ci95_hi"] is not None)
                else None
            )
            se_w = (
                (cw["ci95_hi"] - cw["ci95_lo"]) / (2.0 * 1.959964)
                if (cw["ci95_lo"] is not None and cw["ci95_hi"] is not None)
                else None
            )
            comps[cid] = {
                "obs": ch["obs"],
                "approx_se_huc": se_h,
                "approx_se_wy": se_w,
                "mde_80pct_huc": (z_mult * se_h) if se_h is not None else None,
                "mde_80pct_wy": (z_mult * se_w) if se_w is not None else None,
            }
        mde_table[fk] = comps
    return {
        "scope_disclaimer": "Conditional procedural precision calibration on dev48 only; NOT an unconditional 623-basin power guarantee. WY-block SEs represent uncertainty conditional on the historical online trajectories across 14 water years.",
        "dev48_huc02_clusters_covered": n_huc_dev,
        "dev48_water_years_covered": n_wy_dev,
        "power_level": power,
        "nominal_alpha_one_sided": alpha_one,
        "z_multiplier": z_mult,
        "components": mde_table,
    }
