#!/usr/bin/env python3
"""
Deterministic table & publication-grade figure generator for Hydro-Shortfall-OCSC
Target venue: Environmental Modelling & Software (Elsevier, Research Article)

Reads frozen experiment summary JSON files and deterministic plotting caches:
  - paper/data/metrics.json
  - experiments/exp001..exp005/results/*.json (frozen experiment outputs)
  - paper/data/plot_conus_basins.json (671 CAMELS-US coordinates, tiers, & SB-vs-DB deltas)
  - paper/data/plot_hydro_slices.json (real daily hydrograph slices for USGS 11224500 & 06447000)
  - paper/data/reservoir_edss_exp006.json (50 ResOpsUS reservoirs, 1-5 d deterministic lead-time bounds)
  - paper/data/plot_reservoir_edss_slice.json (W. Kerr Scott Dam July 2013 flood pre-release trajectory)

Outputs:
  - paper/data/tables/tbl1_main_comparison.csv
  - paper/data/tables/tbl3_drought_loro_summary.csv
  - paper/data/tables/tbl4_reservoir_edss.csv
  - paper/data/tables/tblS1_all38_methods.csv
  - paper/data/tables/tblS1b_regime_breakdown.csv
  - paper/data/tables/tblS2_sensitivity_10x2.csv
  - paper/data/tables/tblS3_loro18_huc02.csv
  - paper/data/tables/tblS4a_confirmatory_families.csv
  - paper/data/tables/tblS4_confirmatory_components.csv
  - paper/data/tables/tblS5_multiseed_and_asym_cost.csv
  - paper/data/tables/tblS6_boundary_null.csv
  - paper/figures/fig1_study_map.{pdf,png}
  - paper/figures/fig2_operator_mechanism.{pdf,png}
  - paper/figures/fig3_pareto_frontier.{pdf,png}
  - paper/figures/fig4_tightness_shock.{pdf,png}
  - paper/figures/fig5_drought_hydrographs.{pdf,png}
  - paper/figures/fig6_loro_delay.{pdf,png}
  - paper/figures/fig7_software_reservoir_edss.{pdf,png}
  - paper/figures/figS1_humid_snow_hydrographs.{pdf,png}
  - paper/figures/graphical_abstract.{pdf,png}
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "paper" / "data"
TABLES_DIR = DATA_DIR / "tables"
FIG_DIR = ROOT / "paper" / "figures"

# Okabe-Ito colorblind-safe palette (Elsevier RGB + grayscale-distinguishable)
OI = {
    "blue": "#0072B2",       # DB-OCSC primary / Humid
    "vermilion": "#D55E00",  # Stress / shock / unprojected / Arid
    "green": "#009E73",      # Positive / projected / Snow (bars)
    "purple": "#CC79A7",     # Gated-PID / DtACI
    "orange": "#E69F00",     # Single-budget / Offline Dual-CRC / Semi-Arid
    "skyblue": "#56B4E9",    # Conformal PID / Snow (map)
    "grey": "#666666",       # Reference / secondary baselines
    "dark": "#222222",       # Annotations / borders
}

# Clean simplified CONUS coastline & international border polygon (lon, lat)
# Zero heavy GIS dependencies required; accurate visual reference for lower-48 catchments.
CONUS_OUTLINE = [
    (-124.73, 48.38), (-123.12, 48.99), (-122.75, 49.00), (-117.03, 49.00),
    (-110.00, 49.00), (-104.05, 49.00), (-97.23, 49.00), (-95.15, 49.00),
    (-94.70, 48.72), (-93.35, 48.62), (-91.60, 48.05), (-89.49, 48.01),
    (-88.37, 47.45), (-86.80, 46.50), (-84.60, 46.50), (-84.10, 46.10),
    (-83.40, 45.85), (-82.45, 44.30), (-82.43, 43.00), (-83.10, 42.32),
    (-83.15, 41.95), (-82.65, 41.65), (-81.20, 41.80), (-79.05, 42.90),
    (-78.80, 43.25), (-76.15, 43.55), (-76.30, 44.20), (-74.75, 45.00),
    (-73.35, 45.01), (-71.50, 45.01), (-70.80, 45.30), (-70.00, 46.40),
    (-69.25, 47.45), (-67.80, 47.05), (-67.79, 45.70), (-67.00, 44.90),
    (-68.20, 44.30), (-69.90, 43.80), (-70.70, 43.05), (-70.60, 42.35),
    (-70.00, 41.70), (-71.40, 41.45), (-73.65, 41.00), (-74.05, 40.45),
    (-74.95, 38.95), (-75.50, 39.25), (-75.10, 38.45), (-75.95, 37.10),
    (-75.55, 35.80), (-76.50, 34.70), (-77.95, 33.90), (-79.90, 32.75),
    (-80.90, 32.05), (-81.45, 30.70), (-81.10, 29.20), (-80.10, 27.00),
    (-80.15, 25.45), (-81.10, 25.15), (-81.80, 26.20), (-82.75, 27.60),
    (-82.75, 28.95), (-84.20, 30.05), (-85.50, 29.75), (-87.50, 30.28),
    (-88.85, 30.35), (-89.20, 29.10), (-90.20, 29.15), (-92.40, 29.55),
    (-93.85, 29.72), (-95.30, 28.95), (-97.15, 27.80), (-97.18, 25.96),
    (-98.30, 26.06), (-99.15, 26.40), (-99.55, 27.55), (-100.25, 28.25),
    (-101.40, 29.75), (-102.90, 29.15), (-103.95, 29.30), (-104.70, 30.65),
    (-106.50, 31.78), (-108.20, 31.78), (-108.20, 31.33), (-111.05, 31.33),
    (-114.80, 32.48), (-117.12, 32.53), (-117.35, 33.15), (-118.50, 34.00),
    (-120.50, 34.45), (-121.85, 36.60), (-122.50, 37.80), (-123.70, 39.00),
    (-124.35, 40.45), (-124.20, 41.95), (-124.55, 42.85), (-124.05, 44.60),
    (-123.95, 46.20), (-124.65, 47.85), (-124.73, 48.38),
]


def load_json(rel_path: str) -> dict | list:
    with open(ROOT / rel_path, encoding="utf-8") as f:
        return json.load(f)


def setup_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8.0,
        "axes.titlesize": 8.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 6.8,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "lines.linewidth": 1.45,
        "figure.dpi": 300,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_fig(fig: plt.Figure, stem: str, dpi_png: int = 300) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", format="pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", format="png", dpi=dpi_png, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 1. Clean Display Name Dictionaries (ZERO snake_case or internal codes)
# ---------------------------------------------------------------------------

METHOD_DISPLAY_NAMES = {
    "db_ocsc_max": "DB-OCSC (Proposed)",
    "db_ocsc_add": "Additive Dual-Budget OCSC",
    "db_ocsc_max_soft05": "DB-OCSC (soft ramp gate, 0.5x–1.0x)",
    "sb_ocsc_0.040": "Single-Budget OCSC (budget 0.040)",
    "sb_ocsc_0.030": "Single-Budget OCSC (budget 0.030)",
    "sb_ocsc_0.02": "Single-Budget OCSC (budget 0.020)",
    "sb_ocsc_0.020": "Single-Budget OCSC (budget 0.020)",
    "sb_ocsc_0.015": "Single-Budget OCSC (budget 0.015)",
    "sb_ocsc_0.010": "Single-Budget OCSC (budget 0.010)",
    "sb_ocsc_0.007": "Single-Budget OCSC (budget 0.007)",
    "sb_ocsc_0.005": "Single-Budget OCSC (budget 0.005)",
    "pid_risk_0.040": "Conformal PID (budget 0.040)",
    "pid_risk_0.02": "Conformal PID (budget 0.020)",
    "pid_risk_0.020": "Conformal PID (budget 0.020)",
    "pid_risk_0.010": "Conformal PID (budget 0.010)",
    "pid_risk_0.005": "Conformal PID (budget 0.005)",
    "gpid_unclamped_0.020": "Gated-PID (unclamped, budget 0.020)",
    "gpid_unclamped_0.015": "Gated-PID (unclamped, budget 0.015)",
    "gpid_unclamped_0.010": "Gated-PID (unclamped, budget 0.010)",
    "gpid_clamped_0.020": "Gated-PID (clamped, budget 0.020, scorecaster 0.03)",
    "gpid_clamped_0.015": "Gated-PID (clamped, budget 0.015, scorecaster 0.03)",
    "gpid_clamped_loose_0.020": "Gated-PID (clamped, budget 0.020, scorecaster 0.05)",
    "gpid_clamped_loose_0.015": "Gated-PID (clamped, budget 0.015, scorecaster 0.05)",
    "off_dual_0.020_0.050": "Offline Dual-CRC (0.020, 0.050)",
    "off_dual_0.020_0.035": "Offline Dual-CRC (0.020, 0.035)",
    "off_dual_0.020_0.030": "Offline Dual-CRC (0.020, 0.030)",
    "off_dual_0.015_0.020": "Offline Dual-CRC (0.015, 0.020)",
    "offline_crc_002": "Offline Single-CRC (budget 0.020)",
    "offline_crc_001": "Offline Single-CRC (budget 0.010)",
    "split_cp_basin": "Split-CP (per-basin, 90%)",
    "split_cp_global": "Split-CP (global, 90%)",
    "aci_01_log": "ACI (0–1 coverage, log-score, 90%)",
    "dtaci_01": "DtACI (0–1 coverage, 90%)",
    "agaci_01": "AgACI (0–1 coverage, 90%)",
    "rolling_rc_original": "Rolling Risk Control (ungated)",
    "rolling_residual_recal": "Rolling Windowed CRC (365 d, stride 30 d, budget 0.020)",
    "capped_exp_k20": "Capped Exponential Envelope",
    "p6_eq3_unproj": "Unprojected Multiplicative-Gate",
    "p6_explicit_unproj": "Unprojected Explicit-State",
    "fixed_seasonal_gate": "Fixed Seasonal Gate DB-OCSC",
}

# Compact main-table names (Table 1) for single-line clarity
MAIN_T1_NAMES = {
    "db_ocsc_max": "DB-OCSC (Proposed)",
    "db_ocsc_add": "Additive Dual-Budget OCSC",
    "sb_ocsc_0.015": "Single-Budget OCSC (nearest width)",
    "pid_risk_0.020": "Conformal PID (nominal budget)",
    "gpid_unclamped_0.015": "Gated-PID (unclamped)",
    "gpid_clamped_0.020": "Gated-PID (clamped, scorecaster 0.03)",
    "off_dual_0.015_0.020": "Offline Dual-CRC (0.015, 0.020)",
    "split_cp_basin": "Split-CP (per-basin, 90%)",
    "dtaci_01": "DtACI (0–1 coverage, 90%)",
    "capped_exp_k20": "Capped Exponential Envelope",
}

SENS_DISPLAY_NAMES = {
    "kappa_0.5": r"Hinge $\kappa = 0.5$",
    "kappa_1.0_default": r"Default ($\kappa = 1.0, B = 1.0$)",
    "kappa_1.5": r"Hinge $\kappa = 1.5$",
    "kappa_exp_ablation": "Capped exponential ablation",
    "B_0.5": r"Truncation cap $B = 0.5$",
    "B_2.0": r"Truncation cap $B = 2.0$",
    "eta_b_0.025": r"Baseline step $\eta_b = 0.025$",
    "eta_b_0.10": r"Baseline step $\eta_b = 0.10$",
    "eta_g_0.05": r"Gated step $\eta_g = 0.05$",
    "eta_g_0.20": r"Gated step $\eta_g = 0.20$",
}

COMPONENT_DISPLAY_NAMES = {
    "H1.1": r"Equal-width $R_{95}^{\text{trunc}}$ reduction",
    "H2.1": r"Equal-width $R_{95}^{\text{trunc}}$ reduction",
    "H3.1": r"Nominal $R_{95}^{\text{trunc}}$ reduction (unclamped)",
    "H3.2": r"Nominal 5% $\bar{W}$ NI (unclamped)",
    "H3.3": r"Shock $\text{Ex}_{1.5}$ drop (clamped 0.05)",
    "H3.4": r"Shock 5% $\log(1+Z_H)$ NI (clamped 0.05)",
    "H4.1": r"Risk-constrained P95 $W$ reduction",
    "H4.2": r"Risk-constrained $\bar{W}$ reduction",
    "H4.3": r"Risk-constrained $\text{Ex}_{1.5}$ reduction",
    "H5.split_cp_basin.range": r"Climate range drop vs. Split-CP",
    "H5.split_cp_basin.rmax": r"Worst-tier $R_{\max}$ drop vs. Split-CP",
    "H5.dtaci_01.range": r"Climate range drop vs. DtACI",
    "H5.dtaci_01.rmax": r"Worst-tier $R_{\max}$ drop vs. DtACI",
    "H5.agaci_01.range": r"Climate range drop vs. AgACI",
    "H5.agaci_01.rmax": r"Worst-tier $R_{\max}$ drop vs. AgACI",
    "H6.norm.1": r"Nominal P99 $W$ reduction",
    "H6.norm.2": r"Nominal Max $W$ reduction",
    "H6.norm.3": r"Nominal 5% $\log(1+Z_H)$ NI",
    "H6.shk.1": r"Shock P99 $W$ reduction",
    "H6.shk.2": r"Shock Max $W$ reduction",
    "H6.shk.3": r"Shock 5% $\log(1+Z_H)$ NI",
}


# ---------------------------------------------------------------------------
# 2. Export Summary CSV Tables (Main Tables 1-2 & Supplement Tables S1-S6)
# ---------------------------------------------------------------------------

RES_EDSS_DISPLAY_NAMES = {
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


def export_tables(e2_mm: dict, e2_cv: dict, e3_dw: dict, e3_q99: dict,
                  e4_te: dict, e4_lo: dict, e5_ms: dict, e5_sens: dict,
                  e5_delay: dict, e5_ac: dict, hydro_diag: dict, e5_zh: dict,
                  res_edss: dict) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    mt = e2_mm["main_table"]

    # Guard: assert every single method in main_table & asymmetric_cost is mapped
    missing_methods = [k for k in mt if k not in METHOD_DISPLAY_NAMES]
    assert not missing_methods, f"Unmapped methods in main_table: {missing_methods}"
    missing_sens = [k for k in e5_sens["nominal"] if k not in SENS_DISPLAY_NAMES]
    assert not missing_sens, f"Unmapped sensitivity keys: {missing_sens}"

    # --- Main Table 1: 10-Method Headline Blind Comparison ---
    selected_keys = [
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
    ]
    t1_rows = []
    for k in selected_keys:
        r = mt[k]
        t1_rows.append({
            "Method": MAIN_T1_NAMES[k],
            r"$R_{95}^{\text{trunc}}$": f"{r['hf95']:.4f}",
            r"$Z_H$": f"{r['hf95_untruncated']:.4f}",
            r"$\bar{W}$": f"{r['mean_w']:.4f}",
            r"P95 $W$": f"{r['p95_w_p95']:.2f}",
            r"Max $W$": f"{r['single_day_max_w']:,.1f}",
            "Range": f"{r['tier_hf95_range']:.4f}",
            r"$R_{\max}$": f"{r['worst_tier_R_max']:.4f}",
        })
    with open(TABLES_DIR / "tbl1_main_comparison.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t1_rows[0].keys()))
        w.writeheader()
        w.writerows(t1_rows)

    # --- Main Table 2: Hydrological Mechanisms & Operational Boundaries ---
    p3 = e3_dw["prop3_anti_windup_dichotomy"]
    q99m = e3_q99["methods"]
    q99_ev = hydro_diag["q99_dualmiss_volume_db_ocsc"]["per_event_primary_mm3"]
    q99_ev_mm = hydro_diag["q99_dualmiss_volume_db_ocsc"]["per_event_primary_mm"]
    t3_rows = [
        ("Drought transitions ($n = 2{,}135$)", "DB-OCSC (projected)", "0.00% lockout",
         f"mean loss {p3['db_ocsc_max']['drought_transition_events']['event_mean_ell']:.4f}"),
        ("Drought transitions ($n = 2{,}135$)", "Unproj. mult.-gate",
         f"{100*p3['p6_eq3_unproj']['drought_transition_events']['event_entry_lb_neg_lockout_rate']:.2f}% lockout",
         f"mean loss {p3['p6_eq3_unproj']['drought_transition_events']['event_mean_ell']:.4f}"),
        ("Drought transitions ($n = 2{,}135$)", "Unproj. explicit-state",
         f"{100*p3['p6_explicit_unproj']['drought_transition_events']['event_entry_lb_neg_lockout_rate']:.2f}% lockout",
         f"{100*p3['p6_explicit_unproj']['u_below_qt_day_frac']:.2f}% below forecast"),
        (r"$Q_{99}$ dual-miss (290 events)", "Per-event median [IQR]",
         f"{q99_ev['median']:.2f} [{q99_ev['p25']:.2f}, {q99_ev['p75']:.2f}] " + r"$\text{Mm}^3$",
         f"depth {q99_ev_mm['median']:.1f} mm; total {q99m['db_ocsc_max']['total_deficit_mm3_primary']:.1f} " + r"$\text{Mm}^3$"),
        ("18-fold LORO ($n = 671$)", "Gauged cold-start online",
         r"$R_{95}^{\text{trunc}} = " + f"{e4_lo['scenario_a_online_feedback']['db_ocsc_max']['hf95']:.4f}$",
         r"$\bar{W} = " + f"{e4_lo['scenario_a_online_feedback']['db_ocsc_max']['mean_w_mmd']:.3f}" + r"\;\text{mm d}^{-1}$"),
        ("18-fold LORO ($n = 671$)", "Strictly ungauged static",
         r"$R_{95}^{\text{trunc}} = " + f"{e4_lo['scenario_b_strict_ungauged']['db_ocsc_static_transfer']['hf95']:.4f}$",
         "+43.8% vs. gauged"),
        ("In-region telemetry lag ($n = 623$)", "1 d / 3 d delay",
         f"{e5_delay['nominal']['d1']['hf95']:.4f} / {e5_delay['nominal']['d3']['hf95']:.4f}",
         f"+{100.0 * (e5_delay['nominal']['d1']['hf95'] - e5_delay['nominal']['d0']['hf95']) / e5_delay['nominal']['d0']['hf95']:.2f}% / "
         f"+{100.0 * (e5_delay['nominal']['d3']['hf95'] - e5_delay['nominal']['d0']['hf95']) / e5_delay['nominal']['d0']['hf95']:.2f}% "
         f"(+{e5_delay['nominal']['d1']['delta_vs_d0']['q99_volume_abs_mm3']:,.0f} / +{e5_delay['nominal']['d3']['delta_vs_d0']['q99_volume_abs_mm3']:,.0f} " + r"$\text{Mm}^3$)"),
        (r"5-seed LSTM ($n = 623$, mean $\pm$ SD)", "Nominal / +35% shock",
         f"{e5_ms['repeated_measures_nominal']['methods_5seed_summary']['db_ocsc_max']['hf95_mean_across_5seeds']:.4f} "
         r"$\pm$ "
         f"{e5_ms['repeated_measures_nominal']['methods_5seed_summary']['db_ocsc_max']['hf95_sd_across_5seeds']:.4f}",
         f"{e5_ms['repeated_measures_shock_35pct']['methods_5seed_summary']['db_ocsc_max']['hf95_mean_across_5seeds']:.4f} "
         r"$\pm$ "
         f"{e5_ms['repeated_measures_shock_35pct']['methods_5seed_summary']['db_ocsc_max']['hf95_sd_across_5seeds']:.4f}"),
    ]
    with open(TABLES_DIR / "tbl3_drought_loro_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Diagnostic", "Regime / Method", "Primary Metric", "Reference / Delta"])
        w.writerows(t3_rows)

    # --- Supplement Table S1b: Four-Regime Shortfall, Width & High-Flow Conservatism Breakdown ---
    rb = hydro_diag["regime_breakdown"]
    tier_meta = [
        ("humid", "Humid (395)"),
        ("snow", "Snow-Dom. (83)"),
        ("semi_arid", "Semi-Arid (64)"),
        ("dry", "Arid (80)"),
    ]
    rb_methods = [
        ("db_ocsc_max", "DB-OCSC (Proposed)"),
        ("sb_ocsc_0.015", "Single-Budget OCSC"),
        ("pid_risk_0.020", "Conformal PID"),
        ("gpid_clamped_0.020", "Gated-PID (clamped 0.03)"),
        ("off_dual_0.015_0.020", "Offline Dual-CRC"),
        ("split_cp_basin", "Split-CP (per-basin)"),
        ("dtaci_01", "DtACI (0–1 coverage)"),
    ]
    s1b_rows = []
    for t_key, t_lbl in tier_meta:
        for m_key, m_lbl in rb_methods:
            cell = rb[m_key]["by_tier"][t_key]
            s1b_rows.append({
                "Regime": t_lbl,
                "Method": m_lbl,
                r"$R_{95}^{\text{trunc}}$": f"{cell['hf95']:.4f}",
                r"$Z_H$": f"{cell['hf95_untruncated']:.4f}",
                r"$\bar{W}$": f"{cell['mean_w']:.3f}",
                r"P95 $W$": f"{cell['p95_w_p95']:.2f}",
                r"$E_{95}$": f"{cell['excess_margin_hf95_mmd']:.2f}",
            })
    with open(TABLES_DIR / "tblS1b_regime_breakdown.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(s1b_rows[0].keys()))
        w.writeheader()
        w.writerows(s1b_rows)

    # --- Supplement Table S1: All 38 Configurations (Compact Zero-Underscore Headers) ---
    s1_rows = []
    for k, r in mt.items():
        s1_rows.append({
            "Configuration": METHOD_DISPLAY_NAMES[k],
            r"$R_{95}^{\text{trunc}}$": f"{r['hf95']:.4f}",
            r"$Z_H$": f"{r['hf95_untruncated']:.4f}",
            "Sat. (%)": f"{100.0 * r['hf95_sat_freq']:.2f}",
            r"$\bar{W}$": f"{r['mean_w']:.4f}",
            r"P95 $W$": f"{r['p95_w_p95']:.2f}",
            r"Max $W$": f"{r['single_day_max_w']:,.1f}",
            "Range": f"{r['tier_hf95_range']:.4f}",
            r"$R_{\max}$": f"{r['worst_tier_R_max']:.4f}",
        })
    with open(TABLES_DIR / "tblS1_all38_methods.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(s1_rows[0].keys()))
        w.writeheader()
        w.writerows(s1_rows)

    # --- Supplement Table S2: 10x2 Hyperparameter Sensitivity ---
    s2_rows = []
    for cfg_name, r_nom in e5_sens["nominal"].items():
        r_shk = e5_sens["shock_35pct"][cfg_name]
        s2_rows.append({
            "Setting": SENS_DISPLAY_NAMES[cfg_name],
            r"Nom. $R_{95}^{\text{trunc}}$": f"{r_nom['hf95']:.4f}",
            r"Nom. $Z_H$": f"{r_nom['hf95_untruncated']:.4f}",
            r"Nom. $\bar{W}$": f"{r_nom['mean_w']:.4f}",
            r"Nom. $\text{Ex}_{1.5}$ (%)": f"{100.0 * r_nom['gated_exceed_1p5x_frac']:.2f}",
            r"Shk. $R_{95}^{\text{trunc}}$": f"{r_shk['hf95']:.4f}",
            r"Shk. $Z_H$": f"{r_shk['hf95_untruncated']:.4f}",
            r"Shk. $\bar{W}$": f"{r_shk['mean_w']:.4f}",
            r"Shk. $\text{Ex}_{1.5}$ (%)": f"{100.0 * r_shk['gated_exceed_1p5x_frac']:.2f}",
        })
    with open(TABLES_DIR / "tblS2_sensitivity_10x2.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(s2_rows[0].keys()))
        w.writeheader()
        w.writerows(s2_rows)

    # --- Supplement Table S3: 18-Fold HUC-02 LORO Breakdown ---
    l3_huc = e4_te["levels_all_671"]["L3_scenario_a_online"]["by_huc02"]
    l4_huc = e4_te["levels_all_671"]["L4_scenario_b_static_ungauged"]["by_huc02"]
    s3_rows = []
    for huc in sorted(l3_huc.keys()):
        a = l3_huc[huc]
        b = l4_huc[huc]
        s3_rows.append({
            "Region": huc,
            "Basins": a["n_basins"],
            r"Gauged $R_{95}^{\text{trunc}}$": f"{a['hf95']:.4f}",
            r"Gauged $\bar{W}$": f"{a['mean_w_mmd']:.3f}",
            r"Ungauged $R_{95}^{\text{trunc}}$": f"{b['hf95']:.4f}",
            r"Ungauged $\bar{W}$": f"{b['mean_w_mmd']:.3f}",
            r"$\Delta R_{95}^{\text{trunc}}$": f"{b['hf95'] - a['hf95']:+.4f}",
        })
    with open(TABLES_DIR / "tblS3_loro18_huc02.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(s3_rows[0].keys()))
        w.writeheader()
        w.writerows(s3_rows)

    # --- Supplement Table S4a: Family-Level Dual-Dimension Confirmatory Summary ---
    h1_drop_pct = -100.0 * float(e2_cv["families"]["H1"]["practical_detail"]["rel_drop"])
    h2_drop_pct = -100.0 * float(e2_cv["families"]["H2"]["practical_detail"]["rel_drop"])
    h4_risk_gap = float(e2_cv["families"]["H4"]["practical_detail"]["realized_risk_gap"])
    fam_meta = [
        ("H1", "Family 1", "Single-Budget OCSC", rf"Equal-width $R_{{95}}^{{\text{{trunc}}}}$ ({h1_drop_pct:.1f}%)"),
        ("H2", "Family 2", "Conformal PID", rf"Equal-width $R_{{95}}^{{\text{{trunc}}}}$ ({h2_drop_pct:.1f}%)"),
        ("H3", "Family 3", "Gated-PID", r"Risk, $\bar{W}$ & $\log(1+Z_H)$ NI"),
        ("H4", "Family 4", "Offline Dual-CRC", rf"Width & $\text{{Ex}}_{{1.5}}$ ({h4_risk_gap:+.4f} gap)"),
        ("H5", "Family 5", "Binary 0–1 CP", r"Climate range & $R_{\max}$"),
        ("H6", "Family 6", "Capped Exponential", r"Tail $W$ & $\log(1+Z_H)$ NI"),
    ]
    fam_label_map = {fid: flbl for fid, flbl, _, _ in fam_meta}
    s4a_rows = []
    for fid, flbl, comp_label, endpoint in fam_meta:
        fv = e2_cv["families"][fid]
        if fv["verdict"] == "Full Statistical Support":
            status = "Confirmed (HUC & WY)"
        elif fv["p_holm_wy"] <= 0.0125 < fv["p_holm_huc"]:
            status = "Regionally heterogeneous"
        else:
            status = "Not significant (HUC & WY)"
        pract_str = "Pass" if fv["practical_pass"] else "Fail"
        if fid == "H6" and fv["practical_pass"] and not e5_zh["comparisons"]["H6_shock_vs_capped_exp_k20"]["raw_scale_5pct_noninferiority_ci_supported_both_dims"]:
            pract_str = "Pass (pt.)"
        s4a_rows.append({
            "Family": flbl,
            "Comparator": comp_label,
            "Endpoint": endpoint,
            "Pract.": pract_str,
            r"Holm $p$ (HUC)": f"{fv['p_holm_huc']:.4f}",
            r"Holm $p$ (WY)": f"{fv['p_holm_wy']:.4f}",
            "95% CI > 0": "Yes" if fv["all_component_ci95_lo_gt_0"] else "No",
            "Outcome": status,
        })
    with open(TABLES_DIR / "tblS4a_confirmatory_families.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(s4a_rows[0].keys()))
        w.writeheader()
        w.writerows(s4a_rows)

    # --- Supplement Table S4b: Component-Level Dual-Dimension CIs ---
    s4_rows = []
    for fid in ("H1", "H2", "H3", "H4", "H5", "H6"):
        fv = e2_cv["families"][fid]
        for cname, hcv in fv["components_huc"].items():
            assert cname in COMPONENT_DISPLAY_NAMES, f"Unmapped component: {cname}"
            wcv = fv["components_wy"][cname]
            s4_rows.append({
                "Family": fam_label_map[fid],
                "Component": COMPONENT_DISPLAY_NAMES[cname],
                "Estimand": f"{hcv['obs']:+.4f}",
                "HUC-02 95% CI": f"[{hcv['ci95_lo']:+.4f}, {hcv['ci95_hi']:+.4f}]",
                "WY 95% CI": f"[{wcv['ci95_lo']:+.4f}, {wcv['ci95_hi']:+.4f}]",
                "Feas.": f"{100*hcv['feasible_rate']:.0f}%",
            })
    with open(TABLES_DIR / "tblS4_confirmatory_components.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(s4_rows[0].keys()))
        w.writeheader()
        w.writerows(s4_rows)

    # --- Supplement Table S5: 5-Seed Multi-Method Stability & 11-Controller Asymmetric Cost ---
    s5_rows = []
    nom_ms = e5_ms["repeated_measures_nominal"]["methods_5seed_summary"]
    shk_ms = e5_ms["repeated_measures_shock_35pct"]["methods_5seed_summary"]
    ac_nom = e5_ac["methods_nominal"]
    for k, ac_r in ac_nom.items():
        assert k in METHOD_DISPLAY_NAMES, f"Unmapped asymmetric cost method: {k}"
        ms_n = nom_ms.get(k)
        ms_s = shk_ms.get(k)
        s5_rows.append({
            "Method": METHOD_DISPLAY_NAMES[k],
            r"5-Seed Nom. $R_{95}^{\text{trunc}}$": (
                f"{ms_n['hf95_mean_across_5seeds']:.4f} " r"$\pm$ " f"{ms_n['hf95_sd_across_5seeds']:.4f}"
                if ms_n else "n/a"
            ),
            r"5-Seed Shk. $R_{95}^{\text{trunc}}$": (
                f"{ms_s['hf95_mean_across_5seeds']:.4f} " r"$\pm$ " f"{ms_s['hf95_sd_across_5seeds']:.4f}"
                if ms_s else "n/a"
            ),
            r"Raw ($\rho=10$)": f"{ac_r['mean_cost_mm_d']['10']:.4f}",
            r"Raw ($\rho=50$)": f"{ac_r['mean_cost_mm_d']['50']:.4f}",
            r"Norm. ($\rho=50$)": f"{ac_r['mean_cost_norm_by_scale']['50']:.4f}",
            r"$Q_{95}$ Cond. ($\rho=50$)": f"{ac_r['hf95_cond_cost_mm_d']['50']:.2f}",
        })
    with open(TABLES_DIR / "tblS5_multiseed_and_asym_cost.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(s5_rows[0].keys()))
        w.writeheader()
        w.writerows(s5_rows)

    # --- Supplement Table S6: Pre-Confirmation Boundary Null Diagnostic ---
    e1_prot = load_json("experiments/exp001_theory_and_dev48_freeze/results/confirmation_protocol_frozen.json")
    h0 = e1_prot["dev48_boundary_h0_diagnostics"]
    scen_labels = {
        "DGP-Comp-Match-H1": "Equal-width matched single-channel",
        "DGP-Comp-Match-H41": "Risk-constrained static width comparison",
        "DGP-Comp-NI": "Variance-stabilized non-inferiority",
        "DGP-IUT-LFC-H4": "Static-width intersection-union LFC",
        "DGP-IUT-LFC-H3": "Gated-PID intersection-union LFC",
    }
    s6_rows = []
    for k in ("huc02_results", "wy_results"):
        for r in h0.get(k, []):
            ci_lo, ci_hi = r["clopper_pearson_95_ci"]
            s6_rows.append({
                "Dimension": r["dimension"],
                "Null Scenario": scen_labels.get(r["scenario"], r["scenario"]),
                "Rejections": f"{r['rejections']}/{r['outer_M']}",
                "Emp. Rate": f"{r['empirical_type1_rate']:.3f}",
                "Clopper–Pearson 95% CI": f"[{ci_lo:.4f}, {ci_hi:.4f}]",
            })
    with open(TABLES_DIR / "tblS6_boundary_null.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(s6_rows[0].keys()))
        w.writeheader()
        w.writerows(s6_rows)

    # --- Supplement Table S9: 50-Reservoir Multi-Horizon Coupled Operations ---
    t4_rows = []
    horizons_primary = res_edss["primary_cohort"]["horizons"]
    for l_hor in (1, 3, 5):
        h_dict = horizons_primary[f"L{l_hor}"]
        for mkey, mlbl in RES_EDSS_DISPLAY_NAMES.items():
            md = h_dict[mkey]
            t4_rows.append({
                "Horizon": f"{l_hor} d",
                "Controller": mlbl,
                r"$R_{95}^{\text{trunc}}$": f"{md['inflow_hf95']:.4f}",
                r"$Z_H$": f"{md['inflow_hf95_untruncated']:.4f}",
                r"$\bar{W}$": f"{md['inflow_mean_width_mm_d']:.3f}",
                "Spill (Mm$^3$)": f"{md['total_uncontrolled_spill_mm3']:,.1f}",
                "False Pre-Rel. (Mm$^3$)": f"{md['total_false_prerelease_mm3']:,.1f}",
                "Supply Rel. (%)": f"{md['mean_volumetric_supply_reliability_pct']:.2f}",
            })
    with open(TABLES_DIR / "tbl4_reservoir_edss.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t4_rows[0].keys()))
        w.writeheader()
        w.writerows(t4_rows)


# ---------------------------------------------------------------------------
# 3. Figure 1 (NEW): CONUS 671-Basin Spatial Distribution & Risk-Reduction Map
# ---------------------------------------------------------------------------

def _draw_conus_basemap(ax: plt.Axes) -> None:
    lons, lats = zip(*CONUS_OUTLINE)
    ax.fill(lons, lats, facecolor="#F5F6F8", edgecolor="#8E96A0", linewidth=0.65, zorder=1)
    ax.set_xlim(-126.2, -65.8)
    ax.set_ylim(24.0, 50.2)
    ax.set_aspect(1.0 / np.cos(np.deg2rad(37.5)))
    ax.set_xticks([-120, -105, -90, -75])
    ax.set_xticklabels(["120°W", "105°W", "90°W", "75°W"], fontsize=6.6)
    ax.set_yticks([25, 35, 45])
    ax.set_yticklabels(["25°N", "35°N", "45°N"], fontsize=6.6)
    ax.grid(True, linestyle=":", linewidth=0.4, color="#D4D8DD", zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def make_fig1_study_map(conus_basins: list[dict]) -> None:
    fig = plt.figure(figsize=(7.2, 3.15))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.0, 0.14], hspace=0.22, wspace=0.22)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax_leg = fig.add_subplot(gs[1, 0])
    ax_cb = fig.add_subplot(gs[1, 1])
    ax_leg.axis("off")

    # --- Panel (a): 671 CAMELS-US Catchments & Hydro-Climatic Regimes ---
    _draw_conus_basemap(ax1)
    tier_counts = {}
    for b in conus_basins:
        tier_counts[b["tier"]] = tier_counts.get(b["tier"], 0) + 1
    tier_cfg = [
        ("humid", f"Humid (n={tier_counts.get('humid', 0)})", OI["blue"]),
        ("snow", f"Snow-Dom. (n={tier_counts.get('snow', 0)})", OI["skyblue"]),
        ("semi_arid", f"Semi-Arid (n={tier_counts.get('semi_arid', 0)})", OI["orange"]),
        ("dry", f"Arid (n={tier_counts.get('dry', 0)})", OI["vermilion"]),
    ]

    handles = []
    for tk, lbl, col in tier_cfg:
        pts = [b for b in conus_basins if b["role"] == "blind623" and b["tier"] == tk]
        h = ax1.scatter([b["lon"] for b in pts], [b["lat"] for b in pts],
                        s=10.5, c=col, alpha=0.86, edgecolors="white", linewidths=0.22,
                        marker="o", zorder=3, label=lbl)
        handles.append(h)
    dev_pts = [b for b in conus_basins if b["role"] == "dev48"]
    tier_color_map = {k: c for k, _, c in tier_cfg}
    for b in dev_pts:
        ax1.scatter([b["lon"]], [b["lat"]], s=22, facecolors=tier_color_map[b["tier"]],
                    edgecolors="#111111", linewidths=0.65, marker="^", zorder=5)
    h_dev = ax1.scatter([], [], s=24, facecolors="white", edgecolors="#111111",
                        linewidths=0.75, marker="^", label="Design subset (n=48)")
    handles.append(h_dev)

    ax1.set_title("(a) 671 CAMELS-US Catchments & Regimes", loc="left", fontsize=7.6)
    ax_leg.legend(handles=handles, loc="center", ncol=3, fontsize=5.8,
                  columnspacing=0.8, handletextpad=0.25, frameon=False)

    # --- Panel (b): Spatial Gain vs. Equal-Width Single-Budget (622 Valid Blind Basins) ---
    _draw_conus_basemap(ax2)
    valid = [b for b in conus_basins if b["delta_sb_minus_db"] is not None]
    valid.sort(key=lambda b: abs(b["delta_sb_minus_db"]))
    lons_v = [b["lon"] for b in valid]
    lats_v = [b["lat"] for b in valid]
    deltas_v = [b["delta_sb_minus_db"] for b in valid]

    norm = mcolors.TwoSlopeNorm(vmin=-0.10, vcenter=0.0, vmax=0.14)
    sc = ax2.scatter(lons_v, lats_v, c=deltas_v, cmap="RdBu", norm=norm,
                     s=12.5, alpha=0.92, edgecolors="#333333", linewidths=0.18, zorder=3)

    by_id = {b["basin_id"]: b for b in conus_basins}
    g_ca = by_id["11224500"]
    g_sd = by_id["06447000"]
    for g, tag, xytext in [
        (g_ca, "11224500 (CA)", (-125.4, 30.8)),
        (g_sd, "06447000 (SD)", (-108.5, 47.7)),
    ]:
        ax2.scatter([g["lon"]], [g["lat"]], s=48, marker="*", facecolor="#FFD700",
                    edgecolor="#111111", linewidths=0.65, zorder=7)
        ax2.annotate(tag, xy=(g["lon"], g["lat"]), xytext=xytext,
                     arrowprops=dict(arrowstyle="->", color="#111111", lw=0.65, shrinkA=1, shrinkB=2),
                     fontsize=5.4, fontweight="bold", color="#111111",
                     bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#888888", lw=0.45, alpha=0.92),
                     zorder=8)

    ax2.annotate("HUC-15\n(Arid shock)", xy=(-111.5, 33.8), xytext=(-115.2, 25.4),
                 arrowprops=dict(arrowstyle="->", color=OI["vermilion"], lw=0.75),
                 fontsize=5.3, fontweight="bold", color=OI["vermilion"], ha="center",
                 bbox=dict(boxstyle="round,pad=0.14", fc="#FFF7F5", ec=OI["vermilion"], lw=0.45, alpha=0.92),
                 zorder=8)
    ax2.annotate("HUC-17\n(Pac. NW)", xy=(-121.6, 46.2), xytext=(-125.8, 39.8),
                 arrowprops=dict(arrowstyle="->", color=OI["blue"], lw=0.75),
                 fontsize=5.3, fontweight="bold", color=OI["blue"], ha="left",
                 bbox=dict(boxstyle="round,pad=0.14", fc="#F2F8FC", ec=OI["blue"], lw=0.45, alpha=0.92),
                 zorder=8)

    n_improved = sum(1 for d in deltas_v if d > 0.0)
    pct_improved = 100.0 * n_improved / len(valid)
    ax2.text(0.98, 0.04, f"{pct_improved:.1f}% improved\n({n_improved}/{len(valid)} basins)",
             transform=ax2.transAxes, ha="right", va="bottom", fontsize=5.6,
             fontweight="bold", color=OI["blue"],
             bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=OI["blue"], lw=0.45, alpha=0.92),
             zorder=8)

    cbar = fig.colorbar(sc, cax=ax_cb, orientation="horizontal", extend="both")
    cbar.set_label(r"Risk reduction $\Delta R_{95}^{\mathrm{trunc}} = R_{95}^{\mathrm{SB}} - R_{95}^{\mathrm{DB}}$ (blue = DB-OCSC better)", fontsize=6.0)
    cbar.ax.tick_params(labelsize=5.9)
    cbar.set_ticks([-0.10, -0.05, 0.0, 0.05, 0.10, 0.14])

    ax2.set_title("(b) Risk Gain vs. Single-Budget (n=622)", loc="left", fontsize=7.6)

    save_fig(fig, "fig1_study_map")


# ---------------------------------------------------------------------------
# 4. Figure 2: Operator Geometry & Synthetic Mechanism Audit
# ---------------------------------------------------------------------------

def make_fig2_operator(e1: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.25), gridspec_kw={"width_ratios": [1.05, 1.15]})

    theta = np.linspace(-1.22, 2.85, 440)
    kappa = 1.0
    q_ratio = 0.50
    eps_ratio = 0.005

    theta_pos = np.maximum(theta, 0.0)
    m_part = np.minimum(theta_pos, kappa)
    w_piecewise_proj = (q_ratio + eps_ratio) * (np.exp(m_part) - 1.0) + (theta_pos - m_part)
    w_explicit_neg = np.where(theta < 0.0, np.maximum(-q_ratio, theta), w_piecewise_proj)
    w_pure_exp = (q_ratio + eps_ratio) * (np.exp(np.maximum(theta, 0.0)) - 1.0)

    ax1.axvspan(-1.22, 0.0, color="#FDECE8", alpha=0.85, zorder=0)
    ax1.axhline(0.0, color=OI["grey"], lw=0.7, ls=":")
    ax1.axvline(0.0, color=OI["dark"], lw=0.8, ls="--")
    ax1.axvline(kappa, color=OI["grey"], lw=0.8, ls="-.")

    mask_pos = theta >= 0.0
    mask_neg = theta <= 0.0
    ax1.plot(theta[mask_pos], w_pure_exp[mask_pos], color=OI["vermilion"], ls="--", lw=1.6,
             label="Pure exponential")
    ax1.plot(theta[mask_pos], w_piecewise_proj[mask_pos], color=OI["blue"], ls="-", lw=2.0,
             label=r"Piecewise ($\kappa=1.0$)")
    ax1.plot(theta[mask_neg], w_explicit_neg[mask_neg], color=OI["orange"], ls=":", lw=1.7,
             label="Unproj. explicit")
    ax1.plot(theta[mask_neg], np.zeros_like(theta[mask_neg]), color=OI["blue"], ls="-", lw=2.0)

    w_hinge = (q_ratio + eps_ratio) * (np.exp(kappa) - 1.0)
    ax1.scatter([kappa], [w_hinge], color=OI["blue"], s=28, zorder=5)
    ax1.annotate(r"Linear tail ($\partial U_t/\partial\theta = S_b$)" "\n" r"for $\theta > \kappa = 1$",
                 xy=(2.00, w_hinge + 1.00), xytext=(1.92, 0.48),
                 arrowprops=dict(arrowstyle="->", color=OI["blue"], lw=0.85),
                 fontsize=6.4, color=OI["blue"], ha="center", va="center")
    ax1.annotate("Exponential\nblow-up", xy=(2.52, 5.75), xytext=(1.88, 6.15),
                 arrowprops=dict(arrowstyle="->", color=OI["vermilion"], lw=0.85),
                 fontsize=6.6, color=OI["vermilion"], ha="center", va="center")
    ax1.text(-0.61, 2.35, "Negative-state\nlockout zone\n" r"(cleared by $[\cdot]_+$)",
             ha="center", va="center", fontsize=6.6, color="#A8321A",
             bbox=dict(boxstyle="round,pad=0.14", fc="#FFF7F5", ec="none", alpha=0.88))
    ax1.set_xlim(-1.22, 2.85)
    ax1.set_ylim(-0.7, 7.5)
    ax1.set_xlabel(r"Effective control state $\theta_t = \max(\lambda_{b,t},\, w_t \lambda_{g,t})$")
    ax1.set_ylabel(r"Normalized signed margin $(U_t - \tilde{Q}_t) / S_b$")
    ax1.set_title("(a) Envelope Geometry & Lower Projection", loc="left")
    leg1 = ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.99), fontsize=6.3,
                      frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    leg1.set_zorder(10)

    cells = e1["synthetic_9cell_summary"]["cells"]
    variants = [
        ("max_eq3_proj_piecewise_k1", "DB-OCSC\n(Max, Proj, Piecewise)"),
        ("add_proj_piecewise_k1", "Additive\n(Add, Proj, Piecewise)"),
        ("max_eq3_proj_capped_exp_k20", "Capped Exp\n(Max, Proj, Exp)"),
        ("max_eq3_unproj_piecewise_k1", "Unproj. Mult.\n(Max, Unproj, Piecewise)"),
        ("max_explicit_unproj_piecewise_k1", "Unproj. Explicit\n(Max, Unproj, Piecewise)"),
    ]
    y_pos = np.arange(len(variants))
    max_w = [cells[k]["max_w"] for k, _ in variants]
    debt_steps = [cells[k]["analytical_debt_lower_bound_steps"] for k, _ in variants]
    u_zero = [100.0 * cells[k]["phase_a_u_zero_frac"] for k, _ in variants]

    bar_colors = [OI["blue"], OI["skyblue"], OI["vermilion"], OI["orange"], OI["purple"]]
    ax2.barh(y_pos, max_w, height=0.55, color=bar_colors, alpha=0.88, edgecolor=OI["dark"], linewidth=0.5)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([lbl for _, lbl in variants], fontsize=7.0)
    ax2.invert_yaxis()
    ax2.set_xlabel("Controlled Drought-Flood Peak Width (mm d⁻¹)")
    ax2.set_xlim(0, 64)
    ax2.set_title("(b) Controlled Synthetic Stress Mechanism Audit", loc="left")

    for i, (mw, ds, uz) in enumerate(zip(max_w, debt_steps, u_zero)):
        tag = f"{mw:.1f} mm d⁻¹"
        if ds > 0 and uz > 0:
            tag += f"  |  debt≥{ds}d, {uz:.1f}% U=0"
        elif ds > 0:
            tag += f"  |  lockout debt≥{ds}d"
        elif i == 0:
            tag += "  |  0 debt, 0 collapse"
        elif i == 2:
            tag += "  |  +86% peak spike"
        ax2.text(mw + 0.8, i, tag, va="center", ha="left", fontsize=6.4, color=OI["dark"])

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "fig2_operator_mechanism")


# ---------------------------------------------------------------------------
# 5. Figure 3: 623-Basin Pareto Frontier & Climatic Regimes
# ---------------------------------------------------------------------------

def make_fig3_pareto(e2_mm: dict, e2_cv: dict, e5_ms: dict) -> None:
    mt = e2_mm["main_table"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.45), gridspec_kw={"width_ratios": [1.18, 1.0]})

    sb_keys = ["sb_ocsc_0.040", "sb_ocsc_0.030", "sb_ocsc_0.020", "sb_ocsc_0.015",
               "sb_ocsc_0.010", "sb_ocsc_0.007", "sb_ocsc_0.005"]
    pid_keys = ["pid_risk_0.040", "pid_risk_0.020", "pid_risk_0.010", "pid_risk_0.005"]
    od_keys = ["off_dual_0.020_0.050", "off_dual_0.020_0.035", "off_dual_0.020_0.030", "off_dual_0.015_0.020"]

    ax1.plot([mt[k]["mean_w"] for k in sb_keys], [mt[k]["hf95"] for k in sb_keys],
             color=OI["orange"], marker="o", ms=3.8, lw=1.4, label="Single-Budget OCSC sweep")
    ax1.plot([mt[k]["mean_w"] for k in pid_keys], [mt[k]["hf95"] for k in pid_keys],
             color=OI["skyblue"], marker="s", ms=3.8, lw=1.4, ls="--", label="Conformal PID sweep")
    ax1.plot([mt[k]["mean_w"] for k in od_keys], [mt[k]["hf95"] for k in od_keys],
             color=OI["grey"], marker="^", ms=4.2, lw=1.2, ls=":", label="Offline Dual-CRC sweep")

    gpid_pts = [
        ("gpid_unclamped_0.015", "Unclamped Gated-PID", "D", OI["purple"]),
        ("gpid_clamped_loose_0.020", "Loose-clamped Gated-PID", "v", OI["purple"]),
        ("gpid_clamped_0.020", "Tight-clamped Gated-PID", "P", "#882255"),
    ]
    for k, lbl, mk, col in gpid_pts:
        ax1.scatter(mt[k]["mean_w"], mt[k]["hf95"], color=col, marker=mk, s=36, zorder=6,
                    edgecolors="white", linewidths=0.4, label=lbl)

    db_w = mt["db_ocsc_max"]["mean_w"]
    db_r = mt["db_ocsc_max"]["hf95"]
    seed_std = e5_ms["repeated_measures_nominal"]["methods_5seed_summary"]["db_ocsc_max"]["hf95_sd_across_5seeds"]
    ax1.errorbar([db_w], [db_r], yerr=[seed_std], fmt="*", color=OI["blue"], ms=11,
                 markeredgecolor="white", markeredgewidth=0.5, elinewidth=1.0, capsize=2.5,
                 zorder=8, label="DB-OCSC (5-seed ±0.0007)")

    y_pid_interp = e2_cv["observed_matching_details"]["H2"]["y_interp"]
    ax1.axvline(db_w, color=OI["blue"], lw=0.7, ls=":", alpha=0.6)
    ax1.annotate("", xy=(db_w, db_r + 0.004), xytext=(db_w, y_pid_interp),
                 arrowprops=dict(arrowstyle="<->", color=OI["blue"], lw=1.1))
    ax1.text(db_w + 0.08, 0.168, "−27.3% vs Single-Budget\n−30.0% vs PID\n(dual $p_{\\mathrm{Holm}}=0.006$)",
             fontsize=6.3, color=OI["blue"], fontweight="bold", va="center",
             bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.86))
    ax1.annotate("Frontier trade-off\n(0.113 @ 0.77 mm d⁻¹)",
                 xy=(mt["gpid_clamped_0.020"]["mean_w"] - 0.015, mt["gpid_clamped_0.020"]["hf95"] - 0.001),
                 xytext=(0.18, 0.100),
                 arrowprops=dict(arrowstyle="->", color="#882255", lw=0.85),
                 fontsize=6.2, color="#882255", va="center", ha="left",
                 bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.88))

    ax1.set_xlim(0.15, 1.65)
    ax1.set_ylim(0.082, 0.275)
    ax1.set_xlabel(r"Mean safety-margin width $\bar{W}$ (mm d$^{-1}$)")
    ax1.set_ylabel(r"Truncated $Q_{95}$ flood-shortfall risk $R_{95}^{\mathrm{trunc}}$")
    ax1.set_title("(a) 623-Basin Risk–Width Pareto Frontier", loc="left")
    ax1.legend(loc="upper right", fontsize=6.1, ncol=1, borderaxespad=0.2)

    tiers = ["dry", "semi_arid", "humid", "snow"]
    tier_labels = ["Arid\n(n=80)", "Semi-Arid\n(n=64)", "Humid\n(n=395)", "Snow\n(n=83)"]
    x = np.arange(len(tiers))
    comp_series = [
        ("db_ocsc_max", "DB-OCSC", OI["blue"], "*", 7.5),
        ("sb_ocsc_0.015", "Single-Budget (nearest W)", OI["orange"], "o", 5.0),
        ("pid_risk_0.020", "Conformal PID", OI["skyblue"], "s", 5.0),
        ("gpid_clamped_0.020", "Tight Gated-PID", "#882255", "P", 5.2),
        ("split_cp_basin", "Split-CP (basin)", OI["grey"], "^", 5.0),
    ]
    offsets = np.linspace(-0.24, 0.24, len(comp_series))
    for (mk_key, lbl, col, marker, ms), off in zip(comp_series, offsets):
        vals = [mt[mk_key]["tier_hf95"][t] for t in tiers]
        ax2.plot(x + off, vals, marker=marker, color=col, ms=ms, lw=1.1,
                 ls="-" if mk_key == "db_ocsc_max" else "--", alpha=0.92, label=lbl)

    ax2.set_xticks(x)
    ax2.set_xticklabels(tier_labels, fontsize=7.2)
    ax2.set_ylabel(r"Regime-mean $R_{95}^{\mathrm{trunc}}$")
    ax2.set_ylim(0.055, 0.43)
    ax2.set_title("(b) Cross-Climate Disparity (622 Valid Basins)", loc="left")
    ax2.text(0.04, 0.08,
             f"DB-OCSC range: {mt['db_ocsc_max']['tier_hf95_range']:.3f}\n"
             f"Split-CP range: {mt['split_cp_basin']['tier_hf95_range']:.3f}",
             transform=ax2.transAxes, fontsize=6.4,
             bbox=dict(boxstyle="round,pad=0.28", fc="#F7F9FB", ec=OI["grey"], lw=0.5))
    ax2.legend(loc="upper right", fontsize=6.1)

    fig.tight_layout(w_pad=1.4)
    save_fig(fig, "fig3_pareto_frontier")


# ---------------------------------------------------------------------------
# 6. Figure 4: Finite-Window Bound Coverage & Shock LOHUC
# ---------------------------------------------------------------------------

def make_fig4_tightness(e5_lc: dict, e5_zh: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.40), gridspec_kw={"width_ratios": [1.0, 1.15]})

    def_cfg = e5_lc["all_10_configs_nominal"]["kappa_1.0_default"]["layer_b1a_conservative_bound"]
    eta_lo = e5_lc["all_10_configs_nominal"]["eta_g_0.05"]["layer_b1a_conservative_bound"]
    eta_hi = e5_lc["all_10_configs_nominal"]["eta_g_0.20"]["layer_b1a_conservative_bound"]

    cats = ["Overall\n(n=623)", "Arid\n(n=80)", "Semi-Arid\n(n=65)", "Humid\n(n=395)", "Snow\n(n=83)"]
    bt_def = def_cfg.get("per_tier") or def_cfg.get("by_tier")
    bt_lo = eta_lo.get("per_tier") or eta_lo.get("by_tier")
    bt_hi = eta_hi.get("per_tier") or eta_hi.get("by_tier")

    def _vals(cfg, bt, key):
        return [
            100.0 * cfg[key],
            100.0 * bt["dry"][key],
            100.0 * bt["semi_arid"][key],
            100.0 * bt["humid"][key],
            100.0 * bt["snow"][key],
        ]

    def_uncond = _vals(def_cfg, bt_def, "B_uncond_lt_b_frac")
    def_gated = _vals(def_cfg, bt_def, "B_gated_lt_b_frac")
    lo_gated = _vals(eta_lo, bt_lo, "B_gated_lt_b_frac")
    hi_gated = _vals(eta_hi, bt_hi, "B_gated_lt_b_frac")

    y = np.arange(len(cats))
    h = 0.21
    ax1.barh(y - 1.5 * h, def_uncond, height=h, color=OI["skyblue"], label=r"Unconditional ($\eta_b=0.05$)")
    ax1.barh(y - 0.5 * h, def_gated, height=h, color=OI["blue"], label=r"Gated default ($\eta_g=0.10$)")
    ax1.barh(y + 0.5 * h, lo_gated, height=h, color=OI["orange"], alpha=0.88, label=r"Gated slower ($\eta_g=0.05$)")
    ax1.barh(y + 1.5 * h, hi_gated, height=h, color=OI["green"], alpha=0.88, label=r"Gated faster ($\eta_g=0.20$)")

    for i in range(len(cats)):
        ax1.text(def_uncond[i] + 0.6, y[i] - 1.5 * h, f"{def_uncond[i]:.1f}%", va="center", fontsize=5.8, color="#2A6F97")
        ax1.text(def_gated[i] + 0.6, y[i] - 0.5 * h, f"{def_gated[i]:.1f}%", va="center", fontsize=6.0, color=OI["blue"], fontweight="bold")
        if lo_gated[i] < 99.95:
            ax1.text(lo_gated[i] + 0.6, y[i] + 0.5 * h, f"{lo_gated[i]:.1f}%", va="center", fontsize=5.7, color="#B26B00")

    ax1.set_yticks(y)
    ax1.set_yticklabels(cats, fontsize=7.0)
    ax1.invert_yaxis()
    ax1.set_xlim(75, 108.5)
    ax1.set_xlabel(r"Basins with non-vacuous bound $B_c < 1.0$ (%)")
    ax1.set_title(r"(a) Finite-Window Bound Coverage ($\kappa=1.0$)", loc="left")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=2, fontsize=5.9)

    nom_c = e5_zh["comparisons"]["H6_nominal_vs_capped_exp_k20"]
    shk_c = e5_zh["comparisons"]["H6_shock_vs_capped_exp_k20"]
    hucs = [x["excluded_huc_02"] for x in shk_c["leave_one_huc_out"]]
    nom_vals = [x["rel_change_pct_without_huc"] for x in nom_c["leave_one_huc_out"]]
    shk_vals = [x["rel_change_pct_without_huc"] for x in shk_c["leave_one_huc_out"]]

    xh = np.arange(len(hucs))
    ax2.axhline(5.0, color=OI["dark"], ls="--", lw=1.0, label="5% practical tolerance")
    ax2.axhspan(nom_c["huc02_cluster_bootstrap"]["rel_pct_ci95_two_sided"][0],
                nom_c["huc02_cluster_bootstrap"]["rel_pct_one_sided_95_upper"],
                color=OI["blue"], alpha=0.12)
    ax2.axhspan(shk_c["huc02_cluster_bootstrap"]["rel_pct_ci95_two_sided"][0],
                shk_c["huc02_cluster_bootstrap"]["rel_pct_one_sided_95_upper"],
                color=OI["vermilion"], alpha=0.12)

    ax2.plot(xh, nom_vals, marker="o", ms=3.8, color=OI["blue"], lw=1.3,
             label=f"Nominal (+{nom_c['point_rel_change_pct']:.2f}%, 95% UB +{nom_c['huc02_cluster_bootstrap']['rel_pct_one_sided_95_upper']:.2f}%)")
    ax2.plot(xh, shk_vals, marker="s", ms=3.8, color=OI["vermilion"], lw=1.3, ls="-.",
             label=f"+35% Shock (+{shk_c['point_rel_change_pct']:.2f}%, 95% UB +{shk_c['huc02_cluster_bootstrap']['rel_pct_one_sided_95_upper']:.2f}%)")

    idx15 = hucs.index("15")
    ax2.scatter([idx15], [shk_vals[idx15]], color=OI["vermilion"], s=55, zorder=6, edgecolors=OI["dark"], lw=0.8)
    ax2.annotate(f"Excluding HUC-15 (Lower Colorado)\ndrops to +{shk_vals[idx15]:.2f}%",
                 xy=(idx15 - 0.15, shk_vals[idx15] - 0.03), xytext=(6.8, 3.08),
                 ha="center", va="center",
                 arrowprops=dict(arrowstyle="->", color=OI["vermilion"], lw=0.9),
                 fontsize=6.0, color=OI["vermilion"], fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=OI["vermilion"], lw=0.45, alpha=0.94))

    ax2.set_xticks(xh)
    ax2.set_xticklabels(hucs, fontsize=6.4, rotation=0)
    ax2.set_xlabel("Excluded HUC-02 Hydrological Region (LOHUC)")
    ax2.set_ylabel(r"Untruncated $\Delta Z_H / Z_{H,\mathrm{exp}}$ (%)")
    ax2.set_ylim(0.5, 6.9)
    ax2.set_title(r"(b) Untruncated $Z_H$ Sensitivity vs. Capped Exp.", loc="left")
    ax2.legend(loc="upper left", fontsize=6.0)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "fig4_tightness_shock")


# ---------------------------------------------------------------------------
# 7. Figure 5 (UPGRADED 2x2 Flagship): Real Catchment Hydrographs + Continental Audits
# ---------------------------------------------------------------------------

def make_fig5_drought_hydrographs(e3_dw: dict, e3_q99: dict, slices: dict) -> None:
    fig = plt.figure(figsize=(7.2, 6.25))
    outer = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.28, 1.0],
                              width_ratios=[1.02, 1.08], hspace=0.48, wspace=0.48)

    # --- Panel (a) Top-Left: Real Drought-to-Flood Anti-Windup Hydrograph (USGS 11224500, CA) ---
    sub_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 0],
                                             height_ratios=[1.55, 1.0], hspace=0.10)
    ax_a1 = fig.add_subplot(sub_a[0])
    ax_a2 = fig.add_subplot(sub_a[1], sharex=ax_a1)

    sl1 = slices["drought_11224500"]
    t1 = np.arange(len(sl1["dates"]))
    qo1 = np.array(sl1["q_obs"])
    qt1 = np.array(sl1["q_tilde"])
    udb1 = np.array(sl1["u_db"])
    uexp1 = np.array(sl1["u_exp"])
    w1 = np.array(sl1["w_bin"])
    lb_db1 = np.array(sl1["lb_db"])
    lb_eq31 = np.array(sl1["lb_eq3"])
    q95_1 = sl1["cal_q95"]

    for i in range(len(t1)):
        if w1[i] > 0:
            ax_a1.axvspan(i - 0.5, i + 0.5, ymin=0.90, ymax=1.0, color="#CBE6F7", alpha=0.95, zorder=0)
    ax_a1.fill_between(t1, qt1, np.maximum(udb1, qt1), color=OI["blue"], alpha=0.14, zorder=1)
    ax_a1.axhline(q95_1, color=OI["grey"], ls=":", lw=0.75, zorder=1)
    ax_a1.plot(t1, qo1, color="#111111", lw=1.15, label=r"Observed $Q_t$", zorder=4)
    ax_a1.plot(t1, qt1, color=OI["grey"], lw=0.9, ls="--", label=r"LSTM $\tilde{Q}_t$", zorder=2)
    ax_a1.plot(t1, udb1, color=OI["blue"], lw=1.25, label="DB-OCSC $U_t$", zorder=3)
    ax_a1.plot(t1, uexp1, color=OI["orange"], lw=1.0, ls="-.", label=r"Unproj. explicit", zorder=3)
    ax_a1.text(28.0, q95_1 + 0.14, r"$q_{95}^{\mathrm{cal}}$", fontsize=5.8, color=OI["grey"])
    ax_a1.text(98.5, 3.65, "Gate $w_t=1$", ha="right", va="top", fontsize=5.3, color="#23648E")
    ax_a1.set_ylim(-0.08, 4.15)
    ax_a1.set_ylabel(r"Discharge (mm d$^{-1}$)", fontsize=7.0)
    ax_a1.set_title("(a) Drought-to-Storm (USGS 11224500, CA)", loc="left", fontsize=7.4)
    ax_a1.legend(loc="upper left", fontsize=5.3, ncol=2, columnspacing=0.5, handlelength=1.3,
                 frameon=True, facecolor="white", framealpha=0.9, edgecolor="none")
    plt.setp(ax_a1.get_xticklabels(), visible=False)

    ax_a2.axhline(0.0, color="#333333", ls="--", lw=0.7, zorder=1)
    ax_a2.fill_between(t1, lb_eq31, 0.0, where=(lb_eq31 < 0.0), color="#F9D9D2", alpha=0.85, zorder=0)
    ax_a2.plot(t1, lb_db1, color=OI["blue"], lw=1.4, label=r"DB-OCSC $\lambda_{b,t} \geq 0$", zorder=3)
    ax_a2.plot(t1, lb_eq31, color=OI["vermilion"], lw=1.2, ls="-.", label=r"Unproj. mult. $\lambda_{b,t}$", zorder=3)
    ax_a2.text(39.0, -1.25, "Negative-state windup debt\n(locked below 0 through storm)",
               ha="center", va="center", fontsize=5.9, color="#A8321A", fontweight="bold")
    ax_a2.set_ylim(-3.55, 0.72)
    ax_a2.set_ylabel(r"State $\lambda_{b,t}$", fontsize=7.0)
    ax_a2.set_xlim(0, len(t1) - 1)
    ax_a2.set_xticks([0, 31, 59, 90])
    ax_a2.set_xticklabels(["Jan 1\n2011", "Feb 1", "Mar 1", "Apr 1"], fontsize=6.2)
    ax_a2.legend(loc="lower right", fontsize=5.2, handlelength=1.3,
                 frameon=True, facecolor="white", framealpha=0.9, edgecolor="none")

    # --- Panel (b) Top-Right: Flash-Flood Peak Width Containment & Excess Volume (USGS 06447000, SD) ---
    ax_b = fig.add_subplot(outer[0, 1])
    sl2 = slices["flash_06447000"]
    t2 = np.arange(len(sl2["dates"]))
    qo2 = np.array(sl2["q_obs"])
    qt2 = np.array(sl2["q_tilde"])
    udb2 = np.array(sl2["u_db"])
    uce2 = np.array(sl2["u_ce"])
    udt2 = np.array(sl2["u_dt"])
    w2 = np.array(sl2["w_bin"])
    q99_2 = sl2["cal_q99"]

    for i in range(len(t2)):
        if w2[i] > 0:
            ax_b.axvspan(i - 0.5, i + 0.5, ymin=0.92, ymax=1.0, color="#CBE6F7", alpha=0.95, zorder=0)
    ax_b.axhline(q99_2, color=OI["grey"], ls=":", lw=0.75, zorder=1)
    ax_b.fill_between(t2, udb2, qo2, where=(qo2 > udb2), facecolor="#F8CFC8", edgecolor=OI["vermilion"],
                      hatch="////", linewidth=0.3, alpha=0.85, zorder=2, label=r"Excess $\Delta V_t$ ($Q_t > U_t$)")
    ax_b.plot(t2, qo2, color="#111111", lw=1.35, label=r"Observed $Q_t$", zorder=5)
    ax_b.plot(t2, qt2, color=OI["grey"], lw=0.9, ls="--", label=r"LSTM $\tilde{Q}_t$", zorder=3)
    ax_b.plot(t2, udb2, color=OI["blue"], lw=1.45, label="DB-OCSC", zorder=4)
    ax_b.plot(t2, uce2, color=OI["vermilion"], lw=1.15, ls="--", label="Capped Exp.", zorder=4)
    ax_b.plot(t2, udt2, color=OI["purple"], lw=1.05, ls=":", label="DtACI (0–1)", zorder=3)

    unflagged_q99 = [i for i in range(len(qo2)) if w2[i] <= 0 and qo2[i] > q99_2]
    dm_idx = max(unflagged_q99, key=lambda i: float(qo2[i]))
    dm_vol_mm3 = 1e-3 * float(sl2["area_km2"]) * sum(max(0.0, float(qo2[i] - udb2[i])) for i in unflagged_q99)
    ax_b.annotate(r"$\Delta V_t = 10^{-3} A_b (Q_t - U_t)_+$" f"\n({dm_vol_mm3:.1f} Mm³ core dual-miss,\n8–10 Oct unflagged)",
                  xy=(dm_idx, float(qo2[dm_idx]) - 0.14), xytext=(0.5, 1.66),
                  arrowprops=dict(arrowstyle="->", color=OI["vermilion"], lw=0.8),
                  fontsize=5.2, color="#A8321A", fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.16", fc="#FFF7F5", ec=OI["vermilion"], lw=0.45, alpha=0.92),
                  zorder=8)
    ce_peak = int(np.argmax(uce2))
    ax_b.annotate("Exp. tail spike\n(+65% vs DB-OCSC)",
                  xy=(ce_peak, uce2[ce_peak]), xytext=(ce_peak + 3.8, 2.08),
                  arrowprops=dict(arrowstyle="->", color=OI["vermilion"], lw=0.8),
                  fontsize=5.4, color=OI["vermilion"], fontweight="bold", ha="left",
                  bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88),
                  zorder=8)
    ax_b.text(0.5, q99_2 + 0.05, r"$q_{99}^{\mathrm{cal}}$", fontsize=5.8, color=OI["grey"])
    ax_b.set_xlim(0, len(t2) - 1)
    ax_b.set_ylim(-0.05, 2.52)
    ax_b.set_xticks([0, 8, 15, 22, 30])
    ax_b.set_xticklabels(["Sep 26\n2013", "Oct 4", "Oct 11", "Oct 18", "Oct 26"], fontsize=6.2)
    ax_b.set_ylabel(r"Discharge (mm d$^{-1}$)", fontsize=7.0)
    ax_b.set_title("(b) Flash-Flood & Volume (USGS 06447000, SD)", loc="left", fontsize=7.4)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), fontsize=5.3, ncol=3,
                columnspacing=0.65, handlelength=1.25, frameon=False)

    # --- Panel (c) Bottom-Left: Continental Post-Drought Lockout Dichotomy (2,135 Transitions) ---
    ax_c = fig.add_subplot(outer[1, 0])
    p3 = e3_dw["prop3_anti_windup_dichotomy"]
    cats = ["Overall\n(2,135)", "Arid\n(267)", "Semi-Arid\n(234)", "Humid\n(1,418)", "Snow\n(216)"]
    tier_keys = [None, "dry", "semi_arid", "humid", "snow"]

    def get_lockout(mkey: str) -> list[float]:
        out = []
        for tk in tier_keys:
            if tk is None:
                out.append(100.0 * p3[mkey]["drought_transition_events"]["event_entry_lb_neg_lockout_rate"])
            else:
                out.append(100.0 * p3[mkey]["drought_transition_by_tier"][tk]["event_entry_lb_neg_lockout_rate"])
        return out

    eq3_l = get_lockout("p6_eq3_unproj")
    exp_l = get_lockout("p6_explicit_unproj")
    dbm_l = get_lockout("db_ocsc_max")

    x = np.arange(len(cats))
    w = 0.27
    ax_c.bar(x - w, eq3_l, width=w, color=OI["vermilion"], label="Unproj. mult.-gate")
    ax_c.bar(x, exp_l, width=w, color=OI["orange"], label="Unproj. explicit")
    ax_c.bar(x + w, dbm_l, width=w, color=OI["blue"], label="DB-OCSC (0.0%)")

    for i in range(len(cats)):
        ax_c.text(x[i] - w, eq3_l[i] + 1.8, f"{eq3_l[i]:.1f}%", ha="center", va="bottom",
                  fontsize=5.5, color=OI["vermilion"], fontweight="bold")
        ax_c.text(x[i] + w, 1.8, "0%", ha="center", va="bottom",
                  fontsize=5.5, color=OI["blue"], fontweight="bold")

    ax_c.set_xticks(x)
    ax_c.set_xticklabels(cats, fontsize=6.2)
    ax_c.set_ylim(0, 102)
    ax_c.set_ylabel("Transitions in lockout (%)", fontsize=7.0)
    ax_c.set_title("(c) Continental Anti-Windup Audit (2,135)", loc="left", fontsize=7.4)
    ax_c.text(0.03, 0.79, "Unproj. explicit contracts\n$U_t < \\tilde{Q}_t$ on 33.1% of days\n(0.0% for DB-OCSC)",
              transform=ax_c.transAxes, fontsize=5.5,
              bbox=dict(boxstyle="round,pad=0.18", fc="#FFF7EB", ec=OI["orange"], lw=0.55))
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.48, -0.24), ncol=3, fontsize=5.5, columnspacing=0.55)

    # --- Panel (d) Bottom-Right: Cumulative Q99 Excess Runoff Volume (290 Events) ---
    ax_d = fig.add_subplot(outer[1, 1])
    q99_order = [
        ("gpid_unclamped_0.015", "Unclamped Gated-PID"),
        ("off_dual_0.020_0.030", "Offline Dual-CRC"),
        ("capped_exp_k20", "Capped Exponential"),
        ("db_ocsc_max", "DB-OCSC (Proposed)"),
        ("db_ocsc_add", "Additive Dual-Budget"),
        ("p6_explicit_unproj", "Unproj. Explicit-State"),
        ("p6_eq3_unproj", "Unproj. Mult.-Gate"),
    ]
    y = np.arange(len(q99_order))
    tier_order = [("humid", "Humid", OI["skyblue"]), ("dry", "Arid", OI["vermilion"]),
                  ("semi_arid", "Semi-Arid", OI["orange"]), ("snow", "Snow", OI["green"])]
    left = np.zeros(len(q99_order))
    for tk, tlbl, col in tier_order:
        vals = np.array([e3_q99["methods"][mk]["by_tier"][tk]["total_deficit_mm3_primary"] for mk, _ in q99_order])
        ax_d.barh(y, vals, left=left, height=0.58, color=col, alpha=0.88, label=tlbl)
        left += vals

    for i, (mk, _) in enumerate(q99_order):
        tot = e3_q99["methods"][mk]["total_deficit_mm3_primary"]
        fw = "bold" if mk == "db_ocsc_max" else "normal"
        ax_d.text(tot + 12, i, f"{tot:.1f}", va="center", ha="left", fontsize=5.9, fontweight=fw, color=OI["dark"])

    idx_db = [mk for mk, _ in q99_order].index("db_ocsc_max")
    ax_d.barh([idx_db], [left[idx_db]], height=0.58, fill=False, edgecolor=OI["blue"], linewidth=1.5)

    ax_d.set_yticks(y)
    ax_d.set_yticklabels([lbl for _, lbl in q99_order], fontsize=6.1)
    ax_d.invert_yaxis()
    ax_d.set_xlim(0, 1020)
    ax_d.set_xlabel(r"Cumulative $Q_{99}$ excess runoff (Mm$^3$)", fontsize=7.0)
    ax_d.set_title(r"(d) Residual $Q_{99}$ Excess Volume (290)", loc="left", fontsize=7.4)
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.48, -0.24), ncol=4, fontsize=5.5, columnspacing=0.55)

    save_fig(fig, "fig5_drought_hydrographs")


# ---------------------------------------------------------------------------
# 8. Figure 6: 18-Fold HUC-02 LORO Waterfall & Delay Resilience
# ---------------------------------------------------------------------------

def make_fig6_loro(e4_te: dict, e5_delay: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.35), gridspec_kw={"width_ratios": [1.18, 1.0]})

    lv = e4_te["levels_all_671"]
    dl = e4_te["deltas_all_671"]
    l0 = lv["L0_insample_lstm_oracle_cal"]["hf95"]
    d1 = dl["point_forecast_extrapolation_L1_minus_L0"]["delta_hf95"]
    d2 = dl["regionalized_scale_transfer_L2_minus_L1"]["delta_hf95"]
    d3 = dl["warmstart_and_gate_transfer_L3_minus_L2"]["delta_hf95"]
    d4 = dl["online_feedback_value_L4_minus_L3"]["delta_hf95"]
    l3 = l0 + d1 + d2 + d3
    l4 = l3 + d4

    labels = [
        "In-sample\nOracle",
        "+Spatial\nLSTM",
        "+Reg.\nScale S",
        "+Gate &\nWarm",
        "Gauged\nLORO",
        "−Daily\nFeedb.",
        "Ungauged\nStatic",
    ]
    x = np.arange(len(labels))
    bottoms = [0.0, l0, l0 + d1, l0 + d1 + d2, 0.0, l3, 0.0]
    heights = [l0, d1, d2, d3, l3, d4, l4]
    colors = [OI["grey"], OI["orange"], OI["skyblue"], OI["purple"], OI["blue"], OI["vermilion"], "#8C2D19"]

    ax1.bar(x, heights, bottom=bottoms, width=0.56, color=colors, edgecolor=OI["dark"], linewidth=0.5)
    tops = [l0, l0 + d1, l0 + d1 + d2, l3, l3, l4]
    for i in range(5):
        ax1.plot([i + 0.28, i + 0.72], [tops[i], tops[i]], color=OI["grey"], lw=0.7, ls=":")
    ax1.plot([4.28, 4.72], [l3, l3], color=OI["grey"], lw=0.7, ls=":")
    ax1.plot([5.28, 5.72], [l4, l4], color=OI["grey"], lw=0.7, ls=":")

    val_texts = [f"{l0:.4f}", f"+{d1:.4f}", f"+{d2:.4f}", f"+{d3:.4f}", f"{l3:.4f}", f"+{d4:.4f}", f"{l4:.4f}"]
    for i, (b, h, txt) in enumerate(zip(bottoms, heights, val_texts)):
        fw = "bold" if i in (4, 5, 6) else "normal"
        col = OI["vermilion"] if i == 5 else OI["dark"]
        ax1.text(i, b + h + 0.006, txt, ha="center", va="bottom", fontsize=6.0, fontweight=fw, color=col)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=6.1)
    ax1.set_ylim(0, 0.285)
    ax1.set_ylabel(r"Truncated $Q_{95}$ flood-shortfall risk $R_{95}^{\mathrm{trunc}}$")
    ax1.set_title("(a) 18-Fold LORO Transfer Waterfall (n=671)", loc="left")

    lags = [0, 1, 2, 3]
    nom_d = [e5_delay["nominal"][f"d{d}"]["hf95"] for d in lags]
    shk_d = [e5_delay["shock_35pct"][f"d{d}"]["hf95"] for d in lags]

    ax2.plot(lags, nom_d, marker="o", ms=5.5, color=OI["blue"], lw=1.8, label="Nominal (623 basins)")
    ax2.plot(lags, shk_d, marker="s", ms=5.5, color=OI["orange"], lw=1.8, ls="--", label="+35% Shock (623 basins)")
    ax2.axhline(l3, color=OI["green"], lw=1.0, ls="-.", label=f"Gauged LORO ({l3:.3f})")
    ax2.axhline(l4, color=OI["vermilion"], lw=1.2, ls=":", label=f"Ungauged static ({l4:.3f})")

    for d_val, y_n, y_s in zip(lags, nom_d, shk_d):
        ax2.text(d_val, y_n - 0.005, f"{y_n:.4f}", ha="center", va="top", fontsize=6.2, color=OI["blue"])
        ax2.text(d_val, y_s + 0.005, f"{y_s:.4f}", ha="center", va="bottom", fontsize=6.2, color=OI["orange"])

    d3_rel_pct = 100.0 * (nom_d[-1] - nom_d[0]) / nom_d[0]
    d3_vol_mm3 = float(e5_delay["nominal"]["d3"]["delta_vs_d0"]["q99_volume_abs_mm3"])
    ax2.annotate(f"+{d3_rel_pct:.2f}% risk (+{d3_vol_mm3:,.0f} Mm³ Q99)\nat 3-d lag vs. +43.8% ungauged",
                 xy=(2.78, nom_d[-1] - 0.001), xytext=(1.42, 0.103),
                 arrowprops=dict(arrowstyle="->", color=OI["blue"], lw=0.9),
                 fontsize=6.0, color=OI["blue"], fontweight="bold", ha="center", va="center",
                 bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.88))

    ax2.set_xticks(lags)
    ax2.set_xticklabels(["0 d\n(real-time)", "1 d", "2 d", "3 d"], fontsize=7.0)
    ax2.set_xlim(-0.35, 3.45)
    ax2.set_ylim(0.092, 0.278)
    ax2.set_xlabel("Telemetry Observation Arrival Delay")
    ax2.set_ylabel(r"Truncated $Q_{95}$ flood-shortfall risk $R_{95}^{\mathrm{trunc}}$")
    ax2.set_title("(b) Telemetry Delay vs. Ungauged Ceiling", loc="left")
    ax2.legend(loc="upper left", ncol=2, fontsize=5.7, columnspacing=0.8)

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig6_loro_delay")


# ---------------------------------------------------------------------------
# 8b. Supplementary Figure S1: Humid & Snow-Dominated Catchment Hydrographs
# ---------------------------------------------------------------------------

def make_figS1_humid_snow_hydrographs(slices: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.35))

    # Panel (a): Humid Catchment USGS 02143040 (Jacob Fork at Ramsey, NC, HUC-03)
    sh = slices["humid_02143040"]
    th = np.arange(len(sh["dates"]))
    qoh = np.asarray(sh["q_obs"], dtype=float)
    qth = np.asarray(sh["q_tilde"], dtype=float)
    udbh = np.asarray(sh["u_db"], dtype=float)
    usbh = np.asarray(sh["u_sb"], dtype=float)
    udth = np.minimum(np.asarray(sh["u_dt"], dtype=float), 52.0)
    wh = np.asarray(sh["w_bin"], dtype=float)
    q95h = float(sh["cal_q95"])

    for i in range(len(th)):
        if wh[i] > 0:
            ax1.axvspan(i - 0.5, i + 0.5, ymin=0.92, ymax=1.0, color="#CBE6F7", alpha=0.95, zorder=0)
    ax1.fill_between(th, qth, np.maximum(udbh, qth), color=OI["blue"], alpha=0.14, zorder=1)
    ax1.axhline(q95h, color=OI["grey"], ls=":", lw=0.75, zorder=1)
    ax1.plot(th, qoh, color="#111111", lw=1.25, label=r"Observed $Q_t$", zorder=5)
    ax1.plot(th, qth, color=OI["grey"], lw=0.9, ls="--", label=r"LSTM $\tilde{Q}_t$", zorder=2)
    ax1.plot(th, udbh, color=OI["blue"], lw=1.4, label="DB-OCSC $U_t$", zorder=4)
    ax1.plot(th, usbh, color=OI["orange"], lw=1.15, ls="-.", label="Single-Budget $U_t$", zorder=3)
    ax1.plot(th, udth, color=OI["purple"], lw=0.95, ls=":", label="DtACI (0–1)", zorder=3)

    pk_h = int(np.argmax(qoh))
    ax1.annotate(
        f"Storm peak covered\n(DB {udbh[pk_h]:.1f} vs. SB {usbh[pk_h]:.1f})",
        xy=(pk_h, udbh[pk_h]), xytext=(max(2, pk_h - 39), 41.5),
        arrowprops=dict(arrowstyle="->", color=OI["blue"], lw=0.8),
        fontsize=6.0, color=OI["blue"], fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=OI["blue"], lw=0.45, alpha=0.92),
        zorder=8,
    )
    ax1.text(68.0, q95h + 1.1, r"$q_{95}^{\mathrm{cal}}$", fontsize=6.0, color=OI["grey"])
    ax1.set_xlim(0, len(th) - 1)
    ax1.set_ylim(-0.8, 50.0)
    ax1.set_xticks([0, 30, 61, 89])
    ax1.set_xticklabels(["Apr 1\n2012", "May 1", "Jun 1", "Jun 29"], fontsize=6.4)
    ax1.set_ylabel(r"Discharge (mm d$^{-1}$)", fontsize=7.5)
    ax1.set_title("(a) Humid Basin (USGS 02143040, NC; NSE = 0.80)", loc="left", fontsize=7.3)
    ax1.legend(loc="upper right", fontsize=5.9, ncol=1, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none")

    # Panel (b): Snow-Dominated Catchment USGS 13310700 (SF Salmon River, ID, HUC-17)
    ss = slices["snow_13310700"]
    ts = np.arange(len(ss["dates"]))
    qos = np.asarray(ss["q_obs"], dtype=float)
    qts = np.asarray(ss["q_tilde"], dtype=float)
    udbs = np.asarray(ss["u_db"], dtype=float)
    usbs = np.asarray(ss["u_sb"], dtype=float)
    udts = np.minimum(np.asarray(ss["u_dt"], dtype=float), 28.0)
    ws = np.asarray(ss["w_bin"], dtype=float)
    q95s = float(ss["cal_q95"])

    for i in range(len(ts)):
        if ws[i] > 0:
            ax2.axvspan(i - 0.5, i + 0.5, ymin=0.92, ymax=1.0, color="#CBE6F7", alpha=0.95, zorder=0)
    ax2.fill_between(ts, qts, np.maximum(udbs, qts), color=OI["blue"], alpha=0.14, zorder=1)
    ax2.axhline(q95s, color=OI["grey"], ls=":", lw=0.75, zorder=1)
    ax2.plot(ts, qos, color="#111111", lw=1.25, label=r"Observed $Q_t$", zorder=5)
    ax2.plot(ts, qts, color=OI["grey"], lw=0.9, ls="--", label=r"LSTM $\tilde{Q}_t$", zorder=2)
    ax2.plot(ts, udbs, color=OI["blue"], lw=1.4, label="DB-OCSC $U_t$", zorder=4)
    ax2.plot(ts, usbs, color=OI["orange"], lw=1.15, ls="-.", label="Single-Budget $U_t$", zorder=3)
    ax2.plot(ts, udts, color=OI["purple"], lw=0.95, ls=":", label="DtACI (0–1)", zorder=3)

    pk_s = int(np.argmax(qos))
    ax2.annotate(
        "14-yr risk: 0.082 vs. 0.167 (SB)\n" r"at narrower $\bar{W}$ (0.32 vs. 0.34)",
        xy=(pk_s, udbs[pk_s]), xytext=(1.2, 22.0),
        arrowprops=dict(arrowstyle="->", color=OI["blue"], lw=0.8),
        fontsize=6.0, color=OI["blue"], fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=OI["blue"], lw=0.45, alpha=0.92),
        zorder=8,
    )
    ax2.text(81.0, q95s + 0.45, r"$q_{95}^{\mathrm{cal}}$", fontsize=6.0, color=OI["grey"])
    ax2.set_xlim(0, len(ts) - 1)
    ax2.set_ylim(-0.4, 27.5)
    ax2.set_xticks([0, 16, 47, 77, 99])
    ax2.set_xticklabels(["Apr 15\n2010", "May 1", "Jun 1", "Jul 1", "Jul 23"], fontsize=6.4)
    ax2.set_ylabel(r"Discharge (mm d$^{-1}$)", fontsize=7.5)
    ax2.set_title("(b) Snowmelt Basin (USGS 13310700, ID; NSE = 0.84)", loc="left", fontsize=7.3)
    ax2.legend(loc="upper right", fontsize=5.9, ncol=1, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none")

    fig.tight_layout(w_pad=1.5)
    save_fig(fig, "figS1_humid_snow_hydrographs")


# ---------------------------------------------------------------------------
# 8c. Figure 7 (NEW): v1.1 Interoperable Software Architecture & 50-Reservoir Operations
# ---------------------------------------------------------------------------

def make_fig7_software_reservoir_edss(res_edss: dict, res_slice: dict) -> None:
    fig = plt.figure(figsize=(7.2, 5.75))
    outer = gridspec.GridSpec(
        2, 2, figure=fig, height_ratios=[0.66, 1.32], width_ratios=[1.02, 1.08],
        hspace=0.38, wspace=0.34
    )

    # --- Panel (a) Top Full-Width: Hydro-Shortfall-OCSC v1.1 Interoperable Architecture ---
    ax_a = fig.add_subplot(outer[0, :])
    ax_a.set_xlim(-0.012, 1.012)
    ax_a.set_ylim(-0.02, 1.0)
    ax_a.axis("off")
    ax_a.set_title(
        "(a) Hydro-Shortfall-OCSC v1.1 Stateful Streaming, CSDMS BMI 2.0 & Reservoir Coupling Architecture",
        loc="left", fontsize=7.6, pad=4
    )

    boxes = [
        (
            0.005, 0.22, 0.205, 0.68, "#F2F8FC", OI["blue"],
            "1. CalibrationArtifact",
            "WY1991–2000 frozen rules\n"
            r"Scale $S_b = q_{95}^{\mathrm{cal}} + c_0$" "\n"
            "Discharge & precip. gates\n"
            "Zero-snow auto-guard &\n"
            "CRC bisection warm-starts"
        ),
        (
            0.262, 0.22, 0.222, 0.68, "#EBF5FB", OI["blue"],
            "2. OnlineShortfallController",
            "Two-phase bound issuance\n"
            "& delayed assimilation\n"
            r"$O(d+1)$ telemetry ring buffer" "\n"
            r"$[\cdot]_+$ anti-windup & $\max$-gate" "\n"
            "SHA-256 JSON checkpoint"
        ),
        (
            0.536, 0.22, 0.208, 0.68, "#F4FBF7", OI["green"],
            "3. Interoperable Wrappers",
            "41-method CSDMS BMI 2.0\n"
            "(BmiDbOcsc 0-D / network)\n"
            "CF-1.8 xarray NetCDF,\n"
            "pandas & NeuralHydrology\n"
            "adapters + CLI tools"
        ),
        (
            0.796, 0.22, 0.199, 0.68, "#FFF7F2", OI["vermilion"],
            "4. Reservoir Operations",
            r"1–5 d upper bounds $U_{t+\ell|t}$" "\n"
            r"Safe pre-release $\leq R_{\mathrm{safe}}$" "\n"
            "Daily mass-balance routing\n"
            "Spillway surcharge vs.\n"
            "water-supply reliability"
        ),
    ]
    for bx, by, bw, bh, fc, ec, title_txt, body_txt in boxes:
        rect = mpatches.FancyBboxPatch(
            (bx, by), bw, bh, boxstyle="round,pad=0.008,rounding_size=0.022",
            facecolor=fc, edgecolor=ec, linewidth=1.15, zorder=2
        )
        ax_a.add_patch(rect)
        ax_a.text(
            bx + bw / 2.0, by + bh - 0.10, title_txt,
            ha="center", va="center", fontsize=5.55, fontweight="bold", color=ec, zorder=3
        )
        ax_a.text(
            bx + bw / 2.0, by + 0.285, body_txt,
            ha="center", va="center", fontsize=5.45, color=OI["dark"], linespacing=1.22, zorder=3
        )

    arrow_xs = [(0.219, 0.253), (0.493, 0.527), (0.753, 0.787)]
    arrow_lbls = ["Init", "Couple", "Bounds"]
    for (x0, x1), albl in zip(arrow_xs, arrow_lbls):
        ax_a.annotate(
            "", xy=(x1, 0.55), xytext=(x0, 0.55),
            arrowprops=dict(arrowstyle="->,head_width=0.20,head_length=0.22", color=OI["dark"], lw=1.15),
            zorder=4
        )
        ax_a.text((x0 + x1) / 2.0, 0.615, albl, ha="center", va="bottom", fontsize=4.85, fontweight="bold", color=OI["dark"])

    # Lagged telemetry feedback loop routed cleanly below Boxes 2-4
    ax_a.plot([0.895, 0.895, 0.373], [0.21, 0.095, 0.095], color=OI["grey"], lw=0.9, ls="--", zorder=3)
    ax_a.annotate(
        "", xy=(0.373, 0.21), xytext=(0.373, 0.095),
        arrowprops=dict(arrowstyle="->,head_width=0.18,head_length=0.20", color=OI["grey"], lw=0.9, ls="--"),
        zorder=3
    )
    ax_a.text(
        0.634, -0.01, r"Delayed observed inflow feedback $Q_{t-d}$ ($d = \ell \in \{1,\dots,5\}$ d)",
        ha="center", va="bottom", fontsize=5.5, color=OI["grey"], style="italic"
    )

    # --- Panel (b) Bottom-Left: 50-Reservoir Multi-Horizon Spill vs. False Pre-Release ---
    ax_b = fig.add_subplot(outer[1, 0])
    hz = res_edss["primary_cohort"]["horizons"]
    h_keys = ["L1", "L3", "L5"]

    series_cfg = [
        ("raw_forecast", "Point forecast (1, 3, 5 d)", OI["grey"], "X", "--", 1.15, 5.2),
        ("dtaci_01", "DtACI (0–1, 90%)", OI["purple"], "^", ":", 1.2, 5.0),
        ("sb_ocsc_0.020", "Single-Budget (0.020)", OI["orange"], "o", "--", 1.3, 4.8),
        ("pid_risk_0.020", "Conformal PID (0.020)", OI["skyblue"], "s", ":", 1.25, 4.6),
        ("off_dual_0.020_0.030", "Offline Dual-CRC", OI["green"], "D", "-.", 1.2, 4.4),
        ("sb_ocsc_0.015", "Single-Budget (0.015)", "#B26B00", "v", "--", 1.25, 4.8),
        ("gpid_unclamped_0.015", "Unclamped Gated-PID", "#882255", "P", ":", 1.2, 5.0),
        ("db_ocsc_max", "DB-OCSC (Proposed)", OI["blue"], "*", "-", 1.9, 8.8),
    ]
    for mkey, lbl, col, mk, ls, lw, ms in series_cfg:
        xs = [hz[hk][mkey]["total_false_prerelease_mm3"] / 1000.0 for hk in h_keys]
        ys = [hz[hk][mkey]["total_uncontrolled_spill_mm3"] / 1000.0 for hk in h_keys]
        zord = 8 if mkey == "db_ocsc_max" else 4
        ax_b.plot(
            xs, ys, color=col, marker=mk, ls=ls, lw=lw, ms=ms, zorder=zord,
            markeredgecolor="white" if mkey == "db_ocsc_max" else "none",
            markeredgewidth=0.45, label=lbl
        )

    for hk, h_lbl, off_xy in [("L1", "1 d", (-7.5, -0.17)), ("L3", "3 d", (-9.5, -0.17)), ("L5", "5 d", (-9.5, -0.15))]:
        x_db = hz[hk]["db_ocsc_max"]["total_false_prerelease_mm3"] / 1000.0
        y_db = hz[hk]["db_ocsc_max"]["total_uncontrolled_spill_mm3"] / 1000.0
        ax_b.text(
            x_db + off_xy[0], y_db + off_xy[1], f"DB {h_lbl}",
            fontsize=5.7, fontweight="bold", color=OI["blue"]
        )

    sp_raw5 = hz["L5"]["raw_forecast"]["total_uncontrolled_spill_mm3"]
    sp_db5 = hz["L5"]["db_ocsc_max"]["total_uncontrolled_spill_mm3"]
    drop5_pct = 100.0 * (sp_raw5 - sp_db5) / sp_raw5
    fp_sb3 = (hz["L3"]["sb_ocsc_0.015"]["total_false_prerelease_mm3"] - hz["L3"]["db_ocsc_max"]["total_false_prerelease_mm3"]) / 1000.0
    ax_b.annotate(
        f"−{drop5_pct:.1f}% spill at 5 d\n(−{(sp_raw5 - sp_db5)/1000.0:.2f}k Mm³ vs. raw)",
        xy=(hz["L5"]["db_ocsc_max"]["total_false_prerelease_mm3"] / 1000.0, sp_db5 / 1000.0),
        xytext=(24.0, 6.50),
        arrowprops=dict(arrowstyle="->", color=OI["blue"], lw=0.85),
        fontsize=5.55, fontweight="bold", color=OI["blue"],
        bbox=dict(boxstyle="round,pad=0.16", fc="#F2F8FC", ec=OI["blue"], lw=0.45, alpha=0.94),
        zorder=9
    )
    ax_b.annotate(
        f"Tight 0.015 rules dump\n+{fp_sb3:.1f}k Mm³ false release (3 d)",
        xy=(hz["L3"]["sb_ocsc_0.015"]["total_false_prerelease_mm3"] / 1000.0,
            hz["L3"]["sb_ocsc_0.015"]["total_uncontrolled_spill_mm3"] / 1000.0),
        xytext=(54.0, 7.82),
        arrowprops=dict(arrowstyle="->", color="#882255", lw=0.8),
        fontsize=5.3, color="#882255", ha="center",
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#882255", lw=0.4, alpha=0.92),
        zorder=9
    )
    ax_b.set_xlim(-3.0, 105.0)
    ax_b.set_ylim(6.30, 8.42)
    ax_b.set_xlabel(r"Cumulative false pre-release ($10^3$ Mm$^3$)", fontsize=7.0)
    ax_b.set_ylabel(r"Uncontrolled spillway surcharge ($10^3$ Mm$^3$)", fontsize=7.0)
    ax_b.set_title("(b) 50-Reservoir Spill vs. False Pre-Release (1–5 d)", loc="left", fontsize=7.4)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=2, fontsize=5.35, columnspacing=0.6, handlelength=1.4)

    # --- Panel (c) Bottom-Right: W. Kerr Scott Dam (NC) July 2013 3-d Flood Pre-Release ---
    sub_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1, 1], height_ratios=[1.15, 1.0], hspace=0.12)
    ax_c1 = fig.add_subplot(sub_c[0])
    ax_c2 = fig.add_subplot(sub_c[1], sharex=ax_c1)

    t_c = np.arange(len(res_slice["dates"]))
    v_cons = float(res_slice["spec"]["v_cons_mm3"])
    v_max = float(res_slice["spec"]["v_max_mm3"])
    inflow_c = np.asarray(res_slice["inflow_obs_mm3_d"], dtype=float)
    m_raw = res_slice["methods"]["raw_forecast"]
    m_db = res_slice["methods"]["db_ocsc_max"]
    m_dt = res_slice["methods"]["dtaci_01"]

    ax_c1.axhspan(v_cons, v_max, color="#FDECE8", alpha=0.55, zorder=0)
    ax_c1.axhline(v_max, color=OI["vermilion"], ls="--", lw=0.8, zorder=1)
    ax_c1.axhline(v_cons, color=OI["grey"], ls=":", lw=0.8, zorder=1)
    ax_c1.plot(t_c, m_raw["storage_end_mm3"], color=OI["grey"], ls="--", lw=1.2, label="Point forecast", zorder=3)
    ax_c1.plot(t_c, m_dt["storage_end_mm3"], color=OI["purple"], ls=":", lw=1.2, label="DtACI (90%)", zorder=3)
    ax_c1.plot(t_c, m_db["storage_end_mm3"], color=OI["blue"], ls="-", lw=1.55, label="DB-OCSC (3 d)", zorder=4)

    st_raw_pre = float(m_raw["storage_end_mm3"][10])
    st_db_pre = float(m_db["storage_end_mm3"][10])
    ax_c1.annotate(
        f"Safe pre-evacuation\n({st_db_pre:.1f} vs. {st_raw_pre:.1f} Mm³)",
        xy=(10, st_db_pre), xytext=(0.6, 63.0),
        arrowprops=dict(arrowstyle="->", color=OI["blue"], lw=0.8),
        fontsize=5.4, fontweight="bold", color=OI["blue"],
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=OI["blue"], lw=0.45, alpha=0.92),
        zorder=7
    )
    ax_c1.text(29.8, v_max + 0.9, r"$V_{\max}$ (83.1)", ha="right", va="bottom", fontsize=5.3, color=OI["vermilion"])
    ax_c1.text(17.5, v_cons + 1.1, r"$V_{\mathrm{cons}}$ (51.2)", ha="center", va="bottom", fontsize=5.3, color=OI["grey"])
    ax_c1.set_ylim(37.5, 88.8)
    ax_c1.set_ylabel(r"Storage (Mm$^3$)", fontsize=6.9)
    ax_c1.set_title("(c) W. Kerr Scott Dam (NC, 3 d): July 2013 Flood", loc="left", fontsize=7.4)
    ax_c1.legend(loc="lower right", fontsize=5.3, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none")
    plt.setp(ax_c1.get_xticklabels(), visible=False)

    sp_raw_arr = np.asarray(m_raw["uncontrolled_spill_mm3_d"], dtype=float)
    sp_dt_arr = np.asarray(m_dt["uncontrolled_spill_mm3_d"], dtype=float)
    sp_db_arr = np.asarray(m_db["uncontrolled_spill_mm3_d"], dtype=float)
    ax_c2.plot(t_c, inflow_c, color="#111111", lw=1.15, label=r"Obs. inflow $I_t$", zorder=3)
    ax_c2.bar(t_c - 0.22, sp_raw_arr, width=0.25, color=OI["vermilion"], alpha=0.85, label="Spill (point)", zorder=4)
    ax_c2.bar(t_c + 0.03, sp_dt_arr, width=0.22, color=OI["purple"], alpha=0.82, label="Spill (DtACI)", zorder=4)
    ax_c2.bar(t_c + 0.26, sp_db_arr, width=0.25, color=OI["blue"], alpha=0.92, label="Spill (DB-OCSC)", zorder=5)

    pk_idx = int(np.argmax(sp_raw_arr))
    pk_drop = 100.0 * (sp_raw_arr[pk_idx] - sp_db_arr[pk_idx]) / sp_raw_arr[pk_idx]
    ax_c2.annotate(
        f"Peak spill −{pk_drop:.1f}%\n({sp_raw_arr[pk_idx]:.2f} → {sp_db_arr[pk_idx]:.2f} Mm³ d⁻¹)",
        xy=(pk_idx + 0.26, sp_db_arr[pk_idx] + 0.4), xytext=(17.2, 13.6),
        arrowprops=dict(arrowstyle="->", color=OI["blue"], lw=0.85),
        fontsize=5.4, fontweight="bold", color=OI["blue"],
        bbox=dict(boxstyle="round,pad=0.15", fc="#F2F8FC", ec=OI["blue"], lw=0.45, alpha=0.94),
        zorder=8
    )
    ax_c2.set_xlim(-0.6, len(t_c) - 0.4)
    ax_c2.set_ylim(0.0, 21.8)
    ax_c2.set_xticks([0, 10, 15, 22, 30])
    ax_c2.set_xticklabels(["Jun 20\n2013", "Jun 30", "Jul 5", "Jul 12", "Jul 20"], fontsize=6.1)
    ax_c2.set_ylabel(r"Flow / Spill (Mm$^3$ d$^{-1}$)", fontsize=6.9)
    ax_c2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.26), ncol=2, fontsize=5.35, columnspacing=0.6, handlelength=1.3)

    save_fig(fig, "fig7_software_reservoir_edss")


# ---------------------------------------------------------------------------
# 9. Graphical Abstract (Elsevier >= 1328 x 531 px @ >= 300 dpi landscape)
# ---------------------------------------------------------------------------

def make_graphical_abstract(conus_basins: list[dict], slices: dict, e2_mm: dict, e2_cv: dict, e5_ms: dict, e5_delay: dict) -> None:
    fig = plt.figure(figsize=(9.3, 3.85))
    gs = gridspec.GridSpec(
        1, 3, figure=fig, width_ratios=[1.02, 1.15, 1.08],
        wspace=0.34, top=0.86, bottom=0.14, left=0.02, right=0.98
    )
    fig.patch.set_facecolor("white")

    # Aligned top column banners
    fig.text(0.165, 0.945, "1. 671 Natural Watersheds & O(1) Software",
             ha="center", va="center", fontsize=8.1, fontweight="bold", color=OI["dark"])
    fig.text(0.515, 0.945, "2. Real Catchment Flood-Bound Safeguards",
             ha="center", va="center", fontsize=8.1, fontweight="bold", color=OI["blue"])
    fig.text(0.845, 0.945, "3. 623-Basin Blind Pareto Frontier",
             ha="center", va="center", fontsize=8.1, fontweight="bold", color=OI["green"])

    # Col 1: 671 Natural Watersheds & O(1) Open-Source Software
    ax1 = fig.add_subplot(gs[0])
    lons, lats = zip(*CONUS_OUTLINE)
    ax1.fill(lons, lats, facecolor="#F5F6F8", edgecolor="#8E96A0", linewidth=0.65, zorder=1)
    tier_cols = {"humid": OI["blue"], "snow": OI["skyblue"], "semi_arid": OI["orange"], "dry": OI["vermilion"]}
    for tk, col in tier_cols.items():
        pts = [b for b in conus_basins if b["tier"] == tk]
        ax1.scatter([b["lon"] for b in pts], [b["lat"] for b in pts], s=8.5, c=col, alpha=0.88,
                    edgecolors="white", linewidths=0.18, zorder=3)
    by_id = {b["basin_id"]: b for b in conus_basins}
    for gid in ("11224500", "06447000"):
        g = by_id[gid]
        ax1.scatter([g["lon"]], [g["lat"]], s=46, marker="*", facecolor="#FFD700",
                    edgecolor="#111111", linewidths=0.6, zorder=6)
    ax1.set_xlim(-126.5, -65.5)
    ax1.set_ylim(23.5, 50.5)
    ax1.set_aspect(1.0 / np.cos(np.deg2rad(37.5)))
    ax1.axis("off")
    ax1.text(0.5, -0.05,
             "CAMELS-US (48 design + 623 blind basins, 18 HUC-02)\n"
             "Hydro-Shortfall-OCSC v1.1: BMI 2.0 & stateful streaming\n"
             "50 ResOpsUS reservoirs (1–5 d pre-release) & 1–3 d lag audits",
             transform=ax1.transAxes, ha="center", va="top", fontsize=5.8, color="#333333",
             bbox=dict(boxstyle="round,pad=0.22", fc="#F7F9FB", ec="#C8D1DA", lw=0.5))

    # Col 2: Real Catchment Hydrographs (Drought-to-Storm & Flash-Flood Safeguards)
    sub2 = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1], height_ratios=[1.0, 1.0], hspace=0.52)
    ax2a = fig.add_subplot(sub2[0])
    ax2b = fig.add_subplot(sub2[1])

    sl1 = slices["drought_11224500"]
    t1 = np.arange(len(sl1["dates"]))
    qo1 = np.asarray(sl1["q_obs"], dtype=float)
    qt1 = np.asarray(sl1["q_tilde"], dtype=float)
    udb1 = np.asarray(sl1["u_db"], dtype=float)
    uexp1 = np.asarray(sl1["u_exp"], dtype=float)
    ax2a.fill_between(t1, qt1, np.maximum(udb1, qt1), color=OI["blue"], alpha=0.15, zorder=1)
    ax2a.plot(t1, qo1, color="#111111", lw=1.05, label=r"Obs. $Q_t$", zorder=4)
    ax2a.plot(t1, udb1, color=OI["blue"], lw=1.25, label=r"DB-OCSC $U_t$", zorder=3)
    ax2a.plot(t1, uexp1, color=OI["orange"], lw=0.95, ls="-.", label="Unprojected", zorder=2)
    ax2a.set_xlim(0, len(t1) - 1)
    ax2a.set_ylim(-0.08, 4.45)
    ax2a.set_xticks([0, 45, 90])
    ax2a.set_xticklabels(["Jan 2011", "Feb 15", "Apr 1"], fontsize=5.9)
    ax2a.set_ylabel(r"mm d$^{-1}$", fontsize=6.5)
    ax2a.set_title("(a) USGS 11224500 (CA): 0% drought lockout", loc="left", fontsize=6.4,
                   fontweight="bold", color=OI["blue"], pad=3)
    ax2a.legend(loc="upper left", fontsize=5.2, ncol=3, columnspacing=0.6, handlelength=1.15,
                frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")

    sl2 = slices["flash_06447000"]
    t2 = np.arange(len(sl2["dates"]))
    qo2 = np.asarray(sl2["q_obs"], dtype=float)
    udb2 = np.asarray(sl2["u_db"], dtype=float)
    uce2 = np.asarray(sl2["u_ce"], dtype=float)
    udt2 = np.asarray(sl2["u_dt"], dtype=float)
    ax2b.plot(t2, qo2, color="#111111", lw=1.1, label=r"Obs. $Q_t$", zorder=5)
    ax2b.plot(t2, udb2, color=OI["blue"], lw=1.3, label="DB-OCSC", zorder=4)
    ax2b.plot(t2, uce2, color=OI["vermilion"], lw=1.0, ls="--", label="Exp. tail", zorder=3)
    ax2b.plot(t2, udt2, color=OI["purple"], lw=0.95, ls=":", label="DtACI", zorder=2)
    ax2b.set_xlim(0, len(t2) - 1)
    ax2b.set_ylim(-0.05, 2.85)
    ax2b.set_xticks([0, 15, 30])
    ax2b.set_xticklabels(["Sep 26, 2013", "Oct 11", "Oct 26"], fontsize=5.9)
    ax2b.set_ylabel(r"mm d$^{-1}$", fontsize=6.5)
    ax2b.set_title("(b) USGS 06447000 (SD): Flash-flood spike curbed", loc="left", fontsize=6.4,
                   fontweight="bold", color=OI["vermilion"], pad=3)
    ax2b.legend(loc="upper left", fontsize=5.1, ncol=2, columnspacing=0.55, handlelength=1.1,
                frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")

    # Col 3: 623-Basin Blind Risk-Width Pareto Frontier
    ax3 = fig.add_subplot(gs[2])
    mt = e2_mm["main_table"]
    sb_keys = ["sb_ocsc_0.040", "sb_ocsc_0.030", "sb_ocsc_0.020", "sb_ocsc_0.015",
               "sb_ocsc_0.010", "sb_ocsc_0.007", "sb_ocsc_0.005"]
    pid_keys = ["pid_risk_0.040", "pid_risk_0.020", "pid_risk_0.010", "pid_risk_0.005"]
    od_keys = ["off_dual_0.020_0.050", "off_dual_0.020_0.035", "off_dual_0.020_0.030", "off_dual_0.015_0.020"]

    ax3.plot([mt[k]["mean_w"] for k in sb_keys], [mt[k]["hf95"] for k in sb_keys],
             color=OI["orange"], marker="o", ms=3.4, lw=1.3, label="Single-Budget OCSC")
    ax3.plot([mt[k]["mean_w"] for k in pid_keys], [mt[k]["hf95"] for k in pid_keys],
             color=OI["skyblue"], marker="s", ms=3.4, lw=1.3, ls="--", label="Conformal PID")
    ax3.plot([mt[k]["mean_w"] for k in od_keys], [mt[k]["hf95"] for k in od_keys],
             color=OI["grey"], marker="^", ms=3.6, lw=1.1, ls=":", label="Offline Dual-CRC")

    db_w = mt["db_ocsc_max"]["mean_w"]
    db_r = mt["db_ocsc_max"]["hf95"]
    seed_std = e5_ms["repeated_measures_nominal"]["methods_5seed_summary"]["db_ocsc_max"]["hf95_sd_across_5seeds"]
    ax3.errorbar([db_w], [db_r], yerr=[seed_std], fmt="*", color=OI["blue"], ms=11,
                 markeredgecolor="white", markeredgewidth=0.5, zorder=8, label="DB-OCSC (5-seed)")

    y_pid_interp = e2_cv["observed_matching_details"]["H2"]["y_interp"]
    ax3.axvline(db_w, color=OI["blue"], lw=0.65, ls=":", alpha=0.6)
    ax3.annotate("", xy=(db_w, db_r + 0.004), xytext=(db_w, y_pid_interp),
                 arrowprops=dict(arrowstyle="<->", color=OI["blue"], lw=1.05))
    d1_rel = 100.0 * (e5_delay["nominal"]["d1"]["hf95"] - db_r) / db_r
    d3_rel = 100.0 * (e5_delay["nominal"]["d3"]["hf95"] - db_r) / db_r
    d3_vol = float(e5_delay["nominal"]["d3"]["delta_vs_d0"]["q99_volume_abs_mm3"])
    ax3.text(0.86, 0.186,
             f"−27.3% vs. Single-Budget\n−30.0% vs. Conformal PID\n0% lockout (2,135 shifts)\n+{d1_rel:.1f}–{d3_rel:.1f}% risk (+{d3_vol:,.0f} Mm³)\nat 1–3 d telemetry lag",
             fontsize=5.1, fontweight="bold", color=OI["blue"], va="center", ha="left",
             bbox=dict(boxstyle="round,pad=0.18", fc="#F2F8FC", ec=OI["blue"], lw=0.45))

    ax3.set_xlim(0.18, 1.64)
    ax3.set_ylim(0.086, 0.282)
    ax3.set_xlabel(r"Mean safety-margin width $\bar{W}$ (mm d$^{-1}$)", fontsize=6.8)
    ax3.set_ylabel(r"Flood-shortfall risk $R_{95}^{\mathrm{trunc}}$", fontsize=6.8)
    ax3.legend(loc="upper right", fontsize=5.4, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "graphical_abstract.pdf", format="pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "graphical_abstract.png", format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    setup_pub_style()
    e1 = load_json("experiments/exp001_theory_and_dev48_freeze/results/metrics.json")
    e2_mm = load_json("experiments/exp002_blind623_main_confirmation/results/main_methods_table.json")
    e2_cv = load_json("experiments/exp002_blind623_main_confirmation/results/confirmatory_verdicts.json")
    e3_dw = load_json("experiments/exp003_drought_windup_and_dualmiss_audit/results/drought_windup_audit.json")
    e3_q99 = load_json("experiments/exp003_drought_windup_and_dualmiss_audit/results/q99_dualmiss_volume_audit.json")
    e4_lo = load_json("experiments/exp004_loro18_spatial_extrapolation/results/loro18_scenario_comparison.json")
    e4_te = load_json("experiments/exp004_loro18_spatial_extrapolation/results/transfer_error_decomposition.json")
    e5_ms = load_json("experiments/exp005_multiseed_and_sensitivity_robustness/results/multiseed_audit.json")
    e5_lc = load_json("experiments/exp005_multiseed_and_sensitivity_robustness/results/layer_c_slack_distribution.json")
    e5_zh = load_json("experiments/exp005_multiseed_and_sensitivity_robustness/results/raw_scale_zh_noninferiority_audit.json")
    e5_sens = load_json("experiments/exp005_multiseed_and_sensitivity_robustness/results/sensitivity_grid_10x2.json")
    e5_delay = load_json("experiments/exp005_multiseed_and_sensitivity_robustness/results/observation_delay_boundary.json")
    e5_ac = load_json("experiments/exp005_multiseed_and_sensitivity_robustness/results/asymmetric_cost_curves.json")
    conus_basins = load_json("paper/data/plot_conus_basins.json")
    slices = load_json("paper/data/plot_hydro_slices.json")
    hydro_diag = load_json("paper/data/hydro_diagnostics_summary.json")
    res_edss = load_json("paper/data/reservoir_edss_exp006.json")
    res_slice = load_json("paper/data/plot_reservoir_edss_slice.json")

    export_tables(e2_mm, e2_cv, e3_dw, e3_q99, e4_te, e4_lo, e5_ms, e5_sens, e5_delay, e5_ac, hydro_diag, e5_zh, res_edss)
    make_fig1_study_map(conus_basins)
    make_fig2_operator(e1)
    make_fig3_pareto(e2_mm, e2_cv, e5_ms)
    make_fig4_tightness(e5_lc, e5_zh)
    make_fig5_drought_hydrographs(e3_dw, e3_q99, slices)
    make_fig6_loro(e4_te, e5_delay)
    make_fig7_software_reservoir_edss(res_edss, res_slice)
    make_figS1_humid_snow_hydrographs(slices)
    make_graphical_abstract(conus_basins, slices, e2_mm, e2_cv, e5_ms, e5_delay)
    print("✓ Generated 11 CSV tables in paper/data/tables/ and 7 main + 1 supp figures + graphical abstract (PDF+PNG) in paper/figures/")


if __name__ == "__main__":
    main()
