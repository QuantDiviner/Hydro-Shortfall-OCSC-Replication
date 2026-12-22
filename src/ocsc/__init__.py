"""Production package for Dual-Budget Online Conformal Shortfall Control (DB-OCSC)."""
from .envelope import EPS_LOG, C0_SCALE, ALPHA_01, upper_bound_u, bounded_shortfall_loss, untruncated_decomposition
from .gates import compute_causal_proxies, build_hydro_gates, build_fixed_seasonal_gate, build_random_seasonal_gate
from .db_ocsc import calibrate_offline_crc, run_db_ocsc_basin

__all__ = [
    "EPS_LOG",
    "C0_SCALE",
    "ALPHA_01",
    "upper_bound_u",
    "bounded_shortfall_loss",
    "untruncated_decomposition",
    "compute_causal_proxies",
    "build_hydro_gates",
    "build_fixed_seasonal_gate",
    "build_random_seasonal_gate",
    "calibrate_offline_crc",
    "run_db_ocsc_basin",
]
