"""Literature-faithful and common-component baseline runners for Hydro-Shortfall-OCSC."""
from .runners import (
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

__all__ = [
    "empirical_quantile_sorted",
    "run_aci_logspace",
    "run_dtaci",
    "run_agaci",
    "run_sb_ocsc",
    "run_pid_risk",
    "run_gated_pid",
    "run_offline_dual_crc",
    "run_rolling_rc_original",
    "run_rolling_residual_recal",
]
