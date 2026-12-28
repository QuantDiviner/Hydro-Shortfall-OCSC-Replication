"""Production package for Dual-Budget Online Conformal Shortfall Control (DB-OCSC, v1.1.0)."""
from __future__ import annotations

from typing import Any

from .db_ocsc import calibrate_offline_crc, run_db_ocsc_basin
from .envelope import (
    ALPHA_01,
    C0_SCALE,
    EPS_LOG,
    bounded_shortfall_loss,
    untruncated_decomposition,
    upper_bound_u,
)
from .gates import (
    build_fixed_seasonal_gate,
    build_hydro_gates,
    build_random_seasonal_gate,
    compute_causal_proxies,
)
from .reservoir_edss import (
    ReservoirSpec,
    simulate_reservoir_edss,
    specific_discharge_to_mm3_d,
)
from .streaming import CalibrationArtifact, OnlineShortfallController, StepResult

__version__ = "1.1.0"

__all__ = [
    "__version__",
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
    "CalibrationArtifact",
    "StepResult",
    "OnlineShortfallController",
    "ReservoirSpec",
    "specific_discharge_to_mm3_d",
    "simulate_reservoir_edss",
    "BmiDbOcsc",
    "postprocess_dataframe",
    "postprocess_xarray",
    "postprocess_neuralhydrology_results",
]


def __getattr__(name: str) -> Any:
    if name == "BmiDbOcsc":
        from .bmi import BmiDbOcsc

        return BmiDbOcsc
    if name in (
        "postprocess_dataframe",
        "postprocess_xarray",
        "postprocess_neuralhydrology_results",
    ):
        from . import adapters

        return getattr(adapters, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
