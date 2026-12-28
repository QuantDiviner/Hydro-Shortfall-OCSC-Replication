"""CSDMS Basic Model Interface (BMI v2.0) component wrapper for Hydro-Shortfall-OCSC.

Implements the complete 41-method Community Surface Dynamics Modeling System (CSDMS)
Basic Model Interface v2.0 specification (Hutton et al., 2020; Peckham et al., 2013)
so that `DB-OCSC` can be coupled into BMI-compliant hydrological modeling frameworks
(such as NOAA NextGen / OWP, CSDMS pymt, or multi-gauge basin workflows) without
modifying upstream rainfall-runoff models.

Supports both single-watershed deployment (`n_gauges = 1`) and vectorized multi-gauge
river-network deployment (`n_gauges >= 1` on an unstructured `points` grid `grid_id = 0`).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .streaming import CalibrationArtifact, OnlineShortfallController

try:
    from bmipy import Bmi as _BaseBmi  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional runtime interface base
    _BaseBmi = object


class BmiDbOcsc(_BaseBmi):  # type: ignore[misc]
    """CSDMS BMI v2.0 compliant component for Dual-Budget Online Conformal Shortfall Control."""

    COMPONENT_NAME = "Hydro-Shortfall-OCSC (DB-OCSC: Dual-Budget Online Conformal Shortfall Control)"

    INPUT_VAR_NAMES = (
        "channel_water__predicted_volume_flow_rate",
        "atmosphere_water__precipitation_leq-volume_flux",
        "atmosphere_air__daily_maximum_temperature",
        "snowpack__liquid-equivalent_depth",
        "channel_water__observed_volume_flow_rate",
        "controller__external_active_gate_flag",
    )

    OUTPUT_VAR_NAMES = (
        "channel_water__upper_safety_bound_flow_rate",
        "channel_water__safety_margin_width",
        "controller__baseline_state",
        "controller__gated_state",
        "controller__effective_state",
        "controller__active_regime_flag",
        "controller__bounded_shortfall_loss",
    )

    _VAR_UNITS: dict[str, str] = {
        "channel_water__predicted_volume_flow_rate": "mm d-1",
        "atmosphere_water__precipitation_leq-volume_flux": "mm d-1",
        "atmosphere_air__daily_maximum_temperature": "degC",
        "snowpack__liquid-equivalent_depth": "mm",
        "channel_water__observed_volume_flow_rate": "mm d-1",
        "controller__external_active_gate_flag": "1",
        "channel_water__upper_safety_bound_flow_rate": "mm d-1",
        "channel_water__safety_margin_width": "mm d-1",
        "controller__baseline_state": "1",
        "controller__gated_state": "1",
        "controller__effective_state": "1",
        "controller__active_regime_flag": "1",
        "controller__bounded_shortfall_loss": "1",
    }

    def __init__(self) -> None:
        self._initialized: bool = False
        self._controllers: list[OnlineShortfallController] = []
        self._n_gauges: int = 0
        self._use_external_gate: bool = False
        self._start_time: float = 0.0
        self._current_time: float = 0.0
        self._end_time: float = 36500.0
        self._time_step: float = 1.0
        self._coords_x: np.ndarray = np.zeros(0, dtype=np.float64)
        self._coords_y: np.ndarray = np.zeros(0, dtype=np.float64)
        self._buffers: dict[str, np.ndarray] = {}
        self._checkpoint_out: Path | None = None

    def _allocate_buffers(self, n: int) -> None:
        self._buffers = {
            "channel_water__predicted_volume_flow_rate": np.zeros(n, dtype=np.float64),
            "atmosphere_water__precipitation_leq-volume_flux": np.zeros(n, dtype=np.float64),
            "atmosphere_air__daily_maximum_temperature": np.zeros(n, dtype=np.float64),
            "snowpack__liquid-equivalent_depth": np.zeros(n, dtype=np.float64),
            "channel_water__observed_volume_flow_rate": np.full(n, np.nan, dtype=np.float64),
            "controller__external_active_gate_flag": np.full(n, np.nan, dtype=np.float64),
            "channel_water__upper_safety_bound_flow_rate": np.full(n, np.nan, dtype=np.float64),
            "channel_water__safety_margin_width": np.full(n, np.nan, dtype=np.float64),
            "controller__baseline_state": np.zeros(n, dtype=np.float64),
            "controller__gated_state": np.zeros(n, dtype=np.float64),
            "controller__effective_state": np.zeros(n, dtype=np.float64),
            "controller__active_regime_flag": np.zeros(n, dtype=np.float64),
            "controller__bounded_shortfall_loss": np.full(n, np.nan, dtype=np.float64),
        }
        for i, ctrl in enumerate(self._controllers):
            self._buffers["controller__baseline_state"][i] = ctrl.lam_b
            self._buffers["controller__gated_state"][i] = ctrl.lam_g

    # ------------------------------------------------------------------
    # 1. Model control functions
    # ------------------------------------------------------------------
    def initialize(self, config_file: str) -> None:
        """Initialize single-gauge or multi-gauge DB-OCSC instance from a JSON config file."""
        if not config_file:
            raise ValueError("BMI initialize requires a path to a JSON configuration file")
        cfg_path = Path(config_file)
        cfg: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))

        self._start_time = float(cfg.get("start_time", 0.0))
        self._current_time = self._start_time
        self._end_time = float(cfg.get("end_time", 36500.0))
        self._time_step = float(cfg.get("time_step", 1.0))
        self._use_external_gate = bool(cfg.get("use_external_gate", False))
        ckpt_out = cfg.get("checkpoint_output_path")
        self._checkpoint_out = None if not ckpt_out else Path(str(ckpt_out))

        controllers: list[OnlineShortfallController] = []
        if "checkpoints" in cfg:
            for cp_entry in cfg["checkpoints"]:
                cp_path = Path(cp_entry)
                if not cp_path.is_absolute():
                    cp_path = (cfg_path.parent / cp_path).resolve()
                controllers.append(OnlineShortfallController.load_checkpoint(cp_path))
        elif "gauges" in cfg:
            for g_cfg in cfg["gauges"]:
                if "state_dict" in g_cfg:
                    controllers.append(OnlineShortfallController.from_state_dict(g_cfg["state_dict"]))
                elif "calibration_series" in g_cfg:
                    cs = g_cfg["calibration_series"]
                    controllers.append(
                        OnlineShortfallController.from_calibration(
                            q_obs_cal=cs["q_obs"],
                            q_tilde_cal=cs["q_tilde"],
                            prcp_cal=cs.get("prcp"),
                            tmax_cal=cs.get("tmax"),
                            swe_cal=cs.get("swe"),
                            basin_id=str(g_cfg.get("basin_id", "gauge_0")),
                            delay_days=int(g_cfg.get("delay_days", cfg.get("delay_days", 0))),
                            alpha_base=float(g_cfg.get("alpha_base", 0.02)),
                            alpha_gate=float(g_cfg.get("alpha_gate", 0.03)),
                            eta_base=float(g_cfg.get("eta_base", 0.05)),
                            eta_gate=float(g_cfg.get("eta_gate", 0.10)),
                            kappa=float(g_cfg.get("kappa", 1.0)),
                            b_cap=float(g_cfg.get("b_cap", 1.0)),
                        )
                    )
                else:
                    art = CalibrationArtifact.from_dict(g_cfg)
                    controllers.append(OnlineShortfallController(art))
        elif "schema" in cfg and cfg["schema"].startswith("hydro-shortfall-ocsc-checkpoint"):
            controllers.append(OnlineShortfallController.from_state_dict(cfg))
        else:
            art = CalibrationArtifact.from_dict(cfg)
            controllers.append(OnlineShortfallController(art))

        if not controllers:
            raise ValueError("BMI configuration must define at least one gauge controller")

        self._controllers = controllers
        self._n_gauges = len(controllers)
        lons = cfg.get("longitude", [float(i) for i in range(self._n_gauges)])
        lats = cfg.get("latitude", [0.0 for _ in range(self._n_gauges)])
        self._coords_x = np.asarray(lons, dtype=np.float64)
        self._coords_y = np.asarray(lats, dtype=np.float64)
        self._allocate_buffers(self._n_gauges)
        self._initialized = True

    def update(self) -> None:
        """Advance all configured stream gauges by one daily post-processing & assimilation step."""
        if not self._initialized:
            raise RuntimeError("BmiDbOcsc must be initialized before calling update()")

        q_pred = self._buffers["channel_water__predicted_volume_flow_rate"]
        prcp = self._buffers["atmosphere_water__precipitation_leq-volume_flux"]
        tmax = self._buffers["atmosphere_air__daily_maximum_temperature"]
        swe = self._buffers["snowpack__liquid-equivalent_depth"]
        q_obs = self._buffers["channel_water__observed_volume_flow_rate"]
        ext_w = self._buffers["controller__external_active_gate_flag"]

        u_buf = self._buffers["channel_water__upper_safety_bound_flow_rate"]
        w_buf = self._buffers["channel_water__safety_margin_width"]
        lb_buf = self._buffers["controller__baseline_state"]
        lg_buf = self._buffers["controller__gated_state"]
        th_buf = self._buffers["controller__effective_state"]
        gate_buf = self._buffers["controller__active_regime_flag"]
        loss_buf = self._buffers["controller__bounded_shortfall_loss"]

        for i, ctrl in enumerate(self._controllers):
            use_w = self._use_external_gate or (not np.isnan(ext_w[i]))
            obs_i = None if np.isnan(q_obs[i]) else float(q_obs[i])
            if use_w:
                res = ctrl.step(
                    float(q_pred[i]),
                    obs_i,
                    w_t=float(ext_w[i]),
                    is_valid_obs=(obs_i is not None and obs_i >= 0.0),
                )
            else:
                res = ctrl.step(
                    float(q_pred[i]),
                    obs_i,
                    prcp_t=float(prcp[i]),
                    tmax_t=float(tmax[i]),
                    swe_t=float(swe[i]),
                    is_valid_obs=(obs_i is not None and obs_i >= 0.0),
                )
            u_buf[i] = res.upper_bound
            w_buf[i] = res.margin_width
            lb_buf[i] = res.lam_b_next
            lg_buf[i] = res.lam_g_next
            th_buf[i] = res.theta_eff
            gate_buf[i] = res.w_gate
            loss_buf[i] = np.nan if res.assimilated_loss is None else res.assimilated_loss

        self._current_time += self._time_step

    def update_until(self, time: float) -> None:
        if not self._initialized:
            raise RuntimeError("BmiDbOcsc must be initialized before calling update_until()")
        target = float(time)
        if target < self._current_time - 1e-12:
            raise ValueError(f"Target time {target} precedes current model time {self._current_time}")
        while self._current_time + 0.5 * self._time_step <= target:
            self.update()

    def finalize(self) -> None:
        if self._initialized and self._checkpoint_out is not None:
            payload = {
                "n_gauges": self._n_gauges,
                "current_time": self._current_time,
                "gauges": [c.to_state_dict() for c in self._controllers],
            }
            self._checkpoint_out.parent.mkdir(parents=True, exist_ok=True)
            self._checkpoint_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        self._controllers = []
        self._buffers = {}
        self._n_gauges = 0
        self._initialized = False

    # ------------------------------------------------------------------
    # 2. Model information functions
    # ------------------------------------------------------------------
    def get_component_name(self) -> str:
        return self.COMPONENT_NAME

    def get_input_item_count(self) -> int:
        return len(self.INPUT_VAR_NAMES)

    def get_output_item_count(self) -> int:
        return len(self.OUTPUT_VAR_NAMES)

    def get_input_var_names(self) -> tuple[str, ...]:
        return self.INPUT_VAR_NAMES

    def get_output_var_names(self) -> tuple[str, ...]:
        return self.OUTPUT_VAR_NAMES

    # ------------------------------------------------------------------
    # 3. Variable information functions
    # ------------------------------------------------------------------
    def _check_var(self, name: str) -> None:
        if name not in self._VAR_UNITS:
            raise KeyError(f"Unknown BMI variable name: {name!r}")

    def get_var_grid(self, name: str) -> int:
        self._check_var(name)
        return 0

    def get_var_type(self, name: str) -> str:
        self._check_var(name)
        return "float64"

    def get_var_units(self, name: str) -> str:
        self._check_var(name)
        return self._VAR_UNITS[name]

    def get_var_itemsize(self, name: str) -> int:
        self._check_var(name)
        return int(np.dtype(np.float64).itemsize)

    def get_var_nbytes(self, name: str) -> int:
        self._check_var(name)
        return int(self._buffers[name].nbytes) if self._initialized else 0

    def get_var_location(self, name: str) -> str:
        self._check_var(name)
        return "node"

    # ------------------------------------------------------------------
    # 4. Time functions
    # ------------------------------------------------------------------
    def get_current_time(self) -> float:
        return self._current_time

    def get_start_time(self) -> float:
        return self._start_time

    def get_end_time(self) -> float:
        return self._end_time

    def get_time_units(self) -> str:
        return "d"

    def get_time_step(self) -> float:
        return self._time_step

    # ------------------------------------------------------------------
    # 5. Variable getters and setters
    # ------------------------------------------------------------------
    def get_value(self, name: str, dest: np.ndarray) -> np.ndarray:
        self._check_var(name)
        np.copyto(dest, self._buffers[name])
        return dest

    def get_value_ptr(self, name: str) -> np.ndarray:
        self._check_var(name)
        return self._buffers[name]

    def get_value_at_indices(self, name: str, dest: np.ndarray, inds: np.ndarray) -> np.ndarray:
        self._check_var(name)
        np.copyto(dest, self._buffers[name][inds])
        return dest

    def set_value(self, name: str, src: np.ndarray) -> None:
        self._check_var(name)
        arr = np.asarray(src, dtype=np.float64).reshape(-1)
        if arr.size != self._n_gauges:
            raise ValueError(f"Expected {self._n_gauges} elements for {name!r}, got {arr.size}")
        np.copyto(self._buffers[name], arr)

    def set_value_at_indices(self, name: str, inds: np.ndarray, src: np.ndarray) -> None:
        self._check_var(name)
        self._buffers[name][inds] = np.asarray(src, dtype=np.float64)

    # ------------------------------------------------------------------
    # 6. Model grid functions (Grid 0: unstructured stream-gauge points)
    # ------------------------------------------------------------------
    def _check_grid(self, grid: int) -> None:
        if grid != 0:
            raise ValueError(f"Only grid 0 is defined, got {grid}")

    def get_grid_rank(self, grid: int) -> int:
        self._check_grid(grid)
        return 2

    def get_grid_size(self, grid: int) -> int:
        self._check_grid(grid)
        return self._n_gauges

    def get_grid_type(self, grid: int) -> str:
        self._check_grid(grid)
        return "points"

    def get_grid_shape(self, grid: int, shape: np.ndarray) -> np.ndarray:
        self._check_grid(grid)
        raise NotImplementedError("Unstructured `points` grid has no structured shape")

    def get_grid_spacing(self, grid: int, spacing: np.ndarray) -> np.ndarray:
        self._check_grid(grid)
        raise NotImplementedError("Unstructured `points` grid has no uniform spacing")

    def get_grid_origin(self, grid: int, origin: np.ndarray) -> np.ndarray:
        self._check_grid(grid)
        raise NotImplementedError("Unstructured `points` grid has no structured origin")

    def get_grid_x(self, grid: int, x: np.ndarray) -> np.ndarray:
        self._check_grid(grid)
        np.copyto(x, self._coords_x)
        return x

    def get_grid_y(self, grid: int, y: np.ndarray) -> np.ndarray:
        self._check_grid(grid)
        np.copyto(y, self._coords_y)
        return y

    def get_grid_z(self, grid: int, z: np.ndarray) -> np.ndarray:
        self._check_grid(grid)
        raise NotImplementedError("2D watershed gauge `points` grid has no z coordinate")

    def get_grid_node_count(self, grid: int) -> int:
        self._check_grid(grid)
        return self._n_gauges

    def get_grid_edge_count(self, grid: int) -> int:
        self._check_grid(grid)
        return 0

    def get_grid_face_count(self, grid: int) -> int:
        self._check_grid(grid)
        return 0

    def get_grid_edge_nodes(self, grid: int, edge_nodes: np.ndarray) -> np.ndarray:
        self._check_grid(grid)
        return edge_nodes

    def get_grid_face_edges(self, grid: int, face_edges: np.ndarray) -> np.ndarray:
        self._check_grid(grid)
        return face_edges

    def get_grid_face_nodes(self, grid: int, face_nodes: np.ndarray) -> np.ndarray:
        self._check_grid(grid)
        return face_nodes

    def get_grid_nodes_per_face(self, grid: int, nodes_per_face: np.ndarray) -> np.ndarray:
        self._check_grid(grid)
        return nodes_per_face
