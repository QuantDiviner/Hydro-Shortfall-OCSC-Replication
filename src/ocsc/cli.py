"""Command-line interface (`ocsc`) for operational calibration, checkpointed prediction, and CSV replay."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from typing import Sequence

from .bmi import BmiDbOcsc
from .gates import build_hydro_gates, compute_causal_proxies
from .streaming import OnlineShortfallController


def _read_csv_columns(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _float_or_nan(raw: str | None, default: float = 0.0) -> float:
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return float("nan")


def _cmd_calibrate(args: argparse.Namespace) -> int:
    rows = _read_csv_columns(Path(args.cal_csv))
    q_obs = [_float_or_nan(r.get(args.q_obs_col), float("nan")) for r in rows]
    q_pred = [_float_or_nan(r.get(args.q_pred_col), float("nan")) for r in rows]
    prcp = [_float_or_nan(r.get(args.prcp_col), 0.0) for r in rows]
    tmax = [_float_or_nan(r.get(args.tmax_col), 0.0) for r in rows]
    swe = [_float_or_nan(r.get(args.swe_col), 0.0) for r in rows]

    ctrl = OnlineShortfallController.from_calibration(
        q_obs,
        q_pred,
        prcp_cal=prcp,
        tmax_cal=tmax,
        swe_cal=swe,
        basin_id=args.basin_id,
        delay_days=args.delay_days,
        alpha_base=args.alpha_base,
        alpha_gate=args.alpha_gate,
        eta_base=args.eta_base,
        eta_gate=args.eta_gate,
        kappa=args.kappa,
        b_cap=args.b_cap,
    )
    saved = ctrl.save_checkpoint(args.checkpoint)
    print(
        json.dumps(
            {
                "status": "calibrated",
                "checkpoint": str(saved),
                "calibration": ctrl.calibration.to_dict(),
            },
            indent=2,
        )
    )
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    ctrl = OnlineShortfallController.load_checkpoint(args.checkpoint)
    if args.w_gate is not None:
        info = ctrl.predict_bound(args.q_pred, w_t=args.w_gate)
    else:
        info = ctrl.predict_bound(
            args.q_pred,
            prcp_t=args.prcp,
            tmax_t=args.tmax,
            swe_t=args.swe,
        )
    ctrl.save_checkpoint(args.checkpoint)
    print(json.dumps(info, indent=2))
    return 0


def _cmd_assimilate(args: argparse.Namespace) -> int:
    ctrl = OnlineShortfallController.load_checkpoint(args.checkpoint)
    q_obs = None if args.missing_obs else args.q_obs
    res = ctrl.assimilate(q_obs, is_valid_obs=(not args.missing_obs))
    ctrl.save_checkpoint(args.checkpoint)
    print(
        json.dumps(
            {
                "step_index": res.step_index,
                "assimilated_step_index": res.assimilated_step_index,
                "assimilated_loss": res.assimilated_loss,
                "lam_b_next": res.lam_b_next,
                "lam_g_next": res.lam_g_next,
                "assimilated_valid_obs": res.assimilated_valid_obs,
            },
            indent=2,
        )
    )
    return 0


def _cmd_replay_csv(args: argparse.Namespace) -> int:
    cal_rows = _read_csv_columns(Path(args.cal_csv))
    eval_rows = _read_csv_columns(Path(args.eval_csv))

    qo_c = [_float_or_nan(r.get(args.q_obs_col), float("nan")) for r in cal_rows]
    qp_c = [_float_or_nan(r.get(args.q_pred_col), float("nan")) for r in cal_rows]
    pr_c = [_float_or_nan(r.get(args.prcp_col), 0.0) for r in cal_rows]
    tm_c = [_float_or_nan(r.get(args.tmax_col), 0.0) for r in cal_rows]
    sw_c = [_float_or_nan(r.get(args.swe_col), 0.0) for r in cal_rows]

    qo_e = [_float_or_nan(r.get(args.q_obs_col), float("nan")) for r in eval_rows]
    qp_e = [_float_or_nan(r.get(args.q_pred_col), float("nan")) for r in eval_rows]
    pr_e = [_float_or_nan(r.get(args.prcp_col), 0.0) for r in eval_rows]
    tm_e = [_float_or_nan(r.get(args.tmax_col), 0.0) for r in eval_rows]
    sw_e = [_float_or_nan(r.get(args.swe_col), 0.0) for r in eval_rows]

    p3_all, m3_all = compute_causal_proxies(pr_c + pr_e, tm_c + tm_e, sw_c + sw_e)
    nc = len(cal_rows)
    qt_c = [max(0.0, x) if math.isfinite(x) else float("nan") for x in qp_c]
    qt_e = [max(0.0, x) if math.isfinite(x) else float("nan") for x in qp_e]
    vm_c = [math.isfinite(o) and o >= 0.0 and math.isfinite(q) for o, q in zip(qo_c, qt_c)]
    vm_e = [math.isfinite(o) and o >= 0.0 and math.isfinite(q) for o, q in zip(qo_e, qt_e)]

    ctrl = OnlineShortfallController.from_calibration(
        qo_c,
        qt_c,
        p3_cal=p3_all[:nc],
        m3_cal=m3_all[:nc],
        valid_mask_cal=vm_c,
        basin_id=args.basin_id,
        delay_days=args.delay_days,
    )
    qo_cv = [x for x, v in zip(qo_c, vm_c) if v]
    qt_cv = [x for x, v in zip(qt_c, vm_c) if v]
    p3_cv = [x for x, v in zip(p3_all[:nc], vm_c) if v]
    m3_cv = [x for x, v in zip(m3_all[:nc], vm_c) if v]
    gates = build_hydro_gates(qt_cv, p3_cv, m3_cv, qt_e, p3_all[nc:], m3_all[nc:])
    u_out, diag = ctrl.replay_series(qo_e, qt_e, w_val=gates["we_bin"], valid_mask=vm_e)

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(eval_rows[0].keys()) + ["upper_bound_u", "margin_width_w", "active_gate_w"]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row, u_val, qt_val, w_val in zip(eval_rows, u_out, qt_e, gates["we_bin"]):
            out_row = dict(row)
            out_row["upper_bound_u"] = "" if math.isnan(u_val) else f"{u_val:.6f}"
            out_row["margin_width_w"] = (
                "" if (math.isnan(u_val) or math.isnan(qt_val)) else f"{max(0.0, u_val - qt_val):.6f}"
            )
            out_row["active_gate_w"] = f"{w_val:.1f}"
            writer.writerow(out_row)

    if args.checkpoint:
        ctrl.save_checkpoint(args.checkpoint)
    print(json.dumps({"out_csv": str(out_path), "diagnostics": diag}, indent=2))
    return 0


def _cmd_bmi_info(_args: argparse.Namespace) -> int:
    bmi = BmiDbOcsc()
    payload = {
        "component_name": bmi.get_component_name(),
        "time_units": bmi.get_time_units(),
        "input_var_names": list(bmi.get_input_var_names()),
        "output_var_names": list(bmi.get_output_var_names()),
        "units": {
            v: bmi.get_var_units(v)
            for v in (*bmi.get_input_var_names(), *bmi.get_output_var_names())
        },
    }
    print(json.dumps(payload, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="ocsc",
        description="Hydro-Shortfall-OCSC v1.1 operational post-processing & checkpoint CLI.",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_cal = sub.add_parser("calibrate", help="Calibrate DB-OCSC from a historical CSV and save checkpoint.")
    p_cal.add_argument("--cal-csv", required=True)
    p_cal.add_argument("--checkpoint", required=True)
    p_cal.add_argument("--basin-id", default="default_basin")
    p_cal.add_argument("--delay-days", type=int, default=0)
    p_cal.add_argument("--q-obs-col", default="q_obs")
    p_cal.add_argument("--q-pred-col", default="q_pred")
    p_cal.add_argument("--prcp-col", default="prcp")
    p_cal.add_argument("--tmax-col", default="tmax")
    p_cal.add_argument("--swe-col", default="swe")
    p_cal.add_argument("--alpha-base", type=float, default=0.02)
    p_cal.add_argument("--alpha-gate", type=float, default=0.03)
    p_cal.add_argument("--eta-base", type=float, default=0.05)
    p_cal.add_argument("--eta-gate", type=float, default=0.10)
    p_cal.add_argument("--kappa", type=float, default=1.0)
    p_cal.add_argument("--b-cap", type=float, default=1.0)
    p_cal.set_defaults(func=_cmd_calibrate)

    p_pred = sub.add_parser("predict", help="Issue day-t upper flood-safety bound from a saved checkpoint.")
    p_pred.add_argument("--checkpoint", required=True)
    p_pred.add_argument("--q-pred", type=float, required=True)
    p_pred.add_argument("--prcp", type=float, default=0.0)
    p_pred.add_argument("--tmax", type=float, default=0.0)
    p_pred.add_argument("--swe", type=float, default=0.0)
    p_pred.add_argument("--w-gate", type=float, default=None)
    p_pred.set_defaults(func=_cmd_predict)

    p_ass = sub.add_parser("assimilate", help="Assimilate lagged stream-gauge observation into checkpoint.")
    p_ass.add_argument("--checkpoint", required=True)
    p_ass.add_argument("--q-obs", type=float, default=None)
    p_ass.add_argument("--missing-obs", action="store_true")
    p_ass.set_defaults(func=_cmd_assimilate)

    p_rep = sub.add_parser("replay-csv", help="Calibrate and replay DB-OCSC across CSV time series.")
    p_rep.add_argument("--cal-csv", required=True)
    p_rep.add_argument("--eval-csv", required=True)
    p_rep.add_argument("--out-csv", required=True)
    p_rep.add_argument("--checkpoint", default=None)
    p_rep.add_argument("--basin-id", default="default_basin")
    p_rep.add_argument("--delay-days", type=int, default=0)
    p_rep.add_argument("--q-obs-col", default="q_obs")
    p_rep.add_argument("--q-pred-col", default="q_pred")
    p_rep.add_argument("--prcp-col", default="prcp")
    p_rep.add_argument("--tmax-col", default="tmax")
    p_rep.add_argument("--swe-col", default="swe")
    p_rep.set_defaults(func=_cmd_replay_csv)

    p_bmi = sub.add_parser("bmi-info", help="Print CSDMS BMI v2.0 variable & unit metadata.")
    p_bmi.set_defaults(func=_cmd_bmi_info)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
