#!/usr/bin/env python3
"""Reproduce the 4 missing exp009 NeuralHydrology LSTM seeds (7, 137, 1337, 2024)
using the exact pre-registered config.yml parameters from data/external/exp009_upstream/.

Writes outputs into .cache/exp009_repro/exp009_seed{NNN}/ (gitignored) and validates
671-basin validation (1990-10-01..2000-09-30) and test (2000-10-01..2014-09-30) pickles.
"""
from __future__ import annotations

import argparse
import pathlib
import shutil
import subprocess
import sys
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
NH_DATA_DIR = ROOT / ".cache/camels_us_nh"
BASIN_FILE = NH_DATA_DIR / "basin_list_671.txt"
OUT_ROOT = ROOT / ".cache/exp009_repro"
NH_RUN = shutil.which("nh-run") or "nh-run"
REF_CFG = ROOT / "data/external/exp009_upstream/exp009_seed007_0205_215826/config.yml"


def build_config(seed: int, device: str, num_workers: int) -> tuple[pathlib.Path, pathlib.Path]:
    cfg = yaml.safe_load(REF_CFG.read_text(encoding="utf-8"))
    run_base = OUT_ROOT / f"seed{seed:03d}"
    run_base.mkdir(parents=True, exist_ok=True)
    cfg["seed"] = int(seed)
    cfg["experiment_name"] = f"exp009_seed{seed:03d}_repro"
    cfg["device"] = device
    cfg["num_workers"] = int(num_workers)
    cfg["data_dir"] = str(NH_DATA_DIR.resolve())
    cfg["train_basin_file"] = str(BASIN_FILE.resolve())
    cfg["validation_basin_file"] = str(BASIN_FILE.resolve())
    cfg["test_basin_file"] = str(BASIN_FILE.resolve())
    cfg["run_dir"] = str(run_base.resolve())
    cfg.pop("img_log_dir", None)
    cfg.pop("train_dir", None)
    cfg.pop("commit_hash", None)
    cfg.pop("package_version", None)
    cfg_path = run_base / f"config_seed{seed:03d}.yml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=True), encoding="utf-8")
    return cfg_path, run_base


def run_seed(seed: int, device: str, num_workers: int) -> None:
    cfg_path, run_base = build_config(seed, device, num_workers)
    print(f"[seed={seed}] Starting nh-run train with {cfg_path} (device={device})...", flush=True)
    subprocess.run([NH_RUN, "train", "--config-file", str(cfg_path)], check=True)
    # Find created run dir
    candidates = sorted(run_base.glob(f"exp009_seed{seed:03d}_repro_*"))
    if not candidates:
        raise RuntimeError(f"No run directory created under {run_base}")
    actual_run_dir = candidates[-1]
    print(f"[seed={seed}] Running nh-run evaluate on {actual_run_dir} --epoch 30...", flush=True)
    subprocess.run([NH_RUN, "evaluate", "--run-dir", str(actual_run_dir), "--epoch", "30"], check=True)
    val_p = actual_run_dir / "validation/model_epoch030/validation_results.p"
    test_p = actual_run_dir / "test/model_epoch030/test_results.p"
    if not (val_p.exists() and test_p.exists()):
        raise RuntimeError(f"Missing expected pickles for seed={seed}: {val_p}, {test_p}")
    print(f"[seed={seed}] DONE: val={val_p} test={test_p}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[7, 137, 1337, 2024])
    ap.add_argument("--device", type=str, default="cpu", choices=["cpu", "mps"])
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args()
    for s in args.seeds:
        run_seed(s, args.device, args.num_workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
