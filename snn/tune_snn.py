#!/usr/bin/env python3
"""Vary one SNN setting at a time and rank runs using validation only."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = Path(__file__).with_name("snn_mlp.py")
DEFAULT_VALUES = {
    "delta-threshold": (0.25, 0.50, 0.75),
    "beta": (0.85, 0.90, 0.95),
    "lr": (0.0003, 0.001, 0.003),
}
BASELINE = {"delta-threshold": 0.50, "beta": 0.90, "lr": 0.001}
CLASSES = ["circle", "square", "stroke", "triangle", "idle"]

sys.path.insert(0, str(ROOT / "filters"))
from split_manifest import read_split_manifest


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "imu")
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--filter", choices=("raw", "fir", "iir"), default="fir")
    parser.add_argument("--sweep", choices=DEFAULT_VALUES, required=True)
    parser.add_argument("--values", type=float, nargs="+", help="use specific values instead of the default grid")
    for parameter, default in BASELINE.items():
        parser.add_argument(f"--{parameter}", type=float, default=default,
                            help=f"fixed setting when it is not being swept (default {default:g})")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--augment", action="store_true", help="enable the existing training augmentation")
    parser.add_argument("--dry-run", action="store_true", help="print the trial commands without training")
    args = parser.parse_args()
    args.values = args.values or DEFAULT_VALUES[args.sweep]
    if len(set(args.values)) != len(args.values) or len(set(args.seeds)) != len(args.seeds):
        parser.error("values and seeds must be unique")
    if args.epochs < 1 or any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error("epochs must be positive and seeds must fit in uint32")
    for parameter in BASELINE:
        values = args.values if parameter == args.sweep else [getattr(args, parameter.replace("-", "_"))]
        for value in values:
            valid = 0 <= value <= 1 if parameter == "beta" else value > 0
            if not math.isfinite(value) or not valid:
                parser.error(f"invalid value for {parameter}: {value}")
    return args


def trial_command(args, value, seed, trial_dir):
    settings = {key: getattr(args, key.replace("-", "_")) for key in BASELINE}
    settings[args.sweep] = value
    command = [
        sys.executable, "-u", str(TRAIN_SCRIPT), "--validation-only",
        "--data-root", str(args.data_root.resolve()), "--split-manifest", str(args.split_manifest.resolve()),
        "--filter", args.filter, "--seed", str(seed), "--epochs", str(args.epochs),
        "--output-dir", str(trial_dir),
    ]
    for name, setting in settings.items():
        command.extend([f"--{name}", str(setting)])
    if not args.augment:
        command.append("--no-augment")
    return command


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_sweep(args):
    output = args.output_dir.resolve()
    if not args.dry_run:
        split_takes = read_split_manifest(args.split_manifest, CLASSES)
        missing = [take for takes in split_takes.values() for take in takes
                   if not (args.data_root / take).is_file()]
        if missing:
            raise ValueError(f"Takes missing from {args.data_root}: {', '.join(missing)}")
        output.mkdir(parents=True, exist_ok=False)

    trials = []
    ranking = []
    data_sha256 = None
    for index, value in enumerate(args.values, start=1):
        repeats = []
        for seed in args.seeds:
            trial = output / f"trial_{index:02d}_s{seed}"
            command = trial_command(args, value, seed, trial)
            if args.dry_run:
                print(shlex.join(command))
                continue
            log = output / f"{trial.name}.log"
            print(f"{args.sweep}={value:g} seed={seed}. Log: {log}", flush=True)
            with log.open("w", encoding="utf-8") as file:
                file.write(shlex.join(command) + "\n\n")
                file.flush()
                result = subprocess.run(command, env={**os.environ, "MPLBACKEND": "Agg"},
                                        stdout=file, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f"{trial.name} exited with code {result.returncode}. See {log}")
            report = json.loads((trial / "reports" / "validation_results.json").read_text())
            checkpoint = trial / "models" / "snn_mlp_checkpoint.pt"
            if not checkpoint.is_file() or report["classes"] != CLASSES:
                raise RuntimeError(f"{trial.name}: expected a checkpoint with five classes including idle")
            data_sha256 = data_sha256 or report["data_sha256"]
            if report["data_sha256"] != data_sha256:
                raise RuntimeError(f"{trial.name}: the data changed during the sweep")
            row = {
                "parameter": args.sweep, "value": value,
                **{name: report[name] for name in ("seed", "filter", "delta_threshold", "beta", "lr",
                                                  "augment", "epochs", "best_epoch", "val_accuracy",
                                                  "macro_f1", "idle_false_gesture_rate")},
                **{f"spikes_{name}": count for name, count in report["spikes_per_window"].items()},
                "checkpoint": checkpoint.relative_to(output).as_posix(),
            }
            trials.append(row)
            repeats.append(row)
            write_csv(output / "trials.csv", trials)
        if repeats:
            accuracy = [row["val_accuracy"] for row in repeats]
            ranking.append({
                "parameter": args.sweep, "value": value, "n_seeds": len(repeats),
                "val_accuracy_mean": statistics.mean(accuracy),
                "val_accuracy_std": statistics.stdev(accuracy) if len(accuracy) > 1 else "",
                "macro_f1_mean": statistics.mean(row["macro_f1"] for row in repeats),
                "idle_false_gesture_rate_mean": statistics.mean(row["idle_false_gesture_rate"] for row in repeats),
                "input_spikes_mean": statistics.mean(row["spikes_input"] for row in repeats),
            })
    if ranking:
        ranking.sort(key=lambda row: (-row["val_accuracy_mean"], row["idle_false_gesture_rate_mean"]))
        write_csv(output / "ranking.csv", ranking)
        print(f"Validation ranking: {output / 'ranking.csv'}")


if __name__ == "__main__":
    try:
        run_sweep(parse_args())
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error))
