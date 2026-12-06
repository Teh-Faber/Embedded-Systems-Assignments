#!/usr/bin/env python3
"""Hardware vs software check: replays the exported test windows on the board.

    python replay_test.py --port /dev/ttyUSB1
    python replay_test.py --port /dev/ttyUSB1 --models cnn --repeat 5 --json replay.json

Reads the CNN training export and the Event-SNN fixed-point model package:
    cnn/trained_model/reports/test_vectors.txt
    snn/event_model/replay.npz
Each window is sent with `infer` (SW1 low). All windows of one model run before
the next model, so the partition is reconfigured only once per model.

Reports per model: agreement with Python (same window, same prediction),
accuracy against the label, confusion matrix, and inference time over all runs.
"""
import argparse
from collections import Counter
import json
import statistics
import sys
from pathlib import Path

import numpy as np

# imu_tool.py is in the same folder
sys.path.insert(0, str(Path(__file__).resolve().parent))
from imu_tool import Board, MODEL_MASKS, DEFAULT_BAUD  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RUN_DIRS = {
    "cnn": REPO / "cnn" / "trained_model",
    "snn": REPO / "snn" / "event_model",
}
VECTORS = {
    "cnn": RUN_DIRS["cnn"] / "reports" / "test_vectors.txt",
    "snn": RUN_DIRS["snn"] / "replay.npz",
}
N_CH = 6
# The SNN IP returns its spike counts after the logits (imu_snn.cpp):
# input, layer 1, layer 2, output layer
SNN_SPIKE_NAMES = ["input", "layer1", "layer2", "layer3"]


def results_file(model, default_filter):
    """results/<config>/board/replay.json for the model currently built."""
    info = {}
    for line in (RUN_DIRS[model] / "run_info.txt").read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            info[k.strip()] = v.strip()
    flt = info.get("filter", default_filter)   # runs made before --filter used fir
    if flt is None:
        raise SystemExit(f"{model}: run_info.txt has no filter; give --filter fir for an older run")
    noaug = "_noaug" if info.get("augment", "True").startswith("False") else ""
    idle = "_idle" if info.get("include_idle") == "True" else ""
    tag = f"_{info['tag']}" if info.get("tag") else ""
    config = info.get("config", f"{model}_{flt}_s{info['seed']}{noaug}{idle}{tag}")
    return REPO / "results" / config / "board" / "replay.json"


def load_vectors(path, window_size, n_classes):
    """-> list of (label, python_pred, window int16[window_size][N_CH])."""
    rows = []
    for lineno, line in enumerate(path.read_text().splitlines(), 1):
        v = line.split()
        if not v:
            continue
        if len(v) != 2 + n_classes + window_size * N_CH:
            raise SystemExit(f"{path}:{lineno}: test vectors must match the board's "
                             f"{window_size} samples and {n_classes} classes")
        window = np.array(v[2 + n_classes:], dtype=np.int64).astype(np.int16).reshape(window_size, N_CH)
        rows.append((int(v[0]), int(v[1]), window))
    return rows


def load_event_vectors(path, window_size, n_classes):
    """Load the selected Event-SNN's fixed-point test inputs and outputs."""
    with np.load(path, allow_pickle=False) as vectors:
        windows = vectors["windows"]
        labels = vectors["labels"]
        predictions = vectors["predictions"]
        scores = vectors["scores"]
    count = len(labels)
    if (count == 0 or windows.shape != (count, window_size, N_CH) or windows.dtype != np.int16
            or labels.shape != (count,) or predictions.shape != (count,)
            or scores.shape != (count, n_classes + len(SNN_SPIKE_NAMES))
            or np.any((labels < 0) | (labels >= n_classes))
            or np.any((predictions < 0) | (predictions >= n_classes))):
        raise SystemExit(f"{path}: Event-SNN vectors must match the board's "
                         f"{window_size} samples and {n_classes} classes")
    return [(int(label), int(prediction), window)
            for label, prediction, window in zip(labels, predictions, windows)], scores


def run_model(board, model, rows, n_classes, repeat, n_spikes=0, expected_scores=None):
    """Send every window `repeat` times; return a summary and one record per window.
    n_spikes: extra values after the logits (the SNN's spike counts), 0 for none."""
    cm = np.zeros((n_classes, n_classes), dtype=int)
    infer_us, per_window, dfx_us = [], [], None
    agree = correct = failed = 0
    spikes_all = []
    score_mismatch_windows = set()

    for i, (label, py_pred, window) in enumerate(rows):
        preds, spikes = [], None
        for _ in range(repeat):
            # The PS reads n_classes + n_spikes words; the class index comes from the IP
            results, dfx = board.infer(window, MODEL_MASKS[model], n_classes + n_spikes)
            if model in dfx and dfx_us is None:
                dfx_us = dfx[model]             # first call loads the module
            r = results[model]
            if r["status"] != 0:
                failed += 1
                preds.append(None)
                continue
            preds.append(r["class_id"])
            infer_us.append(r["infer_us"])
            if expected_scores is not None and list(r["scores"]) != expected_scores[i, :n_classes + n_spikes].tolist():
                score_mismatch_windows.add(i)
            if n_spikes and spikes is None:
                spikes = r["scores"][n_classes:n_classes + n_spikes]
        if spikes is not None:
            spikes_all.append(spikes)

        hw = preds[0]
        if any(p != hw for p in preds):
            print(f"  window {i}: board gave different classes over repeats: {preds}")
        if hw is not None:
            cm[label, hw] += 1
            agree += hw == py_pred
            correct += hw == label
        per_window.append({"index": i, "label": label, "python": py_pred, "board": preds})
        if spikes is not None:
            per_window[-1]["spikes"] = dict(zip(SNN_SPIKE_NAMES, spikes))
        print(f"\r  {model.upper()} {i + 1}/{len(rows)}", end="", flush=True)
    print()

    n = len(rows)
    summary = {
        "windows": n, "repeat": repeat, "failed_runs": failed,
        "agreement": agree, "agreement_pct": 100.0 * agree / n,
        "correct": correct, "accuracy_pct": 100.0 * correct / n,
        "confusion": cm.tolist(),
        "infer_us_mean": statistics.mean(infer_us) if infer_us else None,
        "infer_us_std": statistics.stdev(infer_us) if len(infer_us) > 1 else 0.0,
        "infer_us_min": min(infer_us) if infer_us else None,
        "infer_us_max": max(infer_us) if infer_us else None,
        "dfx_us": dfx_us,
        "disagreeing_windows": [w["index"] for w in per_window if w["board"][0] != w["python"]],
    }
    if spikes_all:
        s = np.array(spikes_all, dtype=float)
        summary["spikes_mean"] = dict(zip(SNN_SPIKE_NAMES, s.mean(axis=0).tolist()))
    if expected_scores is not None:
        summary["score_mismatch_windows"] = sorted(score_mismatch_windows)
    return summary, per_window


def print_summary(model, s):
    print(f"\n== {model.upper()}  ({s['windows']} windows x {s['repeat']} runs)")
    print(f"Agreement with Python: {s['agreement']}/{s['windows']} ({s['agreement_pct']:.1f}%)")
    print(f"Accuracy vs label:     {s['correct']}/{s['windows']} ({s['accuracy_pct']:.1f}%)")
    if s["infer_us_mean"] is not None:
        print(f"Inference: {s['infer_us_mean']:.1f} +- {s['infer_us_std']:.1f} us "
              f"(min {s['infer_us_min']}, max {s['infer_us_max']})")
    if s["dfx_us"] is not None:
        print(f"DFX load:  {s['dfx_us']} us")
    if s["failed_runs"]:
        print(f"Failed runs: {s['failed_runs']}")
    if s["disagreeing_windows"]:
        print(f"Windows where board != Python: {s['disagreeing_windows']}")
    if "score_mismatch_windows" in s:
        print(f"Event-SNN fixed-point output mismatches: {len(s['score_mismatch_windows'])}")
    if "spikes_mean" in s:
        print("Spikes per window (mean): " + ", ".join(f"{k} {v:.0f}" for k, v in s["spikes_mean"].items()))
    print("Confusion matrix (rows=label, cols=board):")
    for row in s["confusion"]:
        print("  " + " ".join(f"{v:4d}" for v in row))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", required=True)
    p.add_argument("--baud", type=int, default=DEFAULT_BAUD)
    p.add_argument("--models", choices=["cnn", "snn", "both"], default="both")
    p.add_argument("--repeat", type=int, default=1, help="runs per window (for timing statistics)")
    p.add_argument("--json", help="also write all models' results to this file")
    p.add_argument("--filter", choices=["raw", "fir", "iir"],
                   help="filter of runs made before the training scripts had --filter (they used fir)")
    p.add_argument("--no-snn-spikes", action="store_true",
                   help="SNN IP built before the spike counters: read the logits only")
    p.add_argument("--paired", action="store_true",
                   help="require the same labelled input windows for both models")
    args = p.parse_args()
    if args.paired and args.models != "both":
        p.error("--paired requires --models both")

    models = ["cnn", "snn"] if args.models == "both" else [args.models]
    out = {}
    board = Board(args.port, args.baud)
    try:
        info = board.info()
        n_classes = info["n_classes"]
        window_size = info["n_samples"]
        vectors = {}
        if "cnn" in models:
            vectors["cnn"] = (load_vectors(VECTORS["cnn"], window_size, n_classes), None)
        if "snn" in models:
            vectors["snn"] = load_event_vectors(VECTORS["snn"], window_size, n_classes)
        if args.paired:
            def window_counts(rows):
                return Counter((label, window.tobytes()) for label, _, window in rows)

            if window_counts(vectors["cnn"][0]) != window_counts(vectors["snn"][0]):
                p.error("CNN and Event-SNN test windows differ. Train the CNN with snn/event_model/split.csv.")
        for model in models:
            rows, expected = vectors[model]
            name = "Event-SNN" if model == "snn" else "CNN"
            print(f"{name}: {len(rows)} windows, {n_classes} classes from {VECTORS[model]}")
            n_spikes = len(SNN_SPIKE_NAMES) if model == "snn" and not args.no_snn_spikes else 0
            summary, per_window = run_model(board, model, rows, n_classes, args.repeat, n_spikes, expected)
            print_summary(model, summary)
            out[model] = {"summary": summary, "windows": per_window}
            # One file per model in results/, next to the training and HLS numbers
            dest = results_file(model, args.filter)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(out[model], indent=2) + "\n")
            print(f"Saved {dest}")
    finally:
        board.close()

    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2) + "\n")
        print(f"\nSaved {args.json}")


if __name__ == "__main__":
    main()
