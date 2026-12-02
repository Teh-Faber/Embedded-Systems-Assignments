"""Replay identical FIR windows on each local build and compare per-class timings."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from data import (BASE_VECTORS, BUILD, CLASSES, GOLDEN_VECTORS, IDLE, REPO,
                  SPIKE_COUNTS, baseline_settings, fingerprint, read_vectors)


def timings(values):
    return {"median_us": float(np.median(values)), "p95_us": float(np.percentile(values, 95)),
            "max_us": int(values.max())}


def summarize(labels, predicted, inference_us):
    matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    np.add.at(matrix, (labels, predicted), 1)
    groups = {name: labels == i for i, name in enumerate(CLASSES)}
    groups["gestures"] = labels != IDLE
    groups["all"] = np.ones_like(labels, dtype=bool)
    return {
        "accuracy": float(np.mean(labels == predicted)),
        "gesture_to_idle": int(np.count_nonzero((labels != IDLE) & (predicted == IDLE))),
        "idle_to_gesture": int(np.count_nonzero((labels == IDLE) & (predicted != IDLE))),
        "confusion": matrix.tolist(),
        "timings": {name: timings(inference_us[mask]) for name, mask in groups.items() if mask.any()},
    }


def print_summary(name, summary):
    print(f"\n{name}: accuracy {summary['accuracy']:.1%}, "
          f"gesture -> idle {summary['gesture_to_idle']}, idle -> gesture {summary['idle_to_gesture']}")
    for group in ("idle", "gestures", "all"):
        t = summary["timings"][group]
        print(f"  {group:8s} median {t['median_us']:8.1f} us   p95 {t['p95_us']:8.1f} us   max {t['max_us']} us")


def replay(args):
    if args.repeat < 1:
        raise ValueError("--repeat must be positive.")
    sys.path.insert(0, str(REPO / "pc"))
    from imu_tool import Board, MODEL_MASKS

    window = baseline_settings().window
    n_classes = len(CLASSES)
    n_outputs = n_classes + SPIKE_COUNTS
    base = read_vectors(BASE_VECTORS, window, n_classes)
    vectors = base
    if args.variant == "event":
        vectors = read_vectors(GOLDEN_VECTORS, window, n_outputs)
        if fingerprint(vectors) != fingerprint(base):
            raise ValueError("Event vectors do not match the baseline inputs. Run train_event.py again.")

    board = Board(args.port)
    predictions, latency, dfx_times = [], [], []
    try:
        info = board.info()
        if (info["n_samples"], info["n_classes"], info["filter"], info["sw1"]) != (window, n_classes, "fir", 0):
            raise ValueError(f"Expected FIR, {window} samples, {n_classes} classes and SW1 low. Board reports {info}")
        for index, samples in enumerate(vectors.windows):
            trials, inference_us = [], []
            for _ in range(args.repeat):
                results, dfx = board.infer(samples, MODEL_MASKS["snn"], n_outputs)
                result = results["snn"]
                predicted = result["class_id"]
                if result["status"] or not 0 <= predicted < n_classes or len(result["scores"]) != n_outputs:
                    raise ValueError(f"Invalid inference result for window {index}: {result}")
                if "snn" in dfx:
                    dfx_times.append(dfx["snn"])
                if args.variant == "event" and (predicted != vectors.predictions[index]
                        or not np.array_equal(result["scores"], vectors.scores[index])):
                    raise ValueError(f"Window {index}: board differs from the event reference. Check the programmed build.")
                trials.append(predicted)
                inference_us.append(result["infer_us"])
            if len(set(trials)) != 1:
                raise ValueError(f"Window {index}: class changed across repetitions: {trials}")
            predictions.append(trials[0])
            latency.append(inference_us)
            print(f"\r{args.variant}: {index + 1}/{len(vectors.labels)} windows", end="", flush=True)
    finally:
        board.close()
    print()

    predictions = np.asarray(predictions)
    report = {"variant": args.variant, "window": window, "classes": CLASSES, "filter": "fir",
              "repeat": args.repeat, "test_fingerprint": fingerprint(vectors), "dfx_us": dfx_times,
              "labels": vectors.labels.tolist(), "predicted": predictions.tolist(), "infer_us": latency,
              "reference_agreement": float(np.mean(predictions == vectors.predictions)),
              "summary": summarize(vectors.labels, predictions, np.asarray(latency))}
    path = args.out or BUILD / f"{args.variant}_replay.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print_summary(args.variant, report["summary"])
    print(f"Reference agreement: {report['reference_agreement']:.1%}")
    print(f"DFX load times, measured separately: {dfx_times or 'already loaded'}")
    print(f"Saved {path}")


def compare(base_path, event_path):
    base = json.loads(base_path.read_text(encoding="utf-8"))
    event = json.loads(event_path.read_text(encoding="utf-8"))
    if (base["variant"], event["variant"]) != ("base", "event"):
        raise ValueError("Pass the base replay report first and the event report second.")
    keys = ("test_fingerprint", "repeat", "filter", "window", "classes")
    if any(base[key] != event[key] for key in keys):
        raise ValueError("Repeat the measurements with the same inputs, class order, filter and repeat count.")
    print_summary("base", base["summary"])
    print_summary("event", event["summary"])
    print("\nMedian speedup (base / event)")
    for group in ("idle", "gestures", "all"):
        before = base["summary"]["timings"][group]["median_us"]
        after = event["summary"]["timings"][group]["median_us"]
        if after > 0:
            print(f"  {group:8s} {before / after:.2f}x")
    print(f"DFX load only, base {base['dfx_us']} us, event {event['dfx_us']} us")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    run = subcommands.add_parser("run", help="measure the build currently programmed on the board")
    run.add_argument("--port", required=True)
    run.add_argument("--variant", choices=("base", "event"), required=True)
    run.add_argument("--repeat", type=int, default=5)
    run.add_argument("--out", type=Path)
    review = subcommands.add_parser("compare", help="compare two saved reports")
    review.add_argument("base", type=Path)
    review.add_argument("event", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "run":
            replay(args)
        else:
            compare(args.base, args.event)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
