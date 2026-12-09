#!/usr/bin/env python3
"""Summarize live sessions logged by imu_live.py (results/live/*.jsonl).

    python pc/live_summary.py results/live/2026-12-10_101500.jsonl [more.jsonl ...]
    python pc/live_summary.py results/live/*.jsonl --json results/live/summary.json

Per model: predictions against the announced gesture (incl. incomplete and
unknown gestures), idle false detections and missed gestures. Timing: window
length, filter signal delay, copy into DDR, DFX load, inference and the
estimated end-to-end time from the last window sample to the result at the PC
(resolution about 20 ms, see imu_live.py). Also samples lost and the
prediction rate. Captures without an announced gesture ("none") are counted
for timing only.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "filters"))
from filter_model import load as load_design  # noqa: E402

CLASSES = ["circle", "square", "stroke", "triangle", "idle"]
ROWS = CLASSES + ["incomplete", "unknown"]


def stats(values):
    """mean, std, min, max and count of the values that exist."""
    v = [x for x in values if x is not None]
    if not v:
        return None
    return {"n": len(v), "mean": statistics.mean(v), "std": statistics.stdev(v) if len(v) > 1 else 0.0,
            "min": min(v), "max": max(v)}


def filter_delay_ms(kind, fs):
    """Signal delay of the deployed filter in the gesture band (design values, filters.json)."""
    if kind in (None, "none", "raw"):
        return 0.0
    delays = load_design()[kind]["quantized"]["group_delay_samples"]
    return statistics.mean(delays.values()) / fs * 1000


def load(paths):
    records = []
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    if not records:
        raise SystemExit("No captures in the given logs.")
    return records


def summarize(records):
    out = {"captures": len(records), "errors": Counter(r["error"] for r in records if r["phase"] == "error"),
           "filters": Counter(r["filter"] for r in records), "sources": Counter(r["source"] for r in records)}
    ok = [r for r in records if r["phase"] == "done"]

    # Samples: window length from the board timestamps gives the sustained sample rate
    rates = [(r["window_samples"] - 1) / (r["window_ms"] / 1000) for r in ok if r.get("window_ms")]
    fs = statistics.mean(rates) if rates else 98.94
    out["sample_rate_hz"] = stats(rates)
    lost = [r["lost_total"] for r in records]
    out["samples_lost_during_session"] = max(lost) - min(lost)

    # Prediction rate: finished captures per minute of session, and the shortest gap between two
    times = sorted(datetime.fromisoformat(r["time"]) for r in ok)
    span = (times[-1] - times[0]).total_seconds() if len(times) > 1 else 0
    gaps = [(b - a).total_seconds() for a, b in zip(times, times[1:])]
    out["predictions_per_minute"] = len(times) / (span / 60) if span else None
    out["shortest_gap_between_predictions_s"] = min(gaps) if gaps else None

    models = sorted({m for r in ok for m in r["results"]})
    out["models"] = {}
    for model in models:
        confusion = defaultdict(Counter)
        timing = defaultdict(list)
        for r in ok:
            res = r["results"].get(model)
            if res is None or res["status"] != 0:
                continue
            if r["expected"] != "none":
                confusion[r["expected"]][res["class_name"]] += 1
            timing["window_ms"].append(r.get("window_ms"))
            timing["prep_ms"].append(res["prep_us"] / 1000 if res.get("prep_us") is not None else None)
            timing["inference_ms"].append(res["infer_us"] / 1000)
            dfx = r["dfx_us"].get(model)
            timing["dfx_ms"].append(dfx / 1000 if dfx is not None else None)
            timing["end_to_end_ms"].append(res.get("end_to_end_ms"))
            timing["filter_delay_ms"].append(filter_delay_ms(r["filter"], fs))
            # PS wait + UART + PC overhead: end-to-end minus the parts the board measures
            if res.get("end_to_end_ms") is not None:
                timing["other_ms"].append(res["end_to_end_ms"] - (res["prep_us"] + res["infer_us"] + (dfx or 0)) / 1000)
        labelled = {row: dict(confusion[row]) for row in ROWS if confusion[row]}
        gestures = [g for g in CLASSES if g != "idle"]
        correct = sum(confusion[c][c] for c in CLASSES)
        known = sum(sum(confusion[c].values()) for c in CLASSES)
        out["models"][model] = {
            "confusion": labelled,
            "accuracy_on_known_classes": correct / known if known else None,
            "idle_false_detections": sum(n for p, n in confusion["idle"].items() if p != "idle"),
            "idle_captures": sum(confusion["idle"].values()),
            "gestures_missed_as_idle": sum(confusion[g]["idle"] for g in gestures),
            "gesture_captures": sum(sum(confusion[g].values()) for g in gestures),
            "incomplete": dict(confusion["incomplete"]), "unknown": dict(confusion["unknown"]),
            "timing": {k: stats(v) for k, v in timing.items()},
        }
    return out


def print_summary(s):
    print(f"{s['captures']} captures · filters {dict(s['filters'])} · sources {dict(s['sources'])}")
    if s["errors"]:
        print(f"errors: {dict(s['errors'])}")
    sr = s["sample_rate_hz"]
    if sr:
        print(f"sample rate {sr['mean']:.2f} Hz (n={sr['n']}) · samples lost during the session: "
              f"{s['samples_lost_during_session']}")
    if s["predictions_per_minute"]:
        print(f"{s['predictions_per_minute']:.1f} predictions per minute · shortest gap "
              f"{s['shortest_gap_between_predictions_s']:.1f} s")
    for model, m in s["models"].items():
        print(f"\n== {model.upper()}")
        if m["accuracy_on_known_classes"] is not None:
            print(f"accuracy on announced gestures and idle: {m['accuracy_on_known_classes']:.1%}")
            print(f"idle false detections: {m['idle_false_detections']} of {m['idle_captures']} idle captures · "
                  f"gestures missed as idle: {m['gestures_missed_as_idle']} of {m['gesture_captures']}")
        header = "expected \\ predicted"
        print(f"{header:>22} " + " ".join(f"{c[:8]:>8}" for c in CLASSES))
        for row, counts in m["confusion"].items():
            print(f"{row:>22} " + " ".join(f"{counts.get(c, 0):>8}" for c in CLASSES))
        print("timing (ms): mean ± std [min, max] (n)")
        for name, t in m["timing"].items():
            if t:
                print(f"  {name:>16}: {t['mean']:9.2f} ± {t['std']:7.2f} [{t['min']:.2f}, {t['max']:.2f}] ({t['n']})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("logs", nargs="+", type=Path)
    p.add_argument("--json", type=Path, help="also write the summary here")
    args = p.parse_args()
    summary = summarize(load(args.logs))
    print_summary(summary)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(summary, indent=2, default=dict) + "\n")
        print(f"\nSaved {args.json}")


if __name__ == "__main__":
    main()
