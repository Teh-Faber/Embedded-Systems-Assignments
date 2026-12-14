"""Drawing-speed robustness of the shipped CNN and Event-SNN (synthetic).

Each final.csv test take is resampled in time from its RAW samples (factor > 1 =
drawn slower, < 1 = faster), then filtered with the bit-exact filter model of the
models' filter, and windowed like the test set (250 samples, stride 10). This is
a synthetic test: the motion is replayed at another speed, not recorded again.

    py results/speed_eval.py --data-root data/imu_v2
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "results"))
import robustness_eval as rb  # noqa: E402  (models, windowing, summaries)
import filter_model as fm  # noqa: E402  (on the path through robustness_eval)

FACTORS = [0.67, 0.8, 1.0, 1.25, 1.5]   # duration factor: 0.67 = 1.5x faster, 1.5 = 1.5x slower
WARMUP = 200                            # samples of the resting first sample before filtering
OFFSETS = range(0, 41, 10)              # same 5 window starts per take as the normal test set


def stretch(raw, factor):
    """Resample a raw take in time (linear interpolation, rounded like sensor data).
    A take shorter than the last window end is padded with its last (resting) sample."""
    n = int(round(len(raw) * factor))
    t = np.linspace(0, len(raw) - 1, n)
    y = np.stack([np.interp(t, np.arange(len(raw)), raw[:, c]) for c in range(raw.shape[1])], axis=1)
    need = rb.WINDOW + OFFSETS[-1]
    if n < need:
        y = np.vstack([y, np.repeat(y[-1:], need - n, axis=0)])
    return np.round(y).astype(np.int64)


def filtered(raw, kind, design):
    """Filter with a warm-up of the first (resting) sample, so the filter starts settled."""
    x = np.vstack([np.repeat(raw[:1], WARMUP, axis=0), raw])
    return np.asarray(fm.apply(kind, x, design), dtype=np.int64)[WARMUP:]


def windows(takes):
    """Windows at the same offsets for every speed, so only the speed changes."""
    xs = [data[o:o + rb.WINDOW] for data, _ in takes for o in OFFSETS]
    ys = [label for _, label in takes for _ in OFFSETS]
    return np.asarray(xs), np.asarray(ys, dtype=np.int64)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", type=Path, required=True, help="imu_v2 folder of data_final.zip")
    ap.add_argument("--split-manifest", type=Path, default=REPO / "snn" / "event_model" / "split.csv")
    ap.add_argument("--out", type=Path, default=None,
                    help="JSON output (default: results/robustness/speed_<filter>.json)")
    args = ap.parse_args()

    cnn_dir, snn_dir = REPO / "cnn" / "trained_model", REPO / "snn" / "event_model"
    kind = rb.run_info(cnn_dir)["filter"]
    if rb.run_info(snn_dir)["filter"] != kind:
        raise SystemExit("model folders use different filters")

    # ---- models (same as robustness_eval.py) ----
    import tensorflow as tf
    cnn = tf.keras.models.load_model(cnn_dir / "models" / "dwpw_cnn.keras", compile=False)
    norm = json.loads((cnn_dir / "reports" / "normalization.json").read_text())
    mean, std = np.array(norm["mean"], np.float32), np.array(norm["std"], np.float32)
    header = (snn_dir / "event_weights.h").read_text()
    thresholds = rb.c_array(header, "ENC_THRESHOLDS", np.int32)
    decay = rb.c_array(header, "DECAY_Q15", np.int64)
    weights = [rb.c_array(header, f"FC{i}_W", np.int16) for i in (1, 2, 3)]

    # ---- raw test takes ----
    test_ids = set(rb.read_split_manifest(args.split_manifest, rb.CLASSES)["test"])
    takes = [(t["data"], label) for label, c in enumerate(rb.CLASSES)
             for t in rb.load_class_takes(args.data_root, c, "raw") if f"{c}/{t['name']}" in test_ids]
    design = fm.load()

    results = {"filter": kind, "classes": rb.CLASSES, "factors": {}}
    print(f"{'duration factor':>16s} {'windows':>7s} {'CNN':>7s} {'SNN':>7s}  gestures as idle (CNN/SNN)")
    for f in FACTORS:
        x, y = windows([(filtered(stretch(raw, f), kind, design), lab) for raw, lab in takes])
        p_cnn = np.argmax(cnn.predict((x.astype(np.float32) - mean) / std, verbose=0), axis=1)
        p_snn, _ = rb.fixed_point(x.astype(np.int16), thresholds, weights, decay)
        r = {"cnn": rb.summarize(y, p_cnn), "snn": rb.summarize(y, p_snn)}
        results["factors"][str(f)] = r
        print(f"{f:16.2f} {len(y):7d} {r['cnn']['accuracy']:7.1%} {r['snn']['accuracy']:7.1%}  "
              f"{r['cnn']['gestures_taken_as_idle']:.0%}/{r['snn']['gestures_taken_as_idle']:.0%}")

    out = args.out or REPO / "results" / "robustness" / f"speed_{kind}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
