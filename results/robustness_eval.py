"""Robustness test of the shipped CNN and Event-SNN on the takes left out of final.csv.

The left-out gesture takes (docs/dataset_final.md, "Takes not in the split"):
  001-050  finger on top of the sensor instead of wire-pull (other execution)
  051-060  wire-pull, sensor turned about 38 degrees during the shape (orientation)
  061-080  wire-pull with turning and other start corners (orientation + execution)

The final.csv test split is evaluated as well, as a reference and as a check that
the models and data load correctly: it must give the board's results (CNN 99.6 %,
SNN 91.7 % for IIR), because Python and board agree on all 700 test windows.

Models: cnn/trained_model (Keras, float) and snn/event_model (integer model,
bit-exact with the HLS IP). Windows of 250 samples, stride 10, as in the test set.

    py results/robustness_eval.py --data-root data/imu_v2
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "filters"))
sys.path.insert(0, str(REPO / "snn"))
from take_loader import IDLE_CLASSES, load_class_takes  # noqa: E402
from split_manifest import read_split_manifest  # noqa: E402
from export_event_model import fixed_point  # noqa: E402  (integer SNN, same rules as the IP)

CLASSES = list(IDLE_CLASSES)          # circle, square, stroke, triangle, idle
IDLE = CLASSES.index("idle")
WINDOW, STRIDE = 250, 10
GESTURES = CLASSES[:IDLE]

# Left-out take numbers per robustness condition (same numbers for every gesture)
CONDITIONS = {
    "finger technique (001-050)": range(1, 51),
    "turned ~38 deg (051-060)": range(51, 61),
    "turned + other start corners (061-080)": range(61, 81),
}


def run_info(folder):
    """key=value lines of run_info.txt -> dict."""
    lines = (folder / "run_info.txt").read_text().splitlines()
    return dict(line.split("=", 1) for line in lines if "=" in line)


def c_array(header, name, dtype):
    """Numbers of the C array `name` in event_weights.h, with its declared shape."""
    m = re.search(rf"{name}((?:\[\d+\])+)\s*=\s*\{{(.*?)\}};", header, re.S)
    if not m:
        raise ValueError(f"{name} not found in event_weights.h")
    shape = [int(n) for n in re.findall(r"\d+", m.group(1))]
    values = [int(v) for v in re.findall(r"-?\d+", m.group(2))]
    return np.array(values, dtype=dtype).reshape(shape)


def windows_of(takes):
    """250-sample windows every STRIDE samples of each (data, label) take."""
    xs, ys = [], []
    for data, label in takes:
        for start in range(0, len(data) - WINDOW + 1, STRIDE):
            xs.append(data[start:start + WINDOW])
            ys.append(label)
    return np.asarray(xs), np.asarray(ys, dtype=np.int64)


def load_condition_takes(takes_by_class, numbers):
    """Gesture takes whose number (e.g. circle_053.csv -> 53) is in `numbers`."""
    out = []
    for label, cname in enumerate(GESTURES):
        for take in takes_by_class[cname]:
            if int(re.search(r"_(\d+)\.csv$", take["name"]).group(1)) in numbers:
                out.append((take["data"], label))
    return out


def summarize(labels, predicted):
    """Accuracy, confusion (rows true, columns predicted) and share taken as idle."""
    cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    np.add.at(cm, (labels, predicted), 1)
    gestures = labels != IDLE
    return {
        "windows": int(len(labels)),
        "accuracy": float(np.mean(predicted == labels)),
        "gestures_taken_as_idle": float(np.mean(predicted[gestures] == IDLE)) if gestures.any() else None,
        "confusion": cm.tolist(),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", type=Path, required=True, help="imu_v2 folder of data_final.zip")
    ap.add_argument("--split-manifest", type=Path, default=REPO / "snn" / "event_model" / "split.csv",
                    help="final.csv split (default: the copy in snn/event_model)")
    ap.add_argument("--out", type=Path, default=None,
                    help="JSON output (default: results/robustness/robustness_<filter>.json)")
    args = ap.parse_args()

    cnn_dir, snn_dir = REPO / "cnn" / "trained_model", REPO / "snn" / "event_model"
    cnn_info, snn_info = run_info(cnn_dir), run_info(snn_dir)
    kind = cnn_info["filter"]
    if snn_info["filter"] != kind:
        raise SystemExit(f"model folders use different filters: CNN {kind}, SNN {snn_info['filter']}")

    # ---- models ----
    import tensorflow as tf
    cnn = tf.keras.models.load_model(cnn_dir / "models" / "dwpw_cnn.keras", compile=False)
    norm = json.loads((cnn_dir / "reports" / "normalization.json").read_text())
    mean, std = np.array(norm["mean"], np.float32), np.array(norm["std"], np.float32)

    header = (snn_dir / "event_weights.h").read_text()
    thresholds = c_array(header, "ENC_THRESHOLDS", np.int32)
    decay = c_array(header, "DECAY_Q15", np.int64)
    weights = [c_array(header, f"FC{i}_W", np.int16) for i in (1, 2, 3)]

    def predict(x):
        """-> (CNN predictions, SNN predictions) for int windows [n][250][6]."""
        p_cnn = np.argmax(cnn.predict((x.astype(np.float32) - mean) / std, verbose=0), axis=1)
        p_snn, _ = fixed_point(x.astype(np.int16), thresholds, weights, decay)
        return p_cnn, p_snn

    # ---- data: every take of every class, filtered with the models' filter ----
    print(f"Loading {args.data_root} with filter {kind} ...")
    takes_by_class = {c: load_class_takes(args.data_root, c, kind) for c in CLASSES}
    in_split = {t for ids in read_split_manifest(args.split_manifest, CLASSES).values() for t in ids}
    test_ids = set(read_split_manifest(args.split_manifest, CLASSES)["test"])

    sets = {"final.csv test (reference)": [
        (t["data"], label) for label, c in enumerate(CLASSES)
        for t in takes_by_class[c] if f"{c}/{t['name']}" in test_ids]}
    for cond, numbers in CONDITIONS.items():
        takes = load_condition_takes(takes_by_class, numbers)
        sets[cond] = takes
    # The robustness takes must not be in the split the models were trained on
    for label, c in enumerate(GESTURES):
        for t in takes_by_class[c]:
            n = int(re.search(r"_(\d+)\.csv$", t["name"]).group(1))
            if n <= 80 and f"{c}/{t['name']}" in in_split:
                raise SystemExit(f"{c}/{t['name']} is in the split; it cannot be a robustness take")

    # ---- evaluate ----
    results = {"filter": kind, "cnn_seed": cnn_info.get("seed"), "snn_seed": snn_info.get("seed"),
               "classes": CLASSES, "sets": {}}
    print(f"\n{'Set':42s} {'takes':>5s} {'windows':>7s} {'CNN':>7s} {'SNN':>7s}  as idle (CNN/SNN)")
    for name, takes in sets.items():
        x, y = windows_of(takes)
        p_cnn, p_snn = predict(x)
        r = {"takes": len(takes), "cnn": summarize(y, p_cnn), "snn": summarize(y, p_snn)}
        results["sets"][name] = r
        idle = "/".join(f"{r[m]['gestures_taken_as_idle']:.0%}" for m in ("cnn", "snn"))
        print(f"{name:42s} {len(takes):5d} {len(y):7d} {r['cnn']['accuracy']:7.1%} "
              f"{r['snn']['accuracy']:7.1%}  {idle}")

    out = args.out or REPO / "results" / "robustness" / f"robustness_{kind}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
