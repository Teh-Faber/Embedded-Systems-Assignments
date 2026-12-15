"""Shipped CNN and Event-SNN on the third person's recordings (data_test.zip), raw and with the gravity offset removed.

The third person recorded on a second board and IMU (14 Dec): 10 takes per gesture
and 30 idle takes, recorded with the IIR filter. All 70 takes are evaluated with
250-sample windows at stride 10, as the test set (5 windows per take, 350 in total).

Offset correction: the mean raw acceleration of all dataset takes minus that of all
third-person takes (one constant per axis, no labels used) is added to the
acceleration channels after filtering (both filters have a DC gain of about 1).

Models: cnn/trained_model* (Keras, float, not the board's Q8.8) and
snn/event_model* (integer model, bit-exact with the HLS IP), for IIR and FIR.
Loading the takes also checks that the second board's IIR output is bit-exact
with filter_model.py (take_loader raises otherwise).

    py results/third_person_eval.py --data-root data/test/imu_v2 --dataset-root data/imu_v2
"""
import argparse
import json
from pathlib import Path

import numpy as np

# Helpers, models and data loading as in the robustness test (same folder)
from robustness_eval import (CLASSES, REPO, c_array, fixed_point, load_class_takes,
                             run_info, summarize, windows_of)

MODEL_SUFFIXES = ("", "_fir")          # cnn/trained_model, cnn/trained_model_fir, ...
ACC_COLS = (2, 3, 4)                   # raw_a_x, raw_a_y, raw_a_z in the take CSVs
G_PER_LSB = 0.122e-3


def take_files(root):
    """All take CSVs <root>/<class>/<class>_NNN.csv (not the runs/ streams)."""
    return sorted(f for c in CLASSES for f in (Path(root) / c).glob(f"{c}_*.csv"))


def raw_accel(path):
    return np.loadtxt(path, delimiter=",", skiprows=1, usecols=ACC_COLS)


def gravity_stats(files):
    """Median and 5-95 % range of the per-take mean a_y, in g."""
    ay = np.array([raw_accel(f)[:, 1].mean() for f in files]) * G_PER_LSB
    return {"takes": len(ay), "a_y_median_g": float(np.median(ay)),
            "a_y_p5_g": float(np.percentile(ay, 5)), "a_y_p95_g": float(np.percentile(ay, 95))}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", type=Path, required=True, help="imu_v2 folder of data_test.zip")
    ap.add_argument("--dataset-root", type=Path, required=True, help="imu_v2 folder of data_final.zip")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "robustness" / "third_person.json")
    args = ap.parse_args()

    # ---- offset: mean acceleration of all dataset takes minus all third-person takes ----
    dataset_files, test_files = take_files(args.dataset_root), take_files(args.data_root)
    mean_of = lambda files: np.concatenate([raw_accel(f) for f in files]).mean(axis=0)
    offset = mean_of(dataset_files) - mean_of(test_files)
    print(f"offset (LSB) x, y, z: {np.round(offset).astype(int).tolist()}")

    import tensorflow as tf
    results = {"classes": CLASSES, "offset_lsb": offset.tolist(),
               "gravity": {"dataset": gravity_stats(dataset_files), "third_person": gravity_stats(test_files)},
               "models": {}}

    for suffix in MODEL_SUFFIXES:
        cnn_dir, snn_dir = REPO / "cnn" / f"trained_model{suffix}", REPO / "snn" / f"event_model{suffix}"
        cnn_info, snn_info = run_info(cnn_dir), run_info(snn_dir)
        kind = cnn_info["filter"]
        if snn_info["filter"] != kind:
            raise SystemExit(f"{cnn_dir.name} and {snn_dir.name} use different filters")

        cnn = tf.keras.models.load_model(cnn_dir / "models" / "dwpw_cnn.keras", compile=False)
        norm = json.loads((cnn_dir / "reports" / "normalization.json").read_text())
        mean, std = np.array(norm["mean"], np.float32), np.array(norm["std"], np.float32)
        header = (snn_dir / "event_weights.h").read_text()
        thresholds = c_array(header, "ENC_THRESHOLDS", np.int32)
        decay = c_array(header, "DECAY_Q15", np.int64)
        weights = [c_array(header, f"FC{i}_W", np.int16) for i in (1, 2, 3)]

        # Takes filtered with this model folder's filter, in class order
        takes, names = [], []
        for label, c in enumerate(CLASSES):
            for t in load_class_takes(args.data_root, c, kind):
                takes.append((t["data"], label))
                names.append(f"{c}/{t['name']}")
        x, y = windows_of(takes)
        per_take = len(x) // len(takes)          # all takes have the same length
        window_take = [n for n in names for _ in range(per_take)]

        def predict(windows):
            p_cnn = np.argmax(cnn.predict((windows.astype(np.float32) - mean) / std, verbose=0), axis=1)
            p_snn, _ = fixed_point(windows.astype(np.int16), thresholds, weights, decay)
            return p_cnn, p_snn

        corrected = x.astype(np.float64)
        corrected[:, :, :3] += offset
        corrected = np.clip(np.round(corrected), -32768, 32767)

        r = {"cnn_seed": cnn_info.get("seed"), "snn_seed": snn_info.get("seed"),
             "takes": len(takes), "windows": int(len(y))}
        for setting, windows in (("raw", x), ("offset_removed", corrected)):
            p_cnn, p_snn = predict(windows)
            r[setting] = {"cnn": summarize(y, p_cnn), "snn": summarize(y, p_snn),
                          "per_window": [[n, int(t), int(a), int(b)]      # take, label, CNN, SNN
                                         for n, t, a, b in zip(window_take, y, p_cnn, p_snn)]}
            print(f"{kind:4s} {setting:15s} CNN {r[setting]['cnn']['accuracy']:6.1%}  "
                  f"SNN {r[setting]['snn']['accuracy']:6.1%}")
        results["models"][kind] = r

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
