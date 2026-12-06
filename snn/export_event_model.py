#!/usr/bin/env python3
"""Export a selected tune_pair.py Event-SNN checkpoint for the main HLS build.

The grouped split and dataset must reproduce the tuning fingerprint, and the
checkpoint must reproduce its saved fixed-point validation confusion matrix.
The export contains the HLS header, C-simulation fixtures and board replay data.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "filters"))
from filter_model import load as load_filter_design  # noqa: E402
from split_manifest import read_split_manifest  # noqa: E402
from take_loader import IDLE_CLASSES, KINDS, RAW, load_manifest_takes  # noqa: E402

CLASSES = IDLE_CLASSES
IDLE = CLASSES.index("idle")
CHANNELS = len(RAW)
WIDTHS = (2 * CHANNELS, 64, 32, len(CLASSES))
WEIGHT_SCALE = 128
DECAY_SCALE = 32768


def load_takes(data_root, manifest, filter_kind, window):
    split_ids = read_split_manifest(manifest, CLASSES)
    takes = load_manifest_takes(data_root, CLASSES, filter_kind, window, split_ids)
    digest = hashlib.sha256()
    for split, rows in takes.items():
        for samples, label, name in rows:
            if np.any((samples < -32768) | (samples > 32767)):
                raise ValueError(f"{name}: samples must fit int16")
            digest.update(f"{split}/{label}/{name}/{len(samples)}\n".encode("utf-8"))
            digest.update(np.asarray(samples, dtype="<i2").tobytes())
    return takes, digest.hexdigest()


def make_windows(takes, size, stride):
    data, labels = [], []
    for samples, label, _ in takes:
        for start in range(0, len(samples) - size + 1, stride):
            data.append(samples[start:start + size])
            labels.append(label)
    return np.asarray(data, dtype=np.int16), np.asarray(labels, dtype=np.int64)


def load_weights(checkpoint):
    import torch

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    names = [f"layers.{index}.weight" for index in range(len(WIDTHS) - 1)]
    if not isinstance(state, dict) or set(state) != set(names):
        raise ValueError(f"{checkpoint}: expected a bias-free Event-SNN state dict")
    weights = []
    for name, inputs, outputs in zip(names, WIDTHS, WIDTHS[1:]):
        tensor = state[name]
        if (not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point()
                or tensor.shape != (outputs, inputs)):
            raise ValueError(f"{name}: expected {outputs} by {inputs} floating-point weights")
        values = tensor.to(dtype=torch.float32).numpy()
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{name}: weights must be finite")
        weights.append(np.rint(values * WEIGHT_SCALE).clip(-32768, 32767).astype(np.int16))
    return weights


def encode(windows, thresholds):
    """Send-on-delta in the training encoder's ON then OFF order."""
    reference = windows[:, 0].astype(np.int32)
    spikes = np.empty((*windows.shape[:2], 2 * CHANNELS), dtype=bool)
    for t in range(windows.shape[1]):
        delta = windows[:, t].astype(np.int32) - reference
        on, off = delta >= thresholds, delta <= -thresholds
        spikes[:, t, :CHANNELS], spikes[:, t, CHANNELS:] = on, off
        reference += (on.astype(np.int32) - off.astype(np.int32)) * thresholds
    return spikes


def fixed_point(windows, thresholds, weights, decay):
    """Integer inference rules from experiments/snn_event/train_event.py."""
    encoded = encode(windows, thresholds)
    weights = [weight.astype(np.int64) for weight in weights]
    batch = len(encoded)
    membrane = [np.zeros((batch, width), dtype=np.int64) for width in WIDTHS[1:]]
    last = np.zeros((len(weights), batch), dtype=np.int32)
    scores = np.zeros_like(membrane[-1])
    counters = np.zeros((batch, 1 + len(weights)), dtype=np.int64)
    counters[:, 0] = encoded.sum(axis=(1, 2))
    for t in range(encoded.shape[1]):
        spikes = encoded[:, t]
        for layer, weight in enumerate(weights):
            active = np.flatnonzero(spikes.any(axis=1))
            if not len(active):
                break
            current = spikes[active].astype(np.int64) @ weight.T
            leaked = (membrane[layer][active] * decay[t - last[layer, active], None]
                      + DECAY_SCALE // 2) >> 15
            voltage = leaked + current
            fired = voltage > WEIGHT_SCALE
            membrane[layer][active] = np.where(fired, 0, voltage)
            last[layer, active] = t
            counters[active, layer + 1] += fired.sum(axis=1)
            spikes = np.zeros_like(membrane[layer], dtype=bool)
            spikes[active] = fired
        else:
            scores += spikes
    predicted = np.where(scores.any(axis=1), scores.argmax(axis=1), IDLE)
    return predicted, np.column_stack((scores, counters)).astype(np.int32)


def confusion(labels, predictions):
    matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    np.add.at(matrix, (labels, predictions), 1)
    return matrix


def declaration(c_type, name, array):
    dims = "".join(f"[{n}]" for n in array.shape)
    rows = [", ".join(str(int(v)) for v in row) for row in array.reshape(-1, array.shape[-1])]
    body = rows[0] if array.ndim == 1 else "\n    " + ",\n    ".join("{" + row + "}" for row in rows) + "\n"
    return f"static const {c_type} {name}{dims} = {{{body}}};\n"


def write_fixture(path, windows, labels, predictions, scores, thresholds, weights, decay):
    # Cover all classes, sparse/dense encoder activity and the zero-spike Idle path.
    input_counts = scores[:, len(CLASSES)]
    indices = sorted({int(np.flatnonzero(labels == label)[0]) for label in range(len(CLASSES))}
                     | {int(input_counts.argmin()), int(input_counts.argmax())})
    quiet = np.zeros((1, windows.shape[1], CHANNELS), dtype=np.int16)
    quiet_pred, quiet_scores = fixed_point(quiet, thresholds, weights, decay)
    with path.open("w", encoding="ascii", newline="\n") as out:
        for i in indices:
            row = (labels[i], predictions[i], *scores[i], *windows[i].ravel())
            out.write(" ".join(map(str, row)) + "\n")
        row = (IDLE, quiet_pred[0], *quiet_scores[0], *quiet[0].ravel())
        out.write(" ".join(map(str, row)) + "\n")


def export_model(sweep_dir, data_root, manifest, output):
    ranking = json.loads((sweep_dir / "ranking.json").read_text(encoding="utf-8-sig"))
    window, filter_kind, stride = ranking["window"], ranking["filter"], ranking["eval_stride"]
    if (ranking["split"] != "grouped manifest" or tuple(ranking["classes"]) != CLASSES
            or filter_kind not in KINDS or window != load_filter_design()["n_samples"] or stride < 1):
        raise ValueError("Expected grouped five-class tuning for the configured window and filter")

    selection = ranking["ranking"]["event"][0]
    trial = max(selection["runs"], key=lambda run: (
        run["validation"]["balanced_accuracy"], run["validation"]["gesture_accuracy"], -run["seed"]
    ))
    settings = selection["settings"]
    if trial["settings"] != settings:
        raise ValueError("The chosen run and ranking must carry the same hyperparameters")
    seed = trial["seed"]
    checkpoint = sweep_dir / f"event_01_s{seed}.pt"
    if trial["checkpoint"] != checkpoint.name:
        raise ValueError(f"Expected the winning checkpoint to be named {checkpoint.name}")

    takes, digest = load_takes(data_root, manifest, filter_kind, window)
    if digest != ranking["data_sha256"]:
        raise ValueError("The dataset and split do not match the tuning fingerprint")
    thresholds = np.asarray(trial["thresholds"], dtype=np.int32)
    if thresholds.shape != (CHANNELS,) or np.any((thresholds < 1) | (thresholds > 32767)):
        raise ValueError("Expected one positive int16 encoder threshold per channel")
    beta = float(settings["beta"])
    if not 0 <= beta <= 1:
        raise ValueError("Beta must be in [0, 1]")
    decay = np.floor(beta ** np.arange(window) * DECAY_SCALE + 0.5).astype(np.int64)
    weights = load_weights(checkpoint)

    val_x, val_y = make_windows(takes["val"], window, stride)
    val_pred, _ = fixed_point(val_x, thresholds, weights, decay)
    if confusion(val_y, val_pred).tolist() != trial["validation"]["confusion"]:
        raise ValueError("The checkpoint does not reproduce the saved fixed-point validation results")

    test_x, test_y = make_windows(takes["test"], window, stride)
    test_pred, test_scores = fixed_point(test_x, thresholds, weights, decay)
    test_cm = confusion(test_y, test_pred)
    config = f"snn_{filter_kind}_s{seed}_idle_event"
    report = {
        "model": "snn", "architecture": "event", "config": config,
        "filter": filter_kind, "window": window, "classes": CLASSES, "eval_stride": stride,
        "seed": seed, "best_epoch": trial["best_epoch"], "settings": settings,
        "encoder_thresholds": thresholds.tolist(), "data_sha256": digest,
        "checkpoint": checkpoint.name, "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "validation": trial["validation"],
        "n_test_windows": len(test_y), "reference_precision": "fixed_point",
        "test_accuracy": float(np.mean(test_y == test_pred)), "confusion": test_cm.tolist(),
    }
    header = f"""#pragma once
#include <cstdint>

// Generated by export_event_model.py
// {config}, epoch {trial["best_epoch"]}, dataset {digest}
constexpr int WINDOW = {window};
constexpr int WEIGHT_SCALE = {WEIGHT_SCALE};
"""
    header += declaration("int16_t", "ENC_THRESHOLDS", thresholds)
    header += declaration("uint16_t", "DECAY_Q15", decay)
    for index, weight in enumerate(weights, 1):
        header += declaration("int16_t", f"FC{index}_W", weight)

    if output.exists():
        raise FileExistsError(f"{output} already exists. Choose a new export directory.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="event-export-", dir=output.parent) as temp:
        stage = Path(temp) / "model"
        (stage / "reports").mkdir(parents=True)
        (stage / "event_weights.h").write_text(header, encoding="ascii", newline="\n")
        (stage / "reports" / "test_results.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (stage / "run_info.txt").write_text(
            f"config={config}\nmodel=snn\narchitecture=event\nfilter={filter_kind}\n"
            f"window={window} stride={stride}\nclasses={list(CLASSES)!r}\n"
            f"seed={seed}\ninclude_idle=True\naugment={settings['augmentation'] != 'off'}\n"
            f"data_sha256={digest}\n", encoding="utf-8", newline="\n")
        (stage / "split.csv").write_text(manifest.read_text(encoding="utf-8-sig"),
                                       encoding="utf-8", newline="\n")
        write_fixture(stage / "golden_vectors.txt", test_x, test_y, test_pred, test_scores,
                      thresholds, weights, decay)
        np.savez_compressed(stage / "replay.npz", windows=test_x, labels=test_y,
                            predictions=test_pred, scores=test_scores)
        stage.rename(output)
    print(f"{config}: verified validation. Exported {len(test_y)} test windows to {output}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep-dir", type=Path, required=True, help="directory with final ranking.json and checkpoints")
    parser.add_argument("--data-root", type=Path, default=REPO / "data" / "imu_v2")
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory for the model package")
    args = parser.parse_args()
    export_model(args.sweep_dir, args.data_root, args.split_manifest, args.output_dir)


if __name__ == "__main__":
    main()
