"""Train the event SNN on the baseline split and export the HLS reference."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from snntorch import surrogate
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data import (BUILD, CHANNELS, CLASSES, IDLE, baseline_settings, encode,
                  fingerprint, training_data)


WIDTHS = (2 * CHANNELS, 64, 32, len(CLASSES))
WEIGHT_SCALE = 128
DECAY_SCALE = 32768
LOSS_SCALE = 10.0


def predictions(scores):
    return np.where(scores.any(axis=1), scores.argmax(axis=1), IDLE)


class EventSNN(nn.Module):
    def __init__(self, beta):
        super().__init__()
        self.beta = beta
        self.layers = nn.ModuleList(nn.Linear(src, dst, bias=False) for src, dst in zip(WIDTHS, WIDTHS[1:]))
        self.fire = surrogate.fast_sigmoid(slope=10)
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.weight, gain=2.5)

    def forward(self, encoded):
        # With zero bias and immediate reset, zero-input steps cannot fire.
        # Dense float training unrolls the equivalent per-step decay to let the
        # surrogate gradient flow even on steps that the hardware will skip.
        membrane = [encoded.new_zeros((len(encoded), width)) for width in WIDTHS[1:]]
        counts = torch.zeros_like(membrane[-1])
        first_current = self.layers[0](encoded)
        for current in first_current.unbind(dim=1):
            for layer in range(len(self.layers)):
                voltage = self.beta * membrane[layer] + current
                spikes = self.fire(voltage - 1.0)
                membrane[layer] = voltage * (1.0 - spikes.detach())
                if layer + 1 < len(self.layers):
                    current = self.layers[layer + 1](spikes)
            counts = counts + spikes
        return counts


def quantize(model):
    return [np.rint(layer.weight.detach().cpu().numpy() * WEIGHT_SCALE)
            .clip(-32768, 32767).astype(np.int16) for layer in model.layers]


def fixed_point(encoded, weights, decay):
    """Integer reference for the HLS skip, leak, spike and count rules."""
    weights = [weight.astype(np.int64) for weight in weights]
    batch = len(encoded)
    membrane = [np.zeros((batch, width), dtype=np.int64) for width in WIDTHS[1:]]
    last = np.zeros((len(weights), batch), dtype=np.int32)
    scores = np.zeros_like(membrane[-1])
    counters = np.zeros((batch, 1 + len(weights)), dtype=np.int64)
    counters[:, 0] = encoded.sum(axis=(1, 2))
    active_steps = np.zeros_like(counters[:, 1:])
    for t in range(encoded.shape[1]):
        spikes = encoded[:, t]
        for layer, weight in enumerate(weights):
            active = np.flatnonzero(spikes.any(axis=1))
            if not len(active):
                break
            # Use fresh zero outputs for the inactive samples in the batch.
            current = spikes[active].astype(np.int64) @ weight.T
            leaked = (membrane[layer][active] * decay[t - last[layer, active], None] + DECAY_SCALE // 2) >> 15
            voltage = leaked + current
            fired = voltage > WEIGHT_SCALE
            membrane[layer][active] = np.where(fired, 0, voltage)
            last[layer, active] = t
            active_steps[active, layer] += 1
            counters[active, layer + 1] += fired.sum(axis=1)
            spikes = np.zeros_like(membrane[layer], dtype=bool)
            spikes[active] = fired
        else:
            scores += spikes
    return predictions(scores), np.column_stack((scores, counters)), active_steps


def array_declaration(c_type, name, array):
    dims = "".join(f"[{n}]" for n in array.shape)
    rows = array.reshape(-1, array.shape[-1])
    initializers = [", ".join(str(int(value)) for value in row) for row in rows]
    values = initializers[0] if array.ndim == 1 else "\n    " + ",\n    ".join("{" + row + "}" for row in initializers) + "\n"
    return f"static const {c_type} {name}{dims} = {{{values}}};\n"


def write_vectors(path, windows, labels, pred, counts):
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for window, label, predicted, values in zip(windows, labels, pred, counts):
            row = (label, predicted, *values, *window.ravel())
            out.write(" ".join(str(int(value)) for value in row) + "\n")


def summarize(labels, pred):
    confusion = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    np.add.at(confusion, (labels, pred), 1)
    return {
        "accuracy": float(np.mean(labels == pred)),
        "idle_to_gesture": int(np.count_nonzero((labels == IDLE) & (pred != IDLE))),
        "gesture_to_idle": int(np.count_nonzero((labels != IDLE) & (pred == IDLE))),
        "confusion": confusion.tolist(),
    }


def export(baseline, model, weights, decay, vectors, epoch, validation):
    encoded = encode(vectors.windows, baseline.thresholds)
    pred, scores, active = fixed_point(encoded, weights, decay)
    activity = encoded.any(axis=2).sum(axis=1)
    gesture = np.flatnonzero(vectors.labels != IDLE)
    quiet = int(np.flatnonzero(vectors.labels == IDLE)[0])
    sparse = int(gesture[activity[gesture].argmin()])
    dense = int(gesture[activity[gesture].argmax()])
    stress = np.full((1, baseline.window, CHANNELS), 30000, dtype=np.int16)
    stress[:, 1::2] = -30000
    timing_windows = np.concatenate((vectors.windows[[quiet, sparse, dense]], stress))
    timing_labels = np.append(vectors.labels[[quiet, sparse, dense]], -1)
    timing_pred, timing_scores, _ = fixed_point(encode(timing_windows, baseline.thresholds), weights, decay)
    report = {
        "window": baseline.window, "classes": CLASSES, "filter": "fir", "seed": baseline.seed,
        "beta": baseline.beta, "stride": baseline.stride, "encoder_thresholds": baseline.thresholds.tolist(),
        "selected_epoch": epoch, "validation_accuracy_fixed_point": validation,
        "loss_count_divisor": LOSS_SCALE, "n_test_windows": len(vectors.labels),
        "test_fingerprint": fingerprint(vectors), "test_fixed_point": summarize(vectors.labels, pred),
        "active_steps_mean_by_layer": {name: active[vectors.labels == label].mean(axis=0).tolist()
                                       for label, name in enumerate(CLASSES)},
    }
    with TemporaryDirectory(prefix="export-", dir=BUILD) as temp:
        staging = Path(temp)
        header = '#pragma once\n#include <cstdint>\n\n'
        header += f"constexpr int WINDOW = {baseline.window};\n"
        header += f"constexpr int WEIGHT_SCALE = {WEIGHT_SCALE};\n"
        header += array_declaration("int16_t", "ENC_THRESHOLDS", baseline.thresholds)
        header += array_declaration("uint16_t", "DECAY_Q15", decay)
        for index, weight in enumerate(weights, 1):
            header += array_declaration("int16_t", f"FC{index}_W", weight)
        (staging / "event_weights.h").write_text(header, encoding="ascii")
        write_vectors(staging / "golden_vectors.txt", vectors.windows, vectors.labels, pred, scores)
        write_vectors(staging / "timing_vectors.txt", timing_windows, timing_labels, timing_pred, timing_scores)
        torch.save(model.state_dict(), staging / "event_model.pt")
        (staging / "training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        for path in staging.iterdir():
            path.replace(BUILD / path.name)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, help="directory of class folders (default: data.zip from Git)")
    parser.add_argument("--epochs", type=int, help="override the baseline training budget for a smoke test")
    args = parser.parse_args()
    baseline = baseline_settings()
    epochs = baseline.epochs if args.epochs is None else args.epochs
    if epochs < 1:
        parser.error("--epochs must be positive")

    BUILD.mkdir(exist_ok=True)
    (x_train, y_train), (x_val, y_val), vectors = training_data(baseline, args.data_root)
    print(f"FIR {baseline.window}x{CHANNELS}: {len(y_train)} train, {len(y_val)} validation, {len(vectors.labels)} test")
    print(f"Exact replay inputs verified: {fingerprint(vectors)}")
    torch.manual_seed(baseline.seed)
    torch.set_num_threads(1)
    model = EventSNN(baseline.beta)
    train = TensorDataset(torch.from_numpy(encode(x_train, baseline.thresholds)).float(), torch.from_numpy(y_train))
    loader = DataLoader(train, batch_size=baseline.batch_size, shuffle=True)
    val = encode(x_val, baseline.thresholds)
    decay = np.floor(baseline.beta ** np.arange(baseline.window) * DECAY_SCALE + 0.5).astype(np.int64)
    optimizer = torch.optim.Adam(model.parameters(), lr=baseline.lr)
    loss_fn = nn.CrossEntropyLoss()
    best_accuracy = -1.0
    for epoch in range(1, epochs + 1):
        for batch, labels in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(batch) / LOSS_SCALE, labels)
            loss.backward()
            optimizer.step()
        weights = quantize(model)
        pred, _, _ = fixed_point(val, weights, decay)
        accuracy = float(np.mean(pred == y_val))
        print(f"Epoch {epoch:3d}/{epochs}: fixed-point validation accuracy {accuracy:.1%}", flush=True)
        if accuracy > best_accuracy:
            best_accuracy, best_epoch = accuracy, epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    report = export(baseline, model, quantize(model), decay, vectors, best_epoch, best_accuracy)
    print(f"Test accuracy {report['test_fixed_point']['accuracy']:.1%} at epoch {best_epoch}")
    print(f"Wrote event weights, golden vectors, timing vectors and report to {BUILD}")


if __name__ == "__main__":
    main()
