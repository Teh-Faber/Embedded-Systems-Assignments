"""Read the baseline's FIR splits and replay vectors without changing the repo."""

import ast
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BUILD = HERE / "build"
BASE_MODEL = REPO / "snn" / "snn_mlp_model"
BASE_VECTORS = BASE_MODEL / "reports" / "test_vectors.txt"
GOLDEN_VECTORS = BUILD / "golden_vectors.txt"
CLASSES = ("circle", "square", "stroke", "triangle", "idle")
IDLE = CLASSES.index("idle")
CHANNELS = 6
SPIKE_COUNTS = 4


@dataclass(frozen=True)
class Baseline:
    window: int
    stride: int
    beta: float
    thresholds: np.ndarray
    seed: int
    batch_size: int
    epochs: int
    lr: float


@dataclass(frozen=True)
class Vectors:
    windows: np.ndarray
    labels: np.ndarray
    predictions: np.ndarray
    scores: np.ndarray


def baseline_settings():
    settings = dict(line.split("=", 1) for line in (BASE_MODEL / "run_info.txt").read_text(encoding="utf-8").splitlines()
                    if "=" in line)
    header = (BASE_MODEL / "models" / "fpga_export" / "fpga_weights.h").read_text(encoding="utf-8")
    n_samples = json.loads((REPO / "filters" / "filters.json").read_text(encoding="utf-8"))["n_samples"]
    sizes = dict(re.findall(r"^#define (WINDOW|T_STEPS|NUM_CLASSES)\s+(\d+)", header, re.M))
    if (settings["filter"] != "fir" or tuple(ast.literal_eval(settings["classes"])) != CLASSES
            or int(sizes["NUM_CLASSES"]) != len(CLASSES)
            or int(sizes["WINDOW"]) != n_samples or int(sizes["T_STEPS"]) != n_samples
            or not 1 <= n_samples <= 512):
        raise ValueError("Expected the FIR baseline with Idle and consistent window sizes.")
    match = re.fullmatch(r"(\d+) stride=(\d+)", settings["window"])
    if match is None or int(match[1]) != n_samples or int(match[2]) < 1:
        raise ValueError("Baseline run_info.txt has an incompatible window or stride.")
    if settings["augment"].split()[0] != "False":
        raise ValueError("This comparison uses the unaugmented baseline split and stride.")
    threshold_text = re.search(r"\benc_th\[6\]\s*=\s*\{([^}]+)\}", header)
    if threshold_text is None:
        raise ValueError("Cannot find the baseline encoder thresholds in fpga_weights.h.")
    thresholds = np.array([int(value) for value in threshold_text[1].split(",") if value.strip()], dtype=np.int32)
    if thresholds.shape != (CHANNELS,) or np.any((thresholds < 1) | (thresholds > 32767)):
        raise ValueError("Expected six positive int16 encoder thresholds.")
    beta = float(settings["beta"])
    if not 0 <= beta <= 1:
        raise ValueError("Beta must be in [0, 1] for event-based decay.")
    return Baseline(n_samples, int(match[2]), beta, thresholds, int(settings["seed"]),
                    int(settings["batch_size"]), int(settings["epochs"]), float(settings["lr"]))


def read_vectors(path, window, score_count):
    windows, labels, predictions, scores = [], [], [], []
    sample_start = 2 + score_count
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) != sample_start + window * CHANNELS:
            raise ValueError(f"{path}:{line_number}: expected {window}x{CHANNELS} samples and {score_count} scores")
        label, prediction = map(int, fields[:2])
        if not 0 <= label < len(CLASSES) or not 0 <= prediction < len(CLASSES):
            raise ValueError(f"{path}:{line_number}: invalid class ID")
        windows.append([int(value) for value in fields[sample_start:]])
        labels.append(label)
        predictions.append(prediction)
        scores.append([float(value) for value in fields[2:sample_start]])
    if not windows:
        raise ValueError(f"{path}: no test vectors")
    return Vectors(np.array(windows, dtype=np.int16).reshape(-1, window, CHANNELS),
                   np.array(labels, dtype=np.int64), np.array(predictions, dtype=np.int64), np.array(scores))


def fingerprint(vectors):
    digest = hashlib.sha256()
    digest.update(np.asarray(vectors.windows.shape, dtype="<i4").tobytes())
    digest.update(vectors.labels.astype("<i4").tobytes())
    digest.update(vectors.windows.astype("<i2").tobytes())
    return digest.hexdigest()


def encode(windows, thresholds):
    """The baseline's one increment/decrement per channel per sample."""
    reference = windows[:, 0].astype(np.int32)
    spikes = np.empty((*windows.shape[:2], 2 * CHANNELS), dtype=bool)
    for t in range(windows.shape[1]):
        delta = windows[:, t].astype(np.int32) - reference
        on, off = delta >= thresholds, delta <= -thresholds
        spikes[:, t, :CHANNELS], spikes[:, t, CHANNELS:] = on, off
        reference += (on.astype(np.int32) - off.astype(np.int32)) * thresholds
    return spikes


def load_splits(root, baseline):
    # Apply the same FIR history as the baseline, starting from each run stream.
    sys.path.insert(0, str(REPO / "filters"))
    from take_loader import load_class_takes

    split = json.loads((BASE_MODEL / "reports" / "split.json").read_text(encoding="utf-8"))
    take_ids = [take for name in ("train", "val", "test") for take in split[name]]
    if len(set(take_ids)) != len(take_ids):
        raise ValueError("Baseline split contains duplicate takes.")
    takes = {}
    for label, name in enumerate(CLASSES):
        for take in load_class_takes(root, name, "fir"):
            takes[f"{name}/{take['name']}"] = (take["data"], label)
    missing = sorted(set(take_ids) - takes.keys())
    if missing:
        raise ValueError(f"Missing recorded takes in {root}: {', '.join(missing)}")
    windows = {}
    for name in ("train", "val", "test"):
        samples, labels = [], []
        for take in split[name]:
            values, label = takes[take]
            if len(values) < baseline.window:
                raise ValueError(f"{take} has fewer than {baseline.window} samples.")
            for start in range(0, len(values) - baseline.window + 1, baseline.stride):
                samples.append(values[start:start + baseline.window])
                labels.append(label)
        windows[name] = (np.array(samples, dtype=np.int16), np.array(labels, dtype=np.int64))
    return windows


def training_data(baseline, root):
    if root is None:
        with TemporaryDirectory(prefix="recordings-", dir=BUILD) as temp:
            with ZipFile(REPO / "data.zip") as archive:
                archive.extractall(temp)
            splits = load_splits(Path(temp) / "data" / "imu", baseline)
    else:
        splits = load_splits(root, baseline)
    vectors = read_vectors(BASE_VECTORS, baseline.window, len(CLASSES))
    samples, labels = splits["test"]
    reconstructed = Counter((int(label), window.tobytes()) for label, window in zip(labels, samples))
    exported = Counter((int(label), window.tobytes()) for label, window in zip(vectors.labels, vectors.windows))
    if reconstructed != exported:
        raise ValueError("Recreated test windows differ from the baseline export. Check the dataset and FIR parameters.")
    return splits["train"], splits["val"], vectors
