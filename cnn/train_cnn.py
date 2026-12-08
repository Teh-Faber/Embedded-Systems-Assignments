#!/usr/bin/env python3
"""
FULL SCRIPT (ONE FILE) — TinyCNN 1D for IMU windows (adapted from assignment 2) with:
  - Conv1D k3 (6 -> 16) + BN + ReLU + MaxPool 2
  - DW1D k3 + BN + ReLU
  - PW1x1 (16->BOTTLENECK_CH) + BN + ReLU
  - AvgPool to 5 bins (pool_size=BINS_POOL_SIZE)
  - Cls 1x1 (BOTTLENECK_CH->N_CLASSES) **NO BN on logits**
  - GAP -> softmax (training only; HLS uses argmax on logits)

Data: data/imu/<class>/<class>_NNN.csv from pc/imu_tool.py (one take per file).
  - Takes are split train/val/test per class BEFORE windowing (no window leakage).
  - Windows: WINDOW samples, sliding by STRIDE inside each take.
  - Normalization: per-channel mean/std from the training takes only.

AND:
  - Saves history JSON+CSV
  - Saves confusion matrices (png + npy + csv)
  - Saves classification report
  - Saves models (.keras, .h5, .weights.h5)
  - Exports **BN-folded** C-style weights for conv1/dw/pw
  - Exports direct C-style weights+bias for cls_1x1 (no BN)

Run output:
  runs/tinycnn_bn_DW_PW_convGAP_5x5_4class_60x80_<seed>/
    models/
    plots/
    reports/
    weights_cstyle_folded/
    run_info.txt

Normalization:
  - X = (X - mean[c]) / std[c] per channel, saved to reports/normalization.json
    (the HLS IP needs the same numbers)

Bins / HLS constants:
  After MaxPool: (WINDOW/2, *)
  With pool_size=BINS_POOL_SIZE => WINDOW/2/BINS_POOL_SIZE bins
"""
import os
from xml.parsers.expat import model

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # CPU-only
os.environ["PYTHONHASHSEED"] = "42"

# REMOVE THIS LINE
# os.environ["TF_DETERMINISTIC_OPS"] = "1"

import random
import sys
import shutil
import argparse
from pathlib import Path
import json
import csv

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

# Command line: which filter the data gets, and the training seed
#   python train_cnn.py --filter iir --seed 1
_ap = argparse.ArgumentParser(description="Train the IMU CNN")
_ap.add_argument("--filter", choices=["raw", "fir", "iir"], default="fir",
                 help="input data: raw, or filtered like the board (default fir)")
_ap.add_argument("--seed", type=int, default=42, help="training seed (the data split is fixed)")
_ap.add_argument("--no-augment", action="store_true", help="train on the real windows only")
_ap.add_argument("--include-idle", action="store_true", help="train idle as class 4")
_ap.add_argument("--data-root", "--data-dir", type=Path, help="directory containing the class folders")
# Model selection (defaults = the original behaviour)
_ap.add_argument("--monitor", choices=["val_loss", "val_accuracy"], default="val_loss",
                 help="what early stopping and the LR schedule watch (default val_loss)")
_ap.add_argument("--patience", type=int, default=5, help="early stopping patience in epochs (default 5)")
_ap.add_argument("--lr-patience", type=int, default=2, help="epochs without improvement before the LR halves (default 2)")
# Regularisation (training only; the exported weights and the HLS IP are unchanged)
_ap.add_argument("--dropout", type=float, default=0.0, help="dropout before the classifier, 0 = off (default)")
_ap.add_argument("--l2", type=float, default=0.0, help="L2 weight decay on all conv weights, 0 = off (default)")
_ap.add_argument("--time-stretch", type=float, default=0.0,
                 help="training only: add stretched copies of each take, speed 1 +- this (e.g. 0.2); 0 = off (default)")
_ap.add_argument("--rotate", type=float, default=0.0,
                 help="training only: add copies of each take turned about z by +- this many degrees; 0 = off (default)")
_ap.add_argument("--flatten", action="store_true",
                 help="ALL splits: remove the gravity that tilting moves into a_x/a_y (the HLS IP does not do this)")
_ap.add_argument("--derotate", action="store_true",
                 help="ALL splits: undo the sensor's turning about z (integrated gyro z) in a_x/a_y and g_x/g_y (the HLS IP does not do this)")
_ap.add_argument("--no-gyro", action="store_true",
                 help="zero the three gyro channels after normalisation; exported INVSTD = 0 does the same in the HLS IP")
_ap.add_argument("--head", choices=["gap", "dense"], default="gap",
                 help="classifier: gap = cls 1x1 + average over bins (default, current HLS IP); "
                      "dense = flatten the bins + one dense layer, keeps their order (needs an HLS change)")
_ap.add_argument("--tag", default="", help="suffix for the results folder, to keep experiments apart")
_split = _ap.add_mutually_exclusive_group()
_split.add_argument("--split-by-run", action="store_true", help="keep every recording run in one split")
_split.add_argument("--split-manifest", type=Path, help="take,group,split CSV for all five classes including idle")
ARGS = _ap.parse_args()

seed = ARGS.seed
random.seed(seed)
np.random.seed(seed)
tf.random.set_seed(seed)

print("GPUs:", tf.config.list_physical_devices("GPU"))

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv1D, DepthwiseConv1D, BatchNormalization, Activation,
    MaxPooling1D, AveragePooling1D, GlobalAveragePooling1D, Dropout, Flatten, Dense
)
from tensorflow.keras import regularizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from sklearn.utils import shuffle
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report


# ===================== EDIT THESE =====================
# Recordings from pc/imu_tool.py, in <repo>/data/imu (same convention as the rest of the repo).
# Expected layout: data/imu/<class>/<class>_NNN.csv (the runs/ subfolders are not used)
REPO_ROOT = Path(__file__).resolve().parents[1]
ROOT = ARGS.data_root or REPO_ROOT / "data" / "imu"

# Input filter (--filter): raw, fir or iir. FIR/IIR are made from the raw run
# streams by filters/take_loader.py, bit-exact with the board's filters.
FILTER = ARGS.filter
CHANNELS = [f"{FILTER}_{c}" for c in ["a_x", "a_y", "a_z", "g_x", "g_y", "g_z"]]
N_CH = len(CHANNELS)

# The split must not change with the training seed, and must match snn_mlp.py
SPLIT_SEED = 42

# Every run is also copied to results/cnn_<filter>_s<seed>/train (the run folder
# below is overwritten by the next run; the HLS IP builds from it)
# Augmentation of the training split (--no-augment turns it off): denser windows
# (AUG_STRIDE) and each training window scaled and with noise added (take_loader.augment_windows).
# Validation and test stay the real windows at STRIDE.
AUGMENT = not ARGS.no_augment
AUG_STRIDE = 2
AUG_SCALE = 0.10        # movement around the window mean scaled by 1 +- 10 % per channel
AUG_NOISE = 0.02        # Gaussian noise, 2 % of the channel's std

INCLUDE_IDLE = ARGS.include_idle or ARGS.split_manifest is not None
CONFIG = f"cnn_{FILTER}_s{seed}" + ("" if AUGMENT else "_noaug") + ("_idle" if INCLUDE_IDLE else "") \
    + (f"_{ARGS.tag}" if ARGS.tag else "")
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / CONFIG

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "filters"))
from filter_model import load as load_filter_design  # noqa: E402
from split_manifest import read_split_manifest  # noqa: E402
from take_loader import GESTURE_CLASSES, IDLE_CLASSES, augment_windows, load_manifest_takes, split_takes  # noqa: E402

CLASS_FOLDERS = list(IDLE_CLASSES if INCLUDE_IDLE else GESTURE_CLASSES)
WINDOW = load_filter_design()["n_samples"]
STRIDE = 10             # window step inside a take (validation, test, and training without augmentation)
VAL_FRAC = 0.15         # fraction of takes per class
TEST_FRAC = 0.15
BATCH = 16
EPOCHS = 200
LR = 3e-4

USE_GPU0_ONLY = True

BOTTLENECK_CH = 8

# Five bins after downsampling by two.
BINS_POOL_SIZE = WINDOW // 10

# RUNS_DIR = Path("runs")
# RUN_NAME_PREFIX = "tinycnn_bn_DW_PW_convGAP_5x5_4class_60x80"

run_dir = Path(__file__).resolve().parent / "trained_model"  # same as the repo version

# ======================================================

print(f"\n🧪 Seed: {seed}  Filter: {FILTER}  Split seed: {SPLIT_SEED}")

# ---------------------- Data ----------------------
def load_and_split_takes():
    """Load every take and split per class into train/val/test BEFORE windowing.
    Returns {split: [(array, label, filename), ...]}."""
    if ARGS.split_manifest:
        split_ids = read_split_manifest(ARGS.split_manifest, CLASS_FOLDERS)
        splits = load_manifest_takes(ROOT, CLASS_FOLDERS, FILTER, WINDOW, split_ids)
    else:
        splits = split_takes(ROOT, CLASS_FOLDERS, FILTER, WINDOW, VAL_FRAC, TEST_FRAC,
                             SPLIT_SEED, ARGS.split_by_run)
    # --flatten: every split, before windowing and before any augmentation
    def prep(x):
        x = flatten_take(x) if ARGS.flatten else x
        return derotate_take(x) if ARGS.derotate else x
    return {key: [(prep(x.astype(np.float32)), label, name) for x, label, name in rows]
            for key, rows in splits.items()}


# Sensor constants for --flatten and --rotate (LSM6DSO32, values checked on data/imu_v2 on 6 Dec)
GYRO_BIAS = np.array([69.0, 19.0], dtype=np.float32)   # g_x, g_y zero-rate offset in LSB (median of all idle takes)
G_LSB = 1 / 0.000122                                   # 1 g in accel LSB (0.122 mg/LSB)
GYRO_RAD = 0.0175 * np.pi / 180 / 98.94                # gyro LSB -> rad per sample (17.5 mdps/LSB, measured 98.94 Hz)


def flatten_take(x):
    """Remove the gravity that tilting moves into a_x/a_y during the take.
    Tilt = gyro x/y minus bias, integrated from the take's first sample (small angles).
    Tilting by phi_x adds +g*phi_x to a_y, tilting by phi_y adds -g*phi_y to a_x
    (signs and scale checked: slope about +1 / -1 on data/imu_v2). The tilt at
    the first sample stays, and g_x/g_y are left unchanged."""
    phi = np.cumsum((x[:, 3:5] - GYRO_BIAS) * GYRO_RAD, axis=0)   # [phi_x, phi_y] in rad
    y = x.copy()
    y[:, 1] -= G_LSB * phi[:, 0]
    y[:, 0] += G_LSB * phi[:, 1]
    return np.round(y).astype(x.dtype)


GYRO_BIAS_Z = -55.0     # g_z zero-rate offset in LSB (median of all idle takes)


def derotate_take(x):
    """Undo the sensor's turning about z during the take, so a_x/a_y and g_x/g_y are
    expressed in the heading the sensor had at the first sample.
    Yaw = gyro z minus bias, integrated. The static tilt (take median of a_x/a_y)
    and the gyro bias belong to the sensor, so they are not rotated. g_z is unchanged."""
    psi = np.cumsum((x[:, 5] - GYRO_BIAS_Z) * GYRO_RAD)      # yaw in rad per sample
    c, s = np.cos(psi), np.sin(psi)
    y = x.copy()
    a0 = np.median(x[:, 0:2], axis=0)
    ax, ay = x[:, 0] - a0[0], x[:, 1] - a0[1]
    y[:, 0] = c * ax - s * ay + a0[0]
    y[:, 1] = s * ax + c * ay + a0[1]
    gx, gy = x[:, 3] - GYRO_BIAS[0], x[:, 4] - GYRO_BIAS[1]
    y[:, 3] = c * gx - s * gy + GYRO_BIAS[0]
    y[:, 4] = s * gx + c * gy + GYRO_BIAS[1]
    return np.round(y).astype(x.dtype)


ROTATE_COPIES = 2       # rotated copies per training take with --rotate


def rotate_take(x, deg):
    """Turn a take about the sensor's z axis by deg (exact for a flat sensor).
    Rotates the movement in a_x/a_y and g_x/g_y. The static tilt (take mean of
    a_x/a_y) and the gyro bias belong to the sensor, so they are not rotated."""
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    R = np.array([[c, -s], [s, c]], dtype=np.float32)
    y = x.copy()
    a0 = x[:, 0:2].mean(axis=0)
    y[:, 0:2] = (x[:, 0:2] - a0) @ R.T + a0
    y[:, 3:5] = (x[:, 3:5] - GYRO_BIAS) @ R.T + GYRO_BIAS
    return np.round(y).astype(x.dtype)


STRETCH_COPIES = 2      # stretched copies per training take with --time-stretch


def stretch_take(x, factor):
    """Resample a take in time: factor > 1 = drawn slower (longer), < 1 = faster.
    Linear interpolation per channel, rounded to integers like the sensor data.
    A take that gets shorter than WINDOW is padded with its last (resting) sample."""
    n = int(round(len(x) * factor))
    t_new = np.linspace(0, len(x) - 1, n)
    y = np.stack([np.interp(t_new, np.arange(len(x)), x[:, c]) for c in range(x.shape[1])], axis=1)
    if n < WINDOW:
        y = np.vstack([y, np.repeat(y[-1:], WINDOW - n, axis=0)])
    return np.round(y).astype(x.dtype)


def make_windows(takes, stride=STRIDE, augment=False):
    """Cut WINDOW-sample windows every `stride` samples inside each take.
    augment=True (training split only): scale + noise each window, and with
    --time-stretch also STRETCH_COPIES time-stretched copies of every take."""
    xs, ys = [], []
    orig = list(takes)      # --rotate copies are made from the real takes only (not from stretched ones)
    if augment and ARGS.time_stretch > 0:
        # Random speed per copy, so the duration of a movement stops being a cue for the class
        rng = np.random.RandomState(seed + 1)
        s = ARGS.time_stretch
        takes = list(takes) + [(stretch_take(x, rng.uniform(1 - s, 1 + s)), label, name)
                               for _ in range(STRETCH_COPIES) for x, label, name in takes]
    if augment and ARGS.rotate > 0:
        # Random angle per copy, so the drawing direction on the paper stops being a cue
        rng_r = np.random.RandomState(seed + 2)
        r = ARGS.rotate
        takes = list(takes) + [(rotate_take(x, rng_r.uniform(-r, r)), label, name)
                               for _ in range(ROTATE_COPIES) for x, label, name in orig]
    for x, label, _ in takes:
        for start in range(0, x.shape[0] - WINDOW + 1, stride):
            xs.append(x[start:start + WINDOW])
            ys.append(label)
    if augment:
        xs = augment_windows(xs, np.random.RandomState(seed), AUG_SCALE, AUG_NOISE)
    x_all = np.asarray(xs, dtype=np.float32).reshape(-1, WINDOW, N_CH)
    y_all = np.asarray(ys, dtype=np.int64)
    # Shuffle (reproducible)
    return shuffle(x_all, y_all, random_state=seed)


# ---------------------- Model ----------------------
def build_model(num_classes: int):
    """
    EXACT ARCHITECTURE (1D version of assignment 2):
      Conv1D k3 -> BN -> ReLU -> MaxPool 2
      DW1D k3   -> BN -> ReLU
      PW1x1     -> BN -> ReLU
      AvgPool to bins
      cls 1x1 (NO BN) -> GAP -> softmax
    """
    BN_MOM = 0.9
    BN_EPS = 1e-3
    reg = regularizers.l2(ARGS.l2) if ARGS.l2 > 0 else None   # --l2, off by default

    layers = [
        # (200,6) -> (200,16)
        Conv1D(16, 3, padding="same", use_bias=False, kernel_regularizer=reg,
               input_shape=(WINDOW, N_CH), name="conv1"),
        BatchNormalization(momentum=BN_MOM, epsilon=BN_EPS, name="bn1"),
        Activation("relu", name="relu1"),

        # -> (100,16)
        MaxPooling1D(2, name="pool1"),

        # DW: (100,16) -> (100,16)
        DepthwiseConv1D(3, padding="same", use_bias=False, depthwise_regularizer=reg, name="dw3x3"),
        BatchNormalization(momentum=BN_MOM, epsilon=BN_EPS, name="bn_dw"),
        Activation("relu", name="relu_dw"),

        # PW: (100,16) -> (100,BOTTLENECK_CH)
        Conv1D(BOTTLENECK_CH, 1, padding="same", use_bias=False, kernel_regularizer=reg, name="pw1x1"),
        BatchNormalization(momentum=BN_MOM, epsilon=BN_EPS, name="bn_pw"),
        Activation("relu", name="relu_pw"),

        # bins: (100,CH) -> (5,CH) because pool=20
        AveragePooling1D(pool_size=BINS_POOL_SIZE, name="pool_bins"),
    ]
    # --dropout: active only during training, so inference and the HLS IP are unchanged
    if ARGS.dropout > 0:
        layers.append(Dropout(ARGS.dropout, name="drop_bins"))
    if ARGS.head == "dense":
        # --head dense: each class gets its own weight per bin, so the ORDER of the bins counts
        # (5,CH) -> (5*CH,) -> (num_classes,); NO BN, logits stay linear
        layers += [
            Flatten(name="flatten_bins"),
            Dense(num_classes, use_bias=True, kernel_regularizer=reg, name="dense_logits"),
            Activation("softmax", name="softmax"),
        ]
        return Sequential(layers)
    layers += [
        # cls logits per bin: (5,CH) -> (5,num_classes)
        # NO BN here; keep logits linear
        Conv1D(num_classes, 1, padding="same", use_bias=True, kernel_regularizer=reg, name="cls_1x1"),

        # GAP over 5 bins -> (num_classes,)
        GlobalAveragePooling1D(name="gap_logits"),

        # training only
        Activation("softmax", name="softmax"),
    ]
    return Sequential(layers)


# ---------------------- Saving helpers ----------------------
def save_history(history, out_dir: Path, prefix: str = "history") -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    hist = history.history

    # JSON
    with open(out_dir / f"{prefix}.json", "w") as f:
        json.dump(hist, f, indent=2)

    # CSV
    keys = list(hist.keys())
    rows = zip(*[hist[k] for k in keys]) if keys else []
    with open(out_dir / f"{prefix}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        w.writerows(rows)


def plot_training_curves(history, out_dir: Path, prefix: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    hist = history.history
    epochs_x = range(1, len(hist.get("loss", [])) + 1)

    # Loss
    fig = plt.figure()
    plt.plot(epochs_x, hist.get("loss", []), marker="o", label="Train Loss")
    plt.plot(epochs_x, hist.get("val_loss", []), marker="x", label="Val Loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Loss")
    plt.legend(); plt.grid(True); plt.tight_layout()
    plt.savefig(out_dir / f"{prefix}_loss_vs_epoch.png")
    plt.show(); plt.close(fig)

    # Acc
    fig = plt.figure()
    plt.plot(epochs_x, hist.get("accuracy", []), marker="o", label="Train Acc")
    plt.plot(epochs_x, hist.get("val_accuracy", []), marker="x", label="Val Acc")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.title("Accuracy")
    plt.legend(); plt.grid(True); plt.tight_layout()
    plt.savefig(out_dir / f"{prefix}_accuracy_vs_epoch.png")
    plt.show(); plt.close(fig)


def plot_confusion_matrices(y_true, y_pred, class_names, out_dir: Path, prefix: str, split_name: str = "Val"):
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = list(range(len(class_names)))

    # Counts
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    np.save(out_dir / f"{prefix}_counts.npy", cm)
    np.savetxt(out_dir / f"{prefix}_counts.csv", cm, delimiter=",", fmt="%d")

    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)\
        .plot(values_format="d", cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"Confusion Matrix ({split_name} Counts)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    plt.tight_layout()
    plt.savefig(out_dir / f"{prefix}_counts.png")
    plt.show(); plt.close(fig)

    # Normalized
    cmn = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    np.save(out_dir / f"{prefix}_normalized.npy", cmn)
    np.savetxt(out_dir / f"{prefix}_normalized.csv", cmn, delimiter=",", fmt="%.6f")

    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(confusion_matrix=cmn, display_labels=class_names)\
        .plot(values_format=".2f", cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"Confusion Matrix ({split_name} Normalized)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    plt.tight_layout()
    plt.savefig(out_dir / f"{prefix}_normalized.png")
    plt.show(); plt.close(fig)


# ---------------------- BN folding + export ----------------------
def fold_bn_scale_bias(gamma, beta, mean, var, eps):
    denom = np.sqrt(var + eps)
    scale = gamma / denom
    bias = beta - mean * scale
    return scale.astype(np.float32), bias.astype(np.float32)


def fold_bn_into_conv1d(W, b, scale, bias):
    # W: (k,Cin,Cout), scale/bias: (Cout,)
    if b is None:
        b = np.zeros((W.shape[-1],), dtype=np.float32)
    Wf = W * scale.reshape(1, 1, -1)
    bf = b * scale + bias
    return Wf.astype(np.float32), bf.astype(np.float32)


def fold_bn_into_depthwise(W, b, scale, bias):
    # W: (k,Cin,depth_mult), depth_mult must be 1
    k, Cin, dm = W.shape
    if dm != 1:
        raise RuntimeError(f"Depthwise depth_multiplier must be 1 for exporter; got {dm}")
    if b is None:
        b = np.zeros((Cin,), dtype=np.float32)

    Wf = W * scale.reshape(1, Cin, 1)
    bf = b * scale + bias
    return Wf.astype(np.float32), bf.astype(np.float32)


def save_weights_c_style_bn_folded(model, out_dir: Path):
    """
    Writes C-style arrays (curly braces) to .txt files:

      conv1 (BN-folded): (3,6,16) -> (18,16)  row = k*N_CH + in_channel
      dw3x3 (BN-folded): (3,16,1) -> (16,3)   (per-channel 3 taps)
      pw1x1 (BN-folded): (1,16,8) -> (16,8)
      cls_1x1 (NO BN):   (1,8,C)  -> (8,C) + bias(C)
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    def write_c_array_2d(fname: Path, W: np.ndarray):
        with open(fname, "w") as f:
            f.write("{")
            for i in range(W.shape[0]):
                f.write("{")
                for j in range(W.shape[1]):
                    # Round to the Q8.8 grid; ap_fixed<16,8> would truncate otherwise
                    f.write(f"{float(np.round(W[i, j] * 256) / 256)}")
                    if j < W.shape[1] - 1:
                        f.write(", ")
                f.write("}")
                if i < W.shape[0] - 1:
                    f.write(",\n")
            f.write("}")

    def write_c_array_1d(fname: Path, v: np.ndarray):
        with open(fname, "w") as f:
            f.write("{")
            for i in range(len(v)):
                # Round to the Q8.8 grid; ap_fixed<16,8> would truncate otherwise
                f.write(f"{float(np.round(v[i] * 256) / 256)}")
                if i < len(v) - 1:
                    f.write(", ")
            f.write("}")

    # conv1 + bn1
    W1 = model.get_layer("conv1").get_weights()[0]  # no bias
    gamma, beta, mean, var = model.get_layer("bn1").get_weights()
    scale, bias = fold_bn_scale_bias(gamma, beta, mean, var, model.get_layer("bn1").epsilon)
    W1f, b1f = fold_bn_into_conv1d(W1, None, scale, bias)
    W1_out = W1f.reshape(3 * N_CH, 16)
    write_c_array_2d(out_dir / "layer_1_conv1_WEIGHTS.txt", W1_out)
    write_c_array_1d(out_dir / "layer_1_conv1_BIAS.txt", b1f)

    # dw3x3 + bn_dw
    Wd = model.get_layer("dw3x3").get_weights()[0]  # (3,16,1)
    gamma, beta, mean, var = model.get_layer("bn_dw").get_weights()
    scale, bias = fold_bn_scale_bias(gamma, beta, mean, var, model.get_layer("bn_dw").epsilon)
    Wdf, bdf = fold_bn_into_depthwise(Wd, None, scale, bias)

    k, Cin, dm = Wdf.shape
    Wd_out = np.zeros((Cin, k), dtype=np.float32)
    for c in range(Cin):
        Wd_out[c, :] = Wdf[:, c, 0]
    write_c_array_2d(out_dir / "layer_2_dw3x3_WEIGHTS.txt", Wd_out)
    write_c_array_1d(out_dir / "layer_2_dw3x3_BIAS.txt", bdf)

    # pw1x1 + bn_pw
    Wp = model.get_layer("pw1x1").get_weights()[0]  # (1,16,8)
    gamma, beta, mean, var = model.get_layer("bn_pw").get_weights()
    scale, bias = fold_bn_scale_bias(gamma, beta, mean, var, model.get_layer("bn_pw").epsilon)
    Wpf, bpf = fold_bn_into_conv1d(Wp, None, scale, bias)
    Wp_out = Wpf.reshape(16, BOTTLENECK_CH)
    write_c_array_2d(out_dir / "layer_3_pw1x1_WEIGHTS.txt", Wp_out)
    write_c_array_1d(out_dir / "layer_3_pw1x1_BIAS.txt", bpf)

    # Remove the other head's files left by an earlier run, so the HLS build cannot pick up stale weights
    other = "cls_1x1" if ARGS.head == "dense" else "dense"
    for suffix in ("WEIGHTS", "BIAS"):
        (out_dir / f"layer_4_{other}_{suffix}.txt").unlink(missing_ok=True)
    if ARGS.head == "dense":
        # dense_logits (NO BN; has bias): (n_bins*CH, C), row = bin*BOTTLENECK_CH + channel (Keras flatten order)
        Wc, bc = model.get_layer("dense_logits").get_weights()
        Wc_out = Wc
        write_c_array_2d(out_dir / "layer_4_dense_WEIGHTS.txt", Wc_out)
        write_c_array_1d(out_dir / "layer_4_dense_BIAS.txt", bc)
    else:
        # cls_1x1 (NO BN; has bias)
        Wc, bc = model.get_layer("cls_1x1").get_weights()
        Wc_out = Wc.reshape(BOTTLENECK_CH, len(CLASS_FOLDERS))
        write_c_array_2d(out_dir / "layer_4_cls_1x1_WEIGHTS.txt", Wc_out)
        write_c_array_1d(out_dir / "layer_4_cls_1x1_BIAS.txt", bc)

    print(f"[EXPORT OK] Saved to: {out_dir}")
    print(f"  conv1:  W {W1_out.shape}, b {b1f.shape}")
    print(f"  dw3x3:  W {Wd_out.shape}, b {bdf.shape}   (Cin,3)")
    print(f"  pw1x1:  W {Wp_out.shape}, b {bpf.shape}")
    print(f"  {'dense' if ARGS.head == 'dense' else 'cls1x1'}: W {Wc_out.shape}, b {bc.shape}   (NO BN)")


# ---------------------- Main ----------------------
def main():
    if USE_GPU0_ONLY:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"

    gpus = tf.config.list_physical_devices("GPU")
    print("[DEVICE]", gpus[0].name if gpus else "CPU")

    # Bins check: after MaxPool => WINDOW/2
    pooled = WINDOW // 2
    if WINDOW < 10 or WINDOW % 10 != 0:
        raise RuntimeError(f"WINDOW={WINDOW} must be a positive multiple of 10 for MaxPool and five bins.")
    n_bins = pooled // BINS_POOL_SIZE
    print(f"[BINS] pool_size={BINS_POOL_SIZE} -> bins={n_bins}")

    # # Run folders
    # run_dir = RUNS_DIR / f"{RUN_NAME_PREFIX}_{seed}"
    # models_dir = run_dir / "models"
    # plots_dir = run_dir / "plots"
    # reports_dir = run_dir / "reports"
    # cstyle_dir = run_dir / "weights_cstyle_folded"

    # Run folders
    models_dir = run_dir / "models"
    plots_dir = run_dir / "plots"
    reports_dir = run_dir / "reports"
    cstyle_dir = run_dir / "weights_cstyle_folded"


    for d in (models_dir, plots_dir, reports_dir, cstyle_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Metadata
    with open(run_dir / "run_info.txt", "w") as f:
        f.write(f"seed={seed}\n")
        f.write(f"filter={FILTER}\n")
        f.write(f"split_seed={SPLIT_SEED}\n")
        f.write(f"root={ROOT}\n")
        f.write(f"classes={CLASS_FOLDERS}\n")
        f.write(f"include_idle={INCLUDE_IDLE}\n")
        f.write(f"channels={CHANNELS}\n")
        f.write(f"window={WINDOW} stride={STRIDE}\n")
        f.write(f"augment={AUGMENT} aug_stride={AUG_STRIDE} aug_scale={AUG_SCALE} aug_noise={AUG_NOISE}\n")
        if ARGS.split_manifest:
            f.write("splits=grouped takes, see reports/split_manifest.csv\n")
        else:
            f.write(f"splits=per class by {'run' if ARGS.split_by_run else 'take'}, "
                    f"val={VAL_FRAC} test={TEST_FRAC}, seed={SPLIT_SEED}\n")
        f.write(f"batch={BATCH}\n")
        f.write(f"epochs={EPOCHS}\n")
        f.write(f"lr={LR}\n")
        f.write(f"monitor={ARGS.monitor} patience={ARGS.patience} lr_patience={ARGS.lr_patience}\n")
        f.write(f"dropout={ARGS.dropout} l2={ARGS.l2} tag={ARGS.tag}\n")
        f.write(f"time_stretch={ARGS.time_stretch} stretch_copies={STRETCH_COPIES if ARGS.time_stretch > 0 else 0}\n")
        f.write(f"rotate={ARGS.rotate} rotate_copies={ROTATE_COPIES if ARGS.rotate > 0 else 0} flatten={ARGS.flatten}\n")
        f.write(f"derotate={ARGS.derotate} no_gyro={ARGS.no_gyro}\n")
        f.write(f"bottleneck_ch={BOTTLENECK_CH}\n")
        f.write(f"head={ARGS.head}\n")
        f.write(f"bins_pool_size={BINS_POOL_SIZE}\n")
        f.write(f"n_bins={n_bins}\n")

    # Load data: split by take first, then cut windows
    takes = load_and_split_takes()
    if min(len(t) for t in takes.values()) == 0:
        raise RuntimeError("Empty split. Check ROOT has the class folders with take CSVs.")
    with open(reports_dir / "split.json", "w") as f:
        json.dump({key: [f"{CLASS_FOLDERS[label]}/{name}" for _, label, name in rows]
                   for key, rows in takes.items()}, f, indent=2)
    if ARGS.split_manifest:
        shutil.copyfile(ARGS.split_manifest, reports_dir / "split_manifest.csv")

    x_train, y_train = make_windows(takes["train"], AUG_STRIDE if AUGMENT else STRIDE, AUGMENT)
    print(f"[WINDOWS] train {len(y_train)} ({'augmented' if AUGMENT else 'real only'})")
    x_val, y_val = make_windows(takes["val"])
    x_test, y_test = make_windows(takes["test"])

    # Normalize per channel with training-take statistics only (match deployment)
    train_samples = np.concatenate([t[0] for t in takes["train"]], axis=0)
    ch_mean = train_samples.mean(axis=0)
    ch_std = train_samples.std(axis=0) + 1e-6
    with open(reports_dir / "normalization.json", "w") as f:
        json.dump({"channels": CHANNELS, "mean": ch_mean.tolist(), "std": ch_std.tolist()}, f, indent=2)

    # Same constants for the HLS IP: integer mean, 1/std rounded to the 2^-24 grid (ap_ufixed<16,-8>)
    with open(cstyle_dir / "layer_0_norm_MEAN.txt", "w") as f:
        f.write("{" + ", ".join(str(int(round(m))) for m in ch_mean) + "}")
    with open(cstyle_dir / "layer_0_norm_INVSTD.txt", "w") as f:
        # --no-gyro: INVSTD 0 for g_x, g_y, g_z, so the IP zeroes them like the training does
        inv_std = [0.0 if (ARGS.no_gyro and i >= 3) else round(2**24 / s) / 2**24 for i, s in enumerate(ch_std)]
        f.write("{" + ", ".join(repr(v) for v in inv_std) + "}")

    x_test_raw = x_test.copy()   # raw sensor units, for the HLS test vectors

    x_train = (x_train - ch_mean) / ch_std
    x_val = (x_val - ch_mean) / ch_std
    x_test = (x_test - ch_mean) / ch_std
    if ARGS.no_gyro:
        # Gyro channels carry no information; same as INVSTD = 0 in the HLS IP
        for x in (x_train, x_val, x_test):
            x[..., 3:6] = 0.0

    print("[SPLIT] Train:", x_train.shape[0], "Val:", x_val.shape[0], "Test:", x_test.shape[0])

    # Build + train
    model = build_model(num_classes=len(CLASS_FOLDERS))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LR),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    model.summary()

    callbacks = [
        # --monitor / --patience / --lr-patience (defaults: val_loss, 5, 2)
        EarlyStopping(monitor=ARGS.monitor, patience=ARGS.patience, restore_best_weights=True),
        ReduceLROnPlateau(monitor=ARGS.monitor, factor=0.5, patience=ARGS.lr_patience, min_lr=1e-6),
    ]

    history = model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH,
        callbacks=callbacks,
        verbose=1
    )

    # Save history + plots
    save_history(history, out_dir=reports_dir, prefix="history")
    # plot_training_curves(history, out_dir=plots_dir, prefix=RUN_NAME_PREFIX)
    plot_training_curves(history, out_dir=plots_dir, prefix="dw_pw_cnn")



    # Eval + confusion
    y_val_pred = np.argmax(model.predict(x_val, verbose=0), axis=1)
    
    # plot_confusion_matrices(
    #     y_true=y_val, y_pred=y_val_pred,
    #     class_names=CLASS_FOLDERS,
    #     out_dir=plots_dir,
    #     prefix=f"{RUN_NAME_PREFIX}_confusion_val"
    # )

    plot_confusion_matrices(
        y_true=y_val,
        y_pred=y_val_pred,
        class_names=CLASS_FOLDERS,
        out_dir=plots_dir,
        prefix="dw_pw_cnn_confusion_val"
    )

    # Report
    report = classification_report(y_val, y_val_pred, target_names=CLASS_FOLDERS)
    print("\nClassification report:\n", report)
    with open(reports_dir / "classification_report.txt", "w") as f:
        f.write(report)

    # Test-set evaluation (software reference for the FPGA results)
    y_test_pred = np.argmax(model.predict(x_test, verbose=0), axis=1)
    plot_confusion_matrices(
        y_true=y_test,
        y_pred=y_test_pred,
        class_names=CLASS_FOLDERS,
        out_dir=plots_dir,
        prefix="dw_pw_cnn_confusion_test",
        split_name="Test"
    )
    test_report = classification_report(y_test, y_test_pred, target_names=CLASS_FOLDERS)
    print("\nTest classification report:\n", test_report)
    with open(reports_dir / "classification_report_test.txt", "w") as f:
        f.write(test_report)
    # Same numbers for results/collect.py
    cm_test = confusion_matrix(y_test, y_test_pred, labels=list(range(len(CLASS_FOLDERS))))
    with open(reports_dir / "test_results.json", "w") as f:
        json.dump({
            "model": "cnn", "filter": FILTER, "seed": seed, "classes": CLASS_FOLDERS,
            "test_accuracy": float(np.mean(y_test_pred == y_test)), "confusion": cm_test.tolist(),
            "n_test_windows": int(len(y_test)), "tensorflow": tf.__version__,
        }, f, indent=2)

    # Test vectors for the HLS testbench: one line per test window
    # label keras_pred logit0..logitC-1 then WINDOW*N_CH raw int16 samples (time-major, a_x..g_z)
    logit_model = tf.keras.Model(model.inputs,
                                 model.get_layer("dense_logits" if ARGS.head == "dense" else "gap_logits").output)
    test_logits = logit_model.predict(x_test, verbose=0)
    with open(reports_dir / "test_vectors.txt", "w") as f:
        for i in range(x_test_raw.shape[0]):
            vals = [str(int(y_test[i])), str(int(y_test_pred[i]))]
            vals += [f"{v:.6f}" for v in test_logits[i]]
            vals += [str(int(v)) for v in x_test_raw[i].reshape(-1)]
            f.write(" ".join(vals) + "\n")
    print(f"[EXPORT] {x_test_raw.shape[0]} test vectors -> {reports_dir / 'test_vectors.txt'}")

    # Save models
    model.save(models_dir / "dwpw_cnn.keras")
    model.save(models_dir / "dwpw_cnn.h5")
    model.save_weights(models_dir / "dwpw_cnn.weights.h5")

    print("\n✅ Saved models into:", models_dir)

    # Export BN-folded weights for HLS
    save_weights_c_style_bn_folded(model, out_dir=cstyle_dir)
    (cstyle_dir / "model_config.h").write_text(
        f"#define CNN_WINDOW {WINDOW}\n#define CNN_CLASSES {len(CLASS_FOLDERS)}\n"
        f"#define CNN_BIN {BINS_POOL_SIZE}\n"
        f"#define CNN_HEAD_DENSE {1 if ARGS.head == 'dense' else 0}\n",
        encoding="ascii",
    )
    print("\n✅ Saved BN-folded C-style weights into:", cstyle_dir)

    # Keep a copy of this run in results/ (the run folder is overwritten by the next run)
    shutil.copytree(run_dir, RESULTS_DIR / "train", dirs_exist_ok=True)
    print("\n✅ Copied this run to:", RESULTS_DIR / "train")

    print("\n✅ DONE. All outputs saved under:", run_dir)
    print(f"[REMINDER] HLS bins: {n_bins} (pool_size={BINS_POOL_SIZE}).")
    print("[NOTE] cls_1x1 has NO BN; exported directly with bias.")


if __name__ == "__main__":
    main()


 
