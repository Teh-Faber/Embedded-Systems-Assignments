#!/usr/bin/env python3

from pathlib import Path
import copy
import hashlib
import sys
import shutil
import argparse
import numpy as np
import matplotlib.pyplot as plt
import json
import csv

# Command line: which filter the data gets, and the training seed
#   python snn_mlp.py --filter iir --seed 1
_ap = argparse.ArgumentParser(description="Train the IMU SNN")
_ap.add_argument("--filter", choices=["raw", "fir", "iir"],
                 help="input data: raw, or filtered like the board (default fir)")
_ap.add_argument("--seed", type=int, help="training seed (default 42, data split stays fixed)")
_ap.add_argument("--no-augment", action="store_true", help="train on the real windows only")
_ap.add_argument("--delta-threshold", type=float, help="threshold as a multiple of training std (default 0.5)")
_ap.add_argument("--beta", type=float, help="LIF leak factor (default 0.9)")
_ap.add_argument("--lr", type=float, help="Adam learning rate (default 0.001)")
_ap.add_argument("--epochs", type=int, help="number of training epochs (default 100)")
_ap.add_argument("--data-root", "--data-dir", type=Path, help="folder containing the class folders (default data/imu)")
_ap.add_argument("--include-idle", action="store_true", help="train idle as class 4")
_split = _ap.add_mutually_exclusive_group()
_split.add_argument("--split-by-run", action="store_true", help="keep every recording run in one split")
_split.add_argument("--split-manifest", type=Path, help="take,group,split CSV for all five classes including idle")
_ap.add_argument("--output-dir", type=Path, help="new folder for this run's artifacts")
_mode = _ap.add_mutually_exclusive_group()
_mode.add_argument("--validation-only", action="store_true", help="select and save a checkpoint using train/val")
_mode.add_argument("--evaluate-checkpoint", type=Path, help="evaluate an already selected checkpoint on test")
ARGS = _ap.parse_args()

if ARGS.validation_only and not ARGS.split_manifest:
    _ap.error("--validation-only requires a five-class --split-manifest")
if (ARGS.split_manifest or ARGS.evaluate_checkpoint) and not ARGS.output_dir:
    _ap.error("--split-manifest and --evaluate-checkpoint require a separate --output-dir")
if ARGS.evaluate_checkpoint and (ARGS.split_manifest or ARGS.split_by_run or ARGS.include_idle
                                 or ARGS.no_augment or any(
    getattr(ARGS, key) is not None for key in ("filter", "seed", "delta_threshold", "beta", "lr", "epochs")
)):
    _ap.error("--evaluate-checkpoint takes the settings and split from the checkpoint")
for key in ("delta_threshold", "lr"):
    value = getattr(ARGS, key)
    if value is not None and (not np.isfinite(value) or value <= 0):
        _ap.error(f"--{key.replace('_', '-')} must be finite and positive")
if ARGS.beta is not None and not 0 <= ARGS.beta <= 1:
    _ap.error("--beta must be between 0 and 1")
if ARGS.epochs is not None and ARGS.epochs < 1:
    _ap.error("--epochs must be positive")
if ARGS.seed is not None and not 0 <= ARGS.seed < 2**32:
    _ap.error("--seed must fit in uint32")

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import snntorch as snn
from snntorch import surrogate
from tqdm import tqdm


# Recordings from pc/imu_tool.py, in <repo>/data/imu (same convention as the rest of the repo).
# Expected layout: data/imu/<class>/<class>_NNN.csv (the runs/ subfolders are not used)
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "filters"))
from filter_model import load as load_filter_design  # noqa: E402
from split_manifest import read_split_manifest  # noqa: E402
from take_loader import GESTURE_CLASSES, IDLE_CLASSES, augment_windows, load_manifest_takes, split_takes  # noqa: E402

WINDOW = load_filter_design()["n_samples"]
CHECKPOINT = None
if ARGS.evaluate_checkpoint:
    CHECKPOINT = torch.load(ARGS.evaluate_checkpoint, map_location="cpu", weights_only=True)
    required = {
        "run_settings", "split_ids", "data_sha256", "data_root",
        "best_epoch", "best_val_acc", "delta_threshold_raw", "model_state_dict",
        "class_folders", "model_type", "window", "T",
    }
    if not isinstance(CHECKPOINT, dict) or not required.issubset(CHECKPOINT):
        _ap.error("use a checkpoint from the grouped training flow")
    if CHECKPOINT["class_folders"] != list(IDLE_CLASSES):
        _ap.error("the selected checkpoint must include idle as class 4")
    if CHECKPOINT["model_type"] != "snn" or CHECKPOINT["window"] != WINDOW or CHECKPOINT["T"] != WINDOW:
        _ap.error(f"the selected checkpoint must be a {WINDOW}-step IMU SNN")

SETTINGS = CHECKPOINT["run_settings"] if CHECKPOINT is not None else {
    "filter": ARGS.filter if ARGS.filter is not None else "fir",
    "seed": ARGS.seed if ARGS.seed is not None else 42,
    "delta_threshold": ARGS.delta_threshold if ARGS.delta_threshold is not None else 0.5,
    "beta": ARGS.beta if ARGS.beta is not None else 0.9,
    "lr": ARGS.lr if ARGS.lr is not None else 1e-3,
    "epochs": ARGS.epochs if ARGS.epochs is not None else 100,
    "augment": not ARGS.no_augment,
}
default_root = Path(CHECKPOINT["data_root"]) if CHECKPOINT is not None else REPO_ROOT / "data" / "imu"
ROOT = (ARGS.data_root or default_root).resolve()

# Order = class index. Grouped experiments add idle after the four original labels.
INCLUDE_IDLE = ARGS.include_idle or ARGS.split_manifest is not None or CHECKPOINT is not None
CLASS_FOLDERS = list(IDLE_CLASSES if INCLUDE_IDLE else GESTURE_CLASSES)

# Input filter (--filter): raw, fir or iir. FIR/IIR are made from the raw run
# streams by filters/take_loader.py, bit-exact with the board's filters. Same as the CNN.
FILTER = SETTINGS["filter"]
CHANNELS = [f"{FILTER}_{c}" for c in ["a_x", "a_y", "a_z", "g_x", "g_y", "g_z"]]
N_CH = len(CHANNELS)

STRIDE = 10             # window step inside a take (validation, test, and training without augmentation)

# Augmentation of the training split (--no-augment turns it off), same as the CNN:
# denser windows (AUG_STRIDE) and each training window scaled and with noise added.
AUGMENT = SETTINGS["augment"]
AUG_STRIDE = 2
AUG_SCALE = 0.10        # movement around the window mean scaled by 1 +- 10 % per channel
AUG_NOISE = 0.02        # Gaussian noise, 2 % of the channel's std
VAL_FRAC = 0.15         # fraction of takes per class (same split as the CNN)
TEST_FRAC = 0.15

T = WINDOW              # one SNN time step per IMU sample

# Delta (send-on-delta) encoding: one ON and one OFF input neuron per channel.
# Threshold in units of the channel's training-set std; converted to raw sensor units.
DELTA_THRESHOLD = SETTINGS["delta_threshold"]
BETA = SETTINGS["beta"]
N_FEATURES = 2 * N_CH

MODEL_TYPE = "snn"

SUBSET_SIZE = 1000000000
BATCH_SIZE = 32
EPOCHS = SETTINGS["epochs"]
LR = SETTINGS["lr"]
SEED = SETTINGS["seed"]  # training seed
SPLIT_SEED = 42           # the split must not change with the seed, and must match train_cnn.py

SPIKE_PENALTY_WEIGHT = 1e-5
EARLY_EXIT_CONFIDENCE = 0.70

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

OUT_DIR = ARGS.output_dir or Path(__file__).resolve().parent / "snn_mlp_model"
if ARGS.output_dir:
    OUT_DIR.mkdir(parents=True, exist_ok=False)

MODELS_DIR = OUT_DIR / "models"
PLOTS_DIR = OUT_DIR / "plots"
REPORTS_DIR = OUT_DIR / "reports"

# Every run is also copied to results/snn_<filter>_s<seed>/train (OUT_DIR is
# overwritten by the next run; the HLS IP builds from it)
CONFIG = f"snn_{FILTER}_s{SEED}" + ("" if AUGMENT else "_noaug") + ("_idle" if INCLUDE_IDLE else "")
RESULTS_DIR = REPO_ROOT / "results" / CONFIG

for d in [MODELS_DIR, PLOTS_DIR, REPORTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


FEATURE_TYPE_NAME = "imu_delta_on_off"
ARCHITECTURE_NAME = (
    f"{MODEL_TYPE.upper()} snn_mlp [T={T}, {N_FEATURES}] -> 64 -> 32 -> {len(CLASS_FOLDERS)} with LIF3"
)


def window_to_spikes(win_int, th_int):
    """Send-on-delta encoding, integer only (bit-exact target for the HLS encoder).
    win_int: (WINDOW, N_CH) filtered samples in raw sensor units.
    th_int:  (N_CH,) thresholds in raw sensor units (>= 1).
    A channel fires ON when it has risen th above its reference, OFF when it has
    fallen th below it; the reference then moves by th. At most one spike per
    neuron and step. The reference starts at the first sample of the window."""
    spikes = np.zeros((T, 2, N_CH), dtype=np.float32)
    ref = win_int[0].astype(np.int32).copy()

    for t in range(1, T):
        d = win_int[t].astype(np.int32) - ref
        on = d >= th_int
        off = d <= -th_int
        spikes[t, 0, on] = 1.0
        spikes[t, 1, off] = 1.0
        ref[on] += th_int[on]
        ref[off] -= th_int[off]

    return spikes


def spikes_to_snn_mlp_features(spikes):
    # (T, 2, N_CH) -> (T, 2*N_CH): ON a_x..g_z, then OFF a_x..g_z
    return spikes.reshape(spikes.shape[0], -1).astype(np.float32)


# ---------------------- Data (same split code as cnn/train_cnn.py) ----------------------
def load_and_split_takes():
    """Load every take and split per class into train/val/test BEFORE windowing.
    Same split seed and order as the CNN, so both models get the same takes.
    Returns {split: [(array, label, filename), ...]}."""
    if CHECKPOINT is not None:
        return load_manifest_takes(ROOT, CLASS_FOLDERS, FILTER, WINDOW, CHECKPOINT["split_ids"])
    if ARGS.split_manifest:
        split_ids = read_split_manifest(ARGS.split_manifest, CLASS_FOLDERS)
        return load_manifest_takes(ROOT, CLASS_FOLDERS, FILTER, WINDOW, split_ids)
    return split_takes(ROOT, CLASS_FOLDERS, FILTER, WINDOW, VAL_FRAC, TEST_FRAC,
                       SPLIT_SEED, ARGS.split_by_run)


def split_snapshot(takes):
    """Record the take IDs and fingerprint the filtered inputs in split order."""
    digest = hashlib.sha256()
    split_ids = {}
    for split, items in takes.items():
        split_ids[split] = []
        for data, label, name in items:
            take_id = f"{CLASS_FOLDERS[label]}/{name}"
            split_ids[split].append(take_id)
            digest.update(f"{split}:{take_id}:{len(data)}\n".encode())
            digest.update(np.asarray(data, dtype="<i4").tobytes())
    return split_ids, digest.hexdigest()


def make_windows(takes, stride=STRIDE, augment=False):
    """Cut WINDOW-sample windows every `stride` samples inside each take.
    augment=True (training split only): scale + noise each window."""
    xs, ys, names = [], [], []
    for x, label, name in takes:
        for start in range(0, x.shape[0] - WINDOW + 1, stride):
            xs.append(x[start:start + WINDOW])
            ys.append(label)
            names.append(f"{name}@{start}")
    if augment:
        xs = augment_windows(xs, np.random.RandomState(SEED), AUG_SCALE, AUG_NOISE)
    return xs, ys, names


class CachedFeatureDataset(Dataset):
    def __init__(self, windows, labels, names, th_int, name="dataset"):
        self.X = []
        self.Y = []
        self.samples = []

        print(f"\nPrecomputing {name} features into RAM...")

        for win, label, wname in tqdm(list(zip(windows, labels, names)),
                                      desc=f"Caching {name} features", unit="win"):
            spikes = window_to_spikes(win, th_int)
            features = spikes_to_snn_mlp_features(spikes)

            self.X.append(features)
            self.Y.append(label)
            self.samples.append((wname, label))

        self.X = np.asarray(self.X, dtype=np.float32)
        self.Y = np.asarray(self.Y, dtype=np.int64)

        print(f"{name} cached X shape:", self.X.shape)
        print(f"{name} cached Y shape:", self.Y.shape)

    def __len__(self):
        return len(self.Y)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.X[idx]).float()
        y = torch.tensor(self.Y[idx], dtype=torch.long)
        return x, y


def save_on_off_json(spikes, label, image_path, save_path):
    data = {
        "class_name": CLASS_FOLDERS[label],
        "window": str(image_path),
        "T": int(T),
        "channels": CHANNELS,
        "on_spikes": spikes[:, 0].astype(int).tolist(),
        "off_spikes": spikes[:, 1].astype(int).tolist(),
        "total_on_spikes": int(spikes[:, 0].sum()),
        "total_off_spikes": int(spikes[:, 1].sum()),
        "total_spikes": int(spikes.sum()),
    }

    with open(save_path, "w") as f:
        json.dump(data, f, indent=2)

    print("Saved ON/OFF spike JSON:", save_path)


def visualize_one_window_per_class(windows, labels, names, th_int):
    seen_labels = set()

    for win, label, path in zip(windows, labels, names):
        if label in seen_labels:
            continue

        seen_labels.add(label)

        spikes = window_to_spikes(win, th_int)

        class_name = CLASS_FOLDERS[label]
        safe_name = class_name.replace(" ", "_").lower()

        save_on_off_json(
            spikes=spikes,
            label=label,
            image_path=path,
            save_path=REPORTS_DIR / f"{safe_name}_on_off.json",
        )

        # Top: filtered signal per channel. Bottom: ON (up) / OFF (down) spikes per channel.
        fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        fig.suptitle(
            f"Delta ON/OFF Spike Raster | Class: {class_name}\n{path}",
            fontsize=11,
        )

        for c in range(N_CH):
            axes[0].plot(win[:, c] / max(th_int[c], 1), label=CHANNELS[c])
            on_t = np.where(spikes[:, 0, c] > 0)[0]
            off_t = np.where(spikes[:, 1, c] > 0)[0]
            axes[1].plot(on_t, np.full(len(on_t), 2 * c + 0.25), "|", color="tab:red")
            axes[1].plot(off_t, np.full(len(off_t), 2 * c - 0.25), "|", color="tab:blue")

        axes[0].set_ylabel("signal / threshold")
        axes[0].legend(fontsize=7, ncol=N_CH)
        axes[1].set_yticks([2 * c for c in range(N_CH)])
        axes[1].set_yticklabels(CHANNELS)
        axes[1].set_xlabel("time step (sample)")
        axes[1].set_title(f"ON (red) / OFF (blue), total spikes = {int(spikes.sum())}")

        plt.tight_layout(rect=[0, 0, 1, 0.92])

        save_path = PLOTS_DIR / f"{safe_name}_on_off_timeline.png"
        plt.savefig(save_path, dpi=200, bbox_inches="tight")

        plt.show()
        plt.close()

        print(f"Saved visualization for class '{class_name}' ->", save_path)


class CableMLP(nn.Module):
    def __init__(self, input_size=N_FEATURES * T, num_classes=4):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(
        self,
        x,
        return_spike_stats=False,
        early_exit=False,
        confidence_threshold=0.90,
    ):
        x = x.reshape(x.size(0), -1)
        logits = self.net(x)

        if return_spike_stats:
            dummy_spikes = {
                "layer1": torch.zeros(x.size(0), device=x.device),
                "layer2": torch.zeros(x.size(0), device=x.device),
                "layer3": torch.zeros(x.size(0), device=x.device),
            }
            return logits, dummy_spikes, 1

        return logits


class CableSNNMLP(nn.Module):
    def __init__(
        self,
        input_size=N_FEATURES,
        hidden1=64,
        hidden2=32,
        num_classes=4,
        beta=0.9,
    ):
        super().__init__()

        spike_grad = surrogate.fast_sigmoid()

        self.fc1 = nn.Linear(input_size, hidden1)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=spike_grad)

        self.fc2 = nn.Linear(hidden1, hidden2)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=spike_grad)

        self.fc3 = nn.Linear(hidden2, num_classes)
        self.lif3 = snn.Leaky(beta=beta, spike_grad=spike_grad)

    def forward(
        self,
        x,
        return_spike_stats=False,
        early_exit=False,
        confidence_threshold=0.90,
    ):
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        mem3 = self.lif3.init_leaky()

        logits_sum = 0
        steps_used = 0

        layer_spikes = {
            "layer1": torch.zeros(x.size(0), device=x.device),
            "layer2": torch.zeros(x.size(0), device=x.device),
            "layer3": torch.zeros(x.size(0), device=x.device),
        }

        T_steps = x.size(1)

        for t in range(T_steps):
            cur1 = self.fc1(x[:, t, :])
            spk1, mem1 = self.lif1(cur1, mem1)

            cur2 = self.fc2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)

            cur3 = self.fc3(spk2)
            spk3, mem3 = self.lif3(cur3, mem3)

            # Train using final membrane potential as class score
            logits_sum += mem3
            steps_used += 1

            layer_spikes["layer1"] += spk1.sum(dim=1)
            layer_spikes["layer2"] += spk2.sum(dim=1)
            layer_spikes["layer3"] += spk3.sum(dim=1)

            if early_exit:
                logits_avg_now = logits_sum / steps_used
                probs = torch.softmax(logits_avg_now, dim=1)
                max_conf = probs.max(dim=1).values

                if torch.all(max_conf >= confidence_threshold):
                    break

        logits_avg = logits_sum / steps_used

        if return_spike_stats:
            return logits_avg, layer_spikes, steps_used

        return logits_avg


def plot_accuracy(train_accs, val_accs, save_path=None):
    epochs = np.arange(1, len(train_accs) + 1)

    plt.figure(figsize=(8, 5))

    plt.plot(
        epochs,
        train_accs,
        marker="o",
        linewidth=2,
        label="Train Accuracy",
    )

    plt.plot(
        epochs,
        val_accs,
        marker="o",
        linewidth=2,
        label="Validation Accuracy",
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.xticks(epochs)

    plt.title(
        f"{MODEL_TYPE.upper()} snn_mlp Accuracy\n"
        f"T={T}, delta threshold={DELTA_THRESHOLD} std"
    )

    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=200)

    plt.show()
    plt.close()


def export_fpga_weights(model, save_dir, th_int, scale=128):
    save_dir.mkdir(parents=True, exist_ok=True)

    def q_int16(arr):
        quantized = np.round(arr * scale)
        limits = np.iinfo(np.int16)
        if not np.all(np.isfinite(quantized)) or np.any((quantized < limits.min) | (quantized > limits.max)):
            raise ValueError("Selected weights do not fit in the FPGA's int16 format")
        return quantized.astype(np.int16)

    if MODEL_TYPE == "snn":
        layers = {
            "fc1_w": model.fc1.weight.detach().cpu().numpy(),
            "fc1_b": model.fc1.bias.detach().cpu().numpy(),
            "fc2_w": model.fc2.weight.detach().cpu().numpy(),
            "fc2_b": model.fc2.bias.detach().cpu().numpy(),
            "fc3_w": model.fc3.weight.detach().cpu().numpy(),
            "fc3_b": model.fc3.bias.detach().cpu().numpy(),
        }
    else:
        layers = {
            "mlp_fc1_w": model.net[0].weight.detach().cpu().numpy(),
            "mlp_fc1_b": model.net[0].bias.detach().cpu().numpy(),
            "mlp_fc2_w": model.net[2].weight.detach().cpu().numpy(),
            "mlp_fc2_b": model.net[2].bias.detach().cpu().numpy(),
            "mlp_fc3_w": model.net[4].weight.detach().cpu().numpy(),
            "mlp_fc3_b": model.net[4].bias.detach().cpu().numpy(),
        }

    for name, arr in layers.items():
        np.save(save_dir / f"{name}_float.npy", arr)
        np.save(save_dir / f"{name}_int16.npy", q_int16(arr))

    header_path = save_dir / "fpga_weights.h"

    with open(header_path, "w") as f:
        f.write("#ifndef FPGA_WEIGHTS_H\n")
        f.write("#define FPGA_WEIGHTS_H\n\n")
        f.write("#include <stdint.h>\n\n")
        f.write(f"#define WEIGHT_SCALE {scale}\n")
        f.write(f"#define SNN_BETA_Q15 {round(BETA * (1 << 15))}\n")
        f.write(f"#define T_STEPS {T}\n")
        f.write(f"#define WINDOW {WINDOW}\n")
        f.write(f"#define N_CH {N_CH}\n")
        f.write(f"#define N_FEATURES {N_FEATURES}\n")
        f.write("#define HIDDEN1 64\n")
        f.write("#define HIDDEN2 32\n")
        f.write(f"#define NUM_CLASSES {len(CLASS_FOLDERS)}\n\n")

        # Encoder constants for the HLS delta encoder (single source: this script).
        # Input order: int16[WINDOW][N_CH], channels a_x a_y a_z g_x g_y g_z (filtered, raw units).
        # Feature order per step: ON ch0..ch5, then OFF ch0..ch5. A spike enters fc1 as WEIGHT_SCALE.
        f.write(f"// delta-encoder thresholds in raw sensor units ({DELTA_THRESHOLD} x training std)\n")
        f.write(f"static const int16_t enc_th[{N_CH}] = {{{', '.join(str(int(v)) for v in th_int)}}};\n\n")

        for name, arr in layers.items():
            q = q_int16(arr)

            if q.ndim == 2:
                rows, cols = q.shape
                f.write(f"static const int16_t {name}[{rows}][{cols}] = {{\n")
                for r in range(rows):
                    row = ", ".join(str(int(v)) for v in q[r])
                    f.write(f"    {{{row}}},\n")
                f.write("};\n\n")

            elif q.ndim == 1:
                size = q.shape[0]
                values = ", ".join(str(int(v)) for v in q)
                f.write(f"static const int16_t {name}[{size}] = {{{values}}};\n\n")

        f.write("#endif\n")

    print("Saved FPGA weights to:", save_dir)
    print("Saved FPGA C header:", header_path)


def write_run_info(th_int):
    with open(OUT_DIR / "run_info.txt", "w") as f:
        f.write(f"root={ROOT}\n")
        f.write(f"classes={CLASS_FOLDERS}\n")
        f.write(f"include_idle={INCLUDE_IDLE}\n")
        f.write(f"channels={CHANNELS}\n")
        f.write(f"filter={FILTER}\n")
        f.write(f"window={WINDOW} stride={STRIDE}\n")
        f.write(f"augment={AUGMENT} aug_stride={AUG_STRIDE} aug_scale={AUG_SCALE} aug_noise={AUG_NOISE}\n")
        if ARGS.split_manifest or CHECKPOINT is not None:
            f.write("splits=grouped takes, see reports/split.json\n")
        else:
            f.write(f"splits=per class by {'run' if ARGS.split_by_run else 'take'}, "
                    f"val={VAL_FRAC} test={TEST_FRAC}, seed={SPLIT_SEED}\n")
        f.write(f"torch={torch.__version__}\n")
        f.write(f"T={T}\n")
        f.write(f"delta_threshold_std={DELTA_THRESHOLD}\n")
        f.write(f"delta_threshold_raw={[int(v) for v in th_int]}\n")
        f.write(f"beta={BETA}\n")
        f.write(f"n_features_per_timestep={N_FEATURES}\n")
        f.write(f"input_shape=[{T}, {N_FEATURES}]\n")
        f.write(f"model_type={MODEL_TYPE}\n")
        f.write(f"feature_type={FEATURE_TYPE_NAME}\n")
        f.write(f"subset_size={SUBSET_SIZE}\n")
        f.write(f"batch_size={BATCH_SIZE}\n")
        f.write(f"epochs={EPOCHS}\n")
        f.write(f"lr={LR}\n")
        f.write(f"seed={SEED}\n")
        f.write(f"architecture={ARCHITECTURE_NAME}\n")
        f.write(f"spike_penalty_weight={SPIKE_PENALTY_WEIGHT}\n")
        f.write(f"early_exit_confidence={EARLY_EXIT_CONFIDENCE}\n")
        f.write("validation_early_exit=False\n")
        f.write(f"device={DEVICE}\n")
        f.write("output_lif_layer=True\n")
        f.write("loss_output=mean_lif3_membrane_potential\n")
        f.write("spike_penalty_layers=lif1,lif2,lif3\n")


def save_outputs(
    model,
    optimizer,
    train_accs,
    val_accs,
    train_losses,
    avg_val_steps_list,
    th_int,
    selection,
):
    history = {
        "model_type": MODEL_TYPE,
        "feature_type": FEATURE_TYPE_NAME,
        "channels": CHANNELS,
        "delta_threshold_std": DELTA_THRESHOLD,
        "beta": BETA,
        "delta_threshold_raw": [int(v) for v in th_int],
        "n_features_per_timestep": N_FEATURES,
        "input_shape": [T, N_FEATURES],
        "train_acc": train_accs,
        "val_acc": val_accs,
        "train_ce_loss": train_losses,
        "avg_val_steps": avg_val_steps_list,
        "T": T,
        "architecture": ARCHITECTURE_NAME,
        "spike_penalty_weight": SPIKE_PENALTY_WEIGHT,
        "early_exit_confidence": EARLY_EXIT_CONFIDENCE,
        "output_lif_layer": True,
        "loss_output": "mean_lif3_membrane_potential",
        "spike_penalty_layers": ["lif1", "lif2", "lif3"],
    }

    with open(REPORTS_DIR / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    with open(REPORTS_DIR / "history.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "epoch",
                "train_ce_loss",
                "train_acc",
                "val_acc",
                "avg_val_steps",
            ]
        )

        for i, (loss, ta, va, steps) in enumerate(
            zip(train_losses, train_accs, val_accs, avg_val_steps_list),
            start=1,
        ):
            writer.writerow([i, loss, ta, va, steps])

    write_run_info(th_int)
    torch.save(
        model.state_dict(),
        MODELS_DIR / "snn_mlp_dict.pt",
    )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "run_settings": SETTINGS,
            "data_root": str(ROOT),
            **selection,
            "class_folders": CLASS_FOLDERS,
            "model_type": MODEL_TYPE,
            "feature_type": FEATURE_TYPE_NAME,
            "channels": CHANNELS,
            "window": WINDOW,
            "T": T,
            "delta_threshold_std": DELTA_THRESHOLD,
            "delta_threshold_raw": [int(v) for v in th_int],
            "n_features_per_timestep": N_FEATURES,
            "input_shape": [T, N_FEATURES],
            "architecture": ARCHITECTURE_NAME,
            "seed": SEED,
            "train_accs": train_accs,
            "val_accs": val_accs,
            "train_losses": train_losses,
            "avg_val_steps": avg_val_steps_list,
            "output_lif_layer": True,
            "loss_output": "mean_lif3_membrane_potential",
            "spike_penalty_layers": ["lif1", "lif2", "lif3"],
        },
        MODELS_DIR / "snn_mlp_checkpoint.pt",
    )

    if not ARGS.validation_only:
        export_fpga_weights(model, MODELS_DIR / "fpga_export", th_int)

    print("\nSaved outputs to:", OUT_DIR)


def make_model():
    if MODEL_TYPE == "snn":
        return CableSNNMLP(input_size=N_FEATURES, num_classes=len(CLASS_FOLDERS), beta=BETA).to(DEVICE)
    if MODEL_TYPE == "mlp":
        return CableMLP(input_size=N_FEATURES * T, num_classes=len(CLASS_FOLDERS)).to(DEVICE)
    raise ValueError("MODEL_TYPE must be 'snn' or 'mlp'")


def train():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # Split by take first (same takes as the CNN), then cut windows.
    takes = load_and_split_takes()
    if min(len(t) for t in takes.values()) == 0:
        raise RuntimeError(f"Empty split. Check that {ROOT} has the class folders with take CSVs.")
    split_ids, data_sha256 = split_snapshot(takes)
    (REPORTS_DIR / "split.json").write_text(json.dumps(split_ids, indent=2) + "\n")
    if ARGS.split_manifest:
        shutil.copyfile(ARGS.split_manifest, REPORTS_DIR / "split_manifest.csv")

    if CHECKPOINT is not None:
        if data_sha256 != CHECKPOINT["data_sha256"]:
            raise ValueError("Recorded inputs differ from the selected checkpoint's data snapshot")
        th_int = np.asarray(CHECKPOINT["delta_threshold_raw"], dtype=np.int32)
        model = make_model()
        model.load_state_dict(CHECKPOINT["model_state_dict"])
        save_test_results(model, make_windows(takes["test"]), th_int,
                          CHECKPOINT["best_epoch"], CHECKPOINT["best_val_acc"])
        write_run_info(th_int)
        torch.save(model.state_dict(), MODELS_DIR / "snn_mlp_dict.pt")
        shutil.copyfile(ARGS.evaluate_checkpoint, MODELS_DIR / "snn_mlp_checkpoint.pt")
        export_fpga_weights(model, MODELS_DIR / "fpga_export", th_int)
        return

    # Encoder thresholds from the training takes only (raw units, integer for the HLS)
    train_samples = np.concatenate([t[0] for t in takes["train"]], axis=0)
    ch_std = train_samples.astype(np.float64).std(axis=0)
    thresholds = np.maximum(1, np.round(DELTA_THRESHOLD * ch_std))
    if not np.all(np.isfinite(thresholds)) or np.any(thresholds > np.iinfo(np.int16).max):
        raise ValueError("Encoder thresholds must fit in the FPGA's positive int16 format")
    th_int = thresholds.astype(np.int32)
    print("Delta thresholds (raw units):", dict(zip(CHANNELS, th_int.tolist())))

    win_train = make_windows(takes["train"], AUG_STRIDE if AUGMENT else STRIDE, AUGMENT)
    print(f"Training windows: {len(win_train[0])} ({'augmented' if AUGMENT else 'real only'})")
    win_val = make_windows(takes["val"])
    if not ARGS.validation_only:
        visualize_one_window_per_class(*win_train, th_int)

    print("Train samples:", len(win_train[0]))
    print("Val samples:", len(win_val[0]))

    train_set = CachedFeatureDataset(*win_train, th_int, name="train")
    val_set = CachedFeatureDataset(*win_val, th_int, name="val")
    print(f"Input spikes per window (train): {train_set.X.sum(axis=(1, 2)).mean():.1f} "
          f"of {T * N_FEATURES} possible")

    train_loader = DataLoader(
        train_set,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_set,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    model = make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    train_accs = []
    val_accs = []
    train_losses = []
    avg_val_steps_list = []

    # Best epoch by validation accuracy (used for test, saving and FPGA export)
    best_val_acc = -1.0
    best_epoch = 0
    best_state = None
    best_optimizer_state = None

    for epoch in range(EPOCHS):
        model.train()

        train_loss = 0.0
        train_correct = 0
        train_total = 0

        epoch_l1_spikes = 0.0
        epoch_l2_spikes = 0.0
        epoch_l3_spikes = 0.0
        epoch_total_layer_spikes = 0.0
        epoch_samples = 0

        for batch_idx, (x, y) in enumerate(train_loader):
            x = x.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)

            logits, layer_spikes, steps_used = model(
                x,
                return_spike_stats=True,
                early_exit=False,
            )

            ce_loss = criterion(logits, y)

            l1_spikes_per_image = layer_spikes["layer1"]
            l2_spikes_per_image = layer_spikes["layer2"]
            l3_spikes_per_image = layer_spikes["layer3"]

            total_layer_spikes_per_image = (
                l1_spikes_per_image
                + l2_spikes_per_image
                + l3_spikes_per_image
            )

            if MODEL_TYPE == "snn":
                spike_penalty = (
                    SPIKE_PENALTY_WEIGHT
                    * total_layer_spikes_per_image.mean()
                )
            else:
                spike_penalty = torch.tensor(0.0, device=DEVICE)

            loss = ce_loss + spike_penalty

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += ce_loss.item() * x.size(0)

            pred = logits.argmax(dim=1)
            train_correct += (pred == y).sum().item()
            train_total += y.size(0)

            batch_size = x.size(0)

            epoch_l1_spikes += l1_spikes_per_image.sum().item()
            epoch_l2_spikes += l2_spikes_per_image.sum().item()
            epoch_l3_spikes += l3_spikes_per_image.sum().item()
            epoch_total_layer_spikes += total_layer_spikes_per_image.sum().item()
            epoch_samples += batch_size

            if batch_idx % 100 == 0:
                input_nonzero = (x > 0).float().sum(dim=(1, 2)).mean().item()
                input_density = 100.0 * input_nonzero / (T * N_FEATURES)

                print(
                    f"Epoch {epoch + 1:02d}/{EPOCHS} "
                    f"batch {batch_idx}/{len(train_loader)} | "
                    f"ce_loss={ce_loss.item():.4f} | "
                    f"spike_penalty={spike_penalty.item():.6f} | "
                    f"loss={loss.item():.4f} | "
                    f"input_nonzero/img={input_nonzero:.1f}/{T * N_FEATURES} | "
                    f"input_density={input_density:.2f}% | "
                    f"L1/img={l1_spikes_per_image.mean().item():.1f} | "
                    f"L2/img={l2_spikes_per_image.mean().item():.1f} | "
                    f"L3/img={l3_spikes_per_image.mean().item():.1f}"
                )

        train_acc = train_correct / train_total
        train_loss = train_loss / train_total

        avg_l1_spikes = epoch_l1_spikes / epoch_samples
        avg_l2_spikes = epoch_l2_spikes / epoch_samples
        avg_l3_spikes = epoch_l3_spikes / epoch_samples
        avg_total_layer_spikes = epoch_total_layer_spikes / epoch_samples

        model.eval()

        val_correct = 0
        val_total = 0
        val_steps_used = 0

        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(DEVICE, non_blocking=True)
                y = y.to(DEVICE, non_blocking=True)

                logits, _, steps_used = model(
                    x,
                    return_spike_stats=True,
                    early_exit=False,
                )

                pred = logits.argmax(dim=1)

                val_correct += (pred == y).sum().item()
                val_total += y.size(0)
                val_steps_used += steps_used * x.size(0)

        val_acc = val_correct / val_total
        avg_val_steps = val_steps_used / val_total

        train_accs.append(train_acc)
        val_accs.append(val_acc)
        train_losses.append(train_loss)
        avg_val_steps_list.append(avg_val_steps)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())
            best_optimizer_state = copy.deepcopy(optimizer.state_dict())

        max_steps = T if MODEL_TYPE == "snn" else 1

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} DONE | "
            f"ce_loss={train_loss:.4f} | "
            f"train_acc={train_acc:.4f} | "
            f"val_acc={val_acc:.4f} | "
            f"avg_val_steps={avg_val_steps:.2f}/{max_steps} | "
            f"avg_L1/img={avg_l1_spikes:.1f} | "
            f"avg_L2/img={avg_l2_spikes:.1f} | "
            f"avg_L3/img={avg_l3_spikes:.1f} | "
            f"avg_total_layer/img={avg_total_layer_spikes:.1f}"
        )

    # Go back to the best epoch before testing, saving and exporting
    model.load_state_dict(best_state)
    optimizer.load_state_dict(best_optimizer_state)
    print(f"\nUsing best epoch {best_epoch} (val_acc={best_val_acc:.4f})")

    selection = {
        "split_ids": split_ids,
        "data_sha256": data_sha256,
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
    }
    if ARGS.validation_only:
        confusion, _, _, spikes = evaluate_windows(model, val_set)
        axis_counts = val_set.X.sum(axis=1)
        input_by_axis = (axis_counts[:, :N_CH] + axis_counts[:, N_CH:]).mean(axis=0)
        report = {
            **SETTINGS,
            "classes": CLASS_FOLDERS,
            "data_sha256": data_sha256,
            "best_epoch": best_epoch,
            "val_accuracy": float(confusion.trace() / confusion.sum()),
            "n_val_windows": len(val_set),
            "input_spikes_by_axis": dict(zip(CHANNELS, input_by_axis.tolist())),
            **window_metrics(confusion, spikes),
        }
        (REPORTS_DIR / "validation_results.json").write_text(json.dumps(report, indent=2) + "\n")
    else:
        save_test_results(model, make_windows(takes["test"]), th_int, best_epoch, best_val_acc)

    plot_accuracy(train_accs, val_accs, PLOTS_DIR / "accuracy_vs_epoch.png")
    save_outputs(model, optimizer, train_accs, val_accs, train_losses,
                 avg_val_steps_list, th_int, selection)

    if ARGS.output_dir is None:
        shutil.copytree(OUT_DIR, RESULTS_DIR / "train", dirs_exist_ok=True)
        print(f"Copied this run to: {RESULTS_DIR / 'train'}")


def evaluate_windows(model, dataset):
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    n_cls = len(CLASS_FOLDERS)
    confusion = np.zeros((n_cls, n_cls), dtype=np.int64)   # rows=true, cols=pred

    test_preds, test_logits, test_spikes = [], [], []
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            logits, layer_spikes, _ = model(x.to(DEVICE), return_spike_stats=True, early_exit=False)
            preds = logits.argmax(dim=1).cpu().tolist()
            for label, pred in zip(y.tolist(), preds):
                confusion[label, pred] += 1
            test_preds += preds
            test_logits += logits.cpu().tolist()
            # Spikes per window over all T steps: input (encoder) and each LIF layer
            n_in = x.sum(dim=(1, 2)).cpu().tolist()
            l1, l2, l3 = (layer_spikes[k].cpu().tolist() for k in ("layer1", "layer2", "layer3"))
            test_spikes += list(zip(n_in, l1, l2, l3))
    return confusion, test_preds, test_logits, test_spikes


def window_metrics(confusion, spikes):
    true_counts = confusion.sum(axis=1)
    denominator = true_counts + confusion.sum(axis=0)
    f1 = np.divide(2 * confusion.diagonal(), denominator,
                   out=np.zeros(len(CLASS_FOLDERS), dtype=float), where=denominator > 0)
    idle_error = None
    if "idle" in CLASS_FOLDERS:
        idle = CLASS_FOLDERS.index("idle")
        if true_counts[idle]:
            idle_error = float(1 - confusion[idle, idle] / true_counts[idle])
    return {
        "macro_f1": float(f1.mean()),
        "idle_false_gesture_rate": idle_error,
        "spikes_per_window": dict(zip(("input", "layer1", "layer2", "layer3"),
                                       np.mean(spikes, axis=0).tolist())),
        "confusion": confusion.tolist(),
    }


def save_test_results(model, win_test, th_int, best_epoch, best_val_acc):
    # Software reference for the FPGA, evaluated after checkpoint selection.
    test_set = CachedFeatureDataset(*win_test, th_int, name="test")
    confusion, test_preds, test_logits, test_spikes = evaluate_windows(model, test_set)

    # Spike activity per test window (same order as test_vectors.txt)
    with open(REPORTS_DIR / "test_spikes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "label", "pred", "input", "layer1", "layer2", "layer3"])
        for i, ((n_in, s1, s2, s3), label, pred) in enumerate(zip(test_spikes, win_test[1], test_preds)):
            w.writerow([i, int(label), int(pred), int(n_in), int(s1), int(s2), int(s3)])
    print(f"[EXPORT] spike counts -> {REPORTS_DIR / 'test_spikes.csv'}")

    # Test vectors for the HLS testbench (same format as cnn/train_cnn.py): one line per window
    # label python_pred logit0..logitC-1 (mean over T) then WINDOW*N_CH raw int16 samples
    with open(REPORTS_DIR / "test_vectors.txt", "w") as f:
        for win, label, pred, lg in zip(win_test[0], win_test[1], test_preds, test_logits):
            vals = [str(int(label)), str(int(pred))] + [f"{v:.6f}" for v in lg]
            vals += [str(int(v)) for v in np.asarray(win).reshape(-1)]
            f.write(" ".join(vals) + "\n")
    print(f"[EXPORT] {len(test_preds)} test vectors -> {REPORTS_DIR / 'test_vectors.txt'}")

    test_acc = np.trace(confusion) / confusion.sum()
    lines = [f"Test accuracy: {test_acc:.4f} ({np.trace(confusion)}/{confusion.sum()})",
             f"Best epoch: {best_epoch} of {EPOCHS} (val_acc={best_val_acc:.4f})", ""]
    for i, label in enumerate(CLASS_FOLDERS):
        count = confusion[i].sum()
        score = f"{confusion[i, i] / count:.4f}" if count else "no test windows"
        lines.append(f"{label}: {score}")
    lines += ["", "Confusion matrix (rows=true, cols=pred)", str(confusion)]
    print("\n" + "\n".join(lines))
    (REPORTS_DIR / "test_results.txt").write_text("\n".join(lines) + "\n")
    # Same numbers for results/collect.py
    (REPORTS_DIR / "test_results.json").write_text(json.dumps({
        "model": "snn", "filter": FILTER, "seed": SEED, "classes": CLASS_FOLDERS,
        "test_accuracy": float(test_acc),
        **window_metrics(confusion, test_spikes),
        "best_epoch": int(best_epoch), "best_val_acc": float(best_val_acc),
        "n_test_windows": int(confusion.sum()),
    }, indent=2) + "\n")


if __name__ == "__main__":
    print("Device:", DEVICE)
    print("Model type:", MODEL_TYPE)
    print("Temporal steps T:", T)
    print("Channels:", CHANNELS)
    print("Features per timestep:", N_FEATURES)
    print("Input shape per sample:", [T, N_FEATURES])
    print("Architecture:", ARCHITECTURE_NAME)
    print("Feature type:", FEATURE_TYPE_NAME)
    print("Training data from:", ROOT)
    print("Saving outputs to:", OUT_DIR)
    train()
