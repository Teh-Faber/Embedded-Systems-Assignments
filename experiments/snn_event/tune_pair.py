"""Tune baseline and event SNNs on the same FIR data, then evaluate the winners.

Run in the existing event worktree. A sweep selects checkpoints using validation
only. Grouped folds select settings for a final run on the original split.
"""

import argparse
from contextlib import contextmanager
import csv
from dataclasses import asdict, dataclass, fields, replace
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import snntorch as snn
from snntorch import surrogate
import torch
from torch import nn

from data import BASE_MODEL, CLASSES, IDLE, REPO, baseline_settings, encode
from grouped_validation import fold_manifests
from train_event import DECAY_SCALE, LOSS_SCALE, WEIGHT_SCALE, EventSNN, fixed_point, predictions, quantize

sys.path.insert(0, str(REPO / "filters"))
from split_manifest import read_split_manifest
from take_loader import augment_windows, load_class_takes, load_manifest_takes


EVAL_STRIDE = 10
BATCH_SIZE = 32
STRETCH_COPIES = 2
VARIANTS = ("base", "event")
AUGMENTATION = {"off": (0.0, 0.0), "mild": (0.05, 0.01), "original": (0.10, 0.02)}
SWEEPS = {
    "stride": (10, 2),
    "delta_threshold": (0.35, 0.50, 0.65),
    "beta": (0.80, 0.90, 0.95),
    "lr": (0.0005, 0.001, 0.002),
    "augmentation": tuple(AUGMENTATION),
    "time_stretch": (0.0, 0.15, 0.30),
}


@dataclass(frozen=True)
class Settings:
    stride: int = 10
    delta_threshold: float = 0.50
    beta: float = 0.90
    lr: float = 0.001
    augmentation: str = "off"
    time_stretch: float = 0.0

    def __post_init__(self):
        if self.stride < 1 or self.augmentation not in AUGMENTATION:
            raise ValueError("Use a positive stride and off, mild or original augmentation.")
        if not (np.isfinite(self.delta_threshold) and self.delta_threshold > 0
                and np.isfinite(self.lr) and self.lr > 0 and 0 <= self.beta <= 1):
            raise ValueError("Use positive finite thresholds and LR and beta in [0, 1].")
        if not 0 <= self.time_stretch < 1:
            raise ValueError("Time stretch must be a fraction in [0, 1).")


@dataclass(frozen=True)
class TrainingSplit:
    takes: list
    validation: tuple
    budget: int
    train_std: np.ndarray


class BaselineSNN(nn.Module):
    """The CableSNNMLP FC/LIF architecture and mean-membrane readout."""

    def __init__(self, beta):
        super().__init__()
        spike_grad = surrogate.fast_sigmoid()
        self.fc1 = nn.Linear(12, 64)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=spike_grad)
        self.fc2 = nn.Linear(64, 32)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=spike_grad)
        self.fc3 = nn.Linear(32, len(CLASSES))
        self.lif3 = snn.Leaky(beta=beta, spike_grad=spike_grad)

    def forward(self, encoded):
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        mem3 = self.lif3.init_leaky()
        logits = 0
        for current in self.fc1(encoded).unbind(dim=1):
            spk1, mem1 = self.lif1(current, mem1)
            spk2, mem2 = self.lif2(self.fc2(spk1), mem2)
            _, mem3 = self.lif3(self.fc3(spk2), mem3)
            logits = logits + mem3
        return logits / encoded.shape[1]


def baseline_fixed_point(encoded, model, beta):
    """Mirror the baseline HLS integer weights, delayed reset and summed logits."""
    layers = (model.fc1, model.fc2, model.fc3)
    parameters = []
    for layer in layers:
        pair = [np.rint(p.detach().cpu().numpy() * WEIGHT_SCALE) for p in (layer.weight, layer.bias)]
        if any(np.any((p < -32768) | (p > 32767) | ~np.isfinite(p)) for p in pair):
            raise ValueError("Baseline weights must fit the HLS int16 format.")
        parameters.append(tuple(p.astype(np.int32) for p in pair))
    membrane = [np.zeros((len(encoded), layer.out_features), dtype=np.int64) for layer in layers]
    logits = np.zeros_like(membrane[-1])
    beta_q15 = round(beta * DECAY_SCALE)
    for frame in encoded.transpose(1, 0, 2):
        spikes = frame
        for i, (weight, bias) in enumerate(parameters):
            previous = membrane[i]
            current = spikes.astype(np.int32) @ weight.T + bias
            leaked = (previous * beta_q15 + DECAY_SCALE // 2) >> 15
            membrane[i] = leaked + current - (previous > WEIGHT_SCALE) * WEIGHT_SCALE
            spikes = membrane[i] > WEIGHT_SCALE
        logits += membrane[-1]
    return logits.astype(np.int32).argmax(axis=1)


def fixed_predictions(variant, model, encoded, beta):
    if variant == "base":
        return baseline_fixed_point(encoded, model, beta)
    decay = np.floor(beta ** np.arange(encoded.shape[1]) * DECAY_SCALE + 0.5).astype(np.int64)
    return fixed_point(encoded, quantize(model), decay)[0]


def read_takes(root, manifest, window, filter_kind="fir"):
    # filter_kind: raw, fir or iir input (take_loader.py), applied before encoding
    if manifest:
        split_ids = read_split_manifest(manifest, CLASSES)
        return load_manifest_takes(root, CLASSES, filter_kind, window, split_ids)

    split_ids = json.loads((BASE_MODEL / "reports" / "split.json").read_text(encoding="utf-8"))
    takes = {
        f"{name}/{take['name']}": (take["data"], label, take["name"])
        for label, name in enumerate(CLASSES) for take in load_class_takes(root, name, filter_kind)
    }
    all_ids = [item for name in ("train", "val", "test") for item in split_ids[name]]
    if len(all_ids) != len(set(all_ids)) or set(all_ids) - takes.keys():
        raise ValueError("The saved take split contains duplicates or is missing from this dataset.")
    return {name: [takes[item] for item in split_ids[name]] for name in ("train", "val", "test")}


@contextmanager
def recordings_root(args):
    if args.data_root:
        yield args.data_root
        return
    with TemporaryDirectory(prefix="snn-tuning-") as temp:
        with ZipFile(REPO / "data.zip") as archive:
            archive.extractall(temp)
        yield Path(temp) / "data" / "imu"


def load_takes(args):
    window = baseline_settings().window
    with recordings_root(args) as root:
        takes = read_takes(root, args.split_manifest, window, args.filter)

    digest = hashlib.sha256()
    for split, rows in takes.items():
        if {label for _, label, _ in rows} != set(range(len(CLASSES))):
            raise ValueError(f"{split} must contain all five classes.")
        for samples, label, name in rows:
            if len(samples) < window or np.any((samples < -32768) | (samples > 32767)):
                raise ValueError(f"{name}: expected at least {window} int16 samples.")
            digest.update(f"{split}/{label}/{name}/{len(samples)}\n".encode("utf-8"))
            digest.update(np.asarray(samples, dtype="<i2").tobytes())
    return takes, window, digest.hexdigest()


def windows(takes, size, stride):
    data, labels = [], []
    for samples, label, _ in takes:
        for start in range(0, len(samples) - size + 1, stride):
            data.append(samples[start:start + size])
            labels.append(label)
    return np.asarray(data, dtype=np.int16), np.asarray(labels, dtype=np.int64)


def stretch_take(samples, size, factor):
    """Resample each channel, then pad short takes with their last sample."""
    length = max(2, round(len(samples) * factor))
    source = np.arange(len(samples))
    target = np.linspace(0, len(samples) - 1, length)
    stretched = np.column_stack([np.interp(target, source, channel) for channel in samples.T])
    if length < size:
        stretched = np.pad(stretched, ((0, size - length), (0, 0)), mode="edge")
    return np.rint(stretched).astype(samples.dtype)


def training_windows(takes, size, settings, seed):
    if settings.time_stretch:
        rng = np.random.default_rng((seed, 1))
        amount = settings.time_stretch
        copies = [
            (stretch_take(samples, size, rng.uniform(1 - amount, 1 + amount)), label, name)
            for samples, label, name in takes for _ in range(STRETCH_COPIES)
        ]
        takes = takes + copies
    return windows(takes, size, settings.stride)


def prepare_training_split(takes, size):
    train = takes["train"]
    budget = sum(1 + (len(samples) - size) // EVAL_STRIDE for samples, _, _ in train)
    train_std = np.concatenate([samples for samples, _, _ in train]).std(axis=0)
    return TrainingSplit(train, windows(takes["val"], size, EVAL_STRIDE), budget, train_std)


def metrics(labels, predicted):
    confusion = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    np.add.at(confusion, (labels, predicted), 1)
    recall = confusion.diagonal() / confusion.sum(axis=1)
    gestures = labels != IDLE
    return {
        "accuracy": float(np.mean(labels == predicted)),
        "balanced_accuracy": float(recall.mean()),
        "gesture_accuracy": float(np.mean(labels[gestures] == predicted[gestures])),
        "idle_recall": float(recall[IDLE]),
        "gesture_to_idle": int(confusion[:IDLE, IDLE].sum()),
        "idle_to_gesture": int(confusion[IDLE, :IDLE].sum()),
        "confusion": confusion.tolist(),
    }


def thresholds_for(train_std, factor):
    thresholds = np.maximum(1, np.rint(train_std * factor))
    if np.any(~np.isfinite(thresholds) | (thresholds > 32767)):
        raise ValueError("Encoder thresholds must fit in positive int16.")
    return thresholds.astype(np.int32)


def train_trial(variant, settings, seed, epochs, budget, train, val, train_std, device):
    train_x, train_y = train
    thresholds = thresholds_for(train_std, settings.delta_threshold)
    if settings.augmentation != "off":
        scale, noise = AUGMENTATION[settings.augmentation]
        train_x = np.asarray(augment_windows(train_x, np.random.RandomState(seed), scale, noise), dtype=np.int16)
    x = torch.from_numpy(encode(train_x, thresholds)).float().to(device)
    y = torch.from_numpy(train_y).to(device)
    val_x, val_y = val
    val_encoded = encode(val_x, thresholds)

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = (BaselineSNN(settings.beta) if variant == "base" else EventSNN(settings.beta)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.lr)
    criterion = nn.CrossEntropyLoss()
    score_divisor = 1.0 if variant == "base" else LOSS_SCALE
    best_key = (-1.0, -1.0)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        indices = rng.choice(len(x), size=budget, replace=len(x) < budget)
        for start in range(0, budget, BATCH_SIZE):
            batch = indices[start:start + BATCH_SIZE]
            optimizer.zero_grad()
            loss = criterion(model(x[batch]) / score_divisor, y[batch])
            loss.backward()
            optimizer.step()

        model.eval()
        validation = metrics(val_y, fixed_predictions(variant, model, val_encoded, settings.beta))
        history.append(validation["balanced_accuracy"])
        key = (validation["balanced_accuracy"], validation["gesture_accuracy"])
        if key > best_key:
            best_key = key
            best_epoch = epoch
            best_metrics = validation
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        print(f"  epoch {epoch:3d}/{epochs}: val balanced accuracy {key[0]:.1%}", flush=True)
    return best_state, {
        "seed": seed, "settings": asdict(settings), "epochs": epochs, "best_epoch": best_epoch,
        "train_windows": len(x), "train_windows_per_epoch": budget, "thresholds": thresholds.tolist(),
        "validation": best_metrics, "validation_history": history,
    }


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def train_candidate(args, variant, settings, splits, size, device, output, index):
    reports = []
    for fold, split in enumerate(splits, start=1):
        for seed in args.seeds:
            train = training_windows(split.takes, size, settings, seed)
            label = f"fold {fold}, " if args.folds else ""
            print(f"{label}{variant} seed={seed}, {len(train[1])} candidate windows, {settings}", flush=True)
            state, report = train_trial(variant, settings, seed, args.epochs, split.budget,
                                        train, split.validation, split.train_std, device)
            if args.folds:
                report["fold"] = fold
            else:
                name = f"{variant}_{index + 1:02d}_s{seed}"
                report["checkpoint"] = f"{name}.pt"
                torch.save(state, output / report["checkpoint"])
                write_json(output / f"{name}.json", report)
            reports.append(report)
    return reports


def run_sweep(args, takes, size, digest, device):
    output = args.output_dir.resolve()
    start = {variant: Settings() for variant in args.variants}
    if args.from_sweep:
        previous = [json.loads((path / "ranking.json").read_text(encoding="utf-8"))
                    for path in args.from_sweep]
        if any(sweep["data_sha256"] != digest for sweep in previous):
            raise ValueError("A previous sweep used a different dataset or split.")
        keys = ("eval_stride", "window", "filter", "seeds", "epochs", "cross_validation")
        if any(sweep.get(key) != previous[0].get(key) for sweep in previous for key in keys):
            raise ValueError("Compare previous sweeps with the same window and training budgets.")
        for variant in args.variants:
            if any(not sweep["ranking"].get(variant) for sweep in previous):
                raise ValueError(f"Previous sweeps have no {variant} ranking. Select a matching --variant.")
            best = max((sweep["ranking"][variant][0] for sweep in previous),
                       key=lambda result: (result["val_balanced_mean"], result["val_gesture_mean"]))
            start[variant] = Settings(**best["settings"])
    overrides = {field.name: getattr(args, field.name) for field in fields(Settings)
                 if getattr(args, field.name) is not None}
    changes = [{}]
    if args.sweep:
        axis = args.sweep.replace("-", "_")
        cast = type(SWEEPS[axis][0])
        values = dict.fromkeys(cast(value) for value in (args.values or SWEEPS[axis]))
        changes = [{axis: value} for value in values]
    candidates = {variant: [replace(start[variant], **(overrides | change)) for change in changes]
                  for variant in args.variants}

    output.mkdir(parents=True, exist_ok=False)
    protocol = {
        "data_sha256": digest, "window": size, "filter": args.filter, "classes": CLASSES,
        "split": "grouped manifest" if args.split_manifest else "saved take split (pilot)",
        "eval_stride": EVAL_STRIDE, "sweep": args.sweep, "seeds": args.seeds, "epochs": args.epochs,
        "from_sweeps": [str(path) for path in args.from_sweep or []],
        "batch_size": BATCH_SIZE, "device": str(device), "torch": str(torch.__version__),
    }
    if args.folds:
        protocol["cross_validation"] = {"folds": args.folds, "seed": args.fold_seed}
    print(f"Split: {protocol['split']}. Data fingerprint: {digest}", flush=True)

    if args.folds:
        manifests = list(fold_manifests(args.split_manifest, output, args.folds, args.fold_seed))
        protocol["cross_validation"]["manifest_sha256"] = [
            hashlib.sha256(manifest.read_bytes()).hexdigest() for manifest in manifests
        ]
        splits = []
        with recordings_root(args) as root:
            for manifest in manifests:
                fold_takes = read_takes(root, manifest, size, args.filter)
                split = prepare_training_split(fold_takes, size)
                splits.append(split)
                print(f"{manifest.stem}: {len(split.validation[1])} validation windows, "
                      f"{split.budget} training windows per epoch.")
    else:
        split = prepare_training_split(takes, size)
        splits = [split]
        print(f"{args.filter.upper()} {size} samples. {len(split.validation[1])} validation windows. "
              f"{split.budget} training windows per epoch.")
    write_json(output / "protocol.json", protocol)

    ranking = {variant: [] for variant in args.variants}
    rows = []
    for index in range(len(changes)):
        for variant in args.variants:
            setting = candidates[variant][index]
            reports = train_candidate(args, variant, setting, splits, size, device, output, index)
            for report in reports:
                row = {
                    "model": variant, **report["settings"], "seed": report["seed"],
                    "best_epoch": report["best_epoch"], "train_windows": report["train_windows"],
                    "val_accuracy": report["validation"]["accuracy"],
                    "val_balanced_accuracy": report["validation"]["balanced_accuracy"],
                    "val_gesture_accuracy": report["validation"]["gesture_accuracy"],
                    "val_idle_recall": report["validation"]["idle_recall"],
                }
                if args.folds:
                    row["fold"] = report["fold"]
                rows.append(row)
            scores = [report["validation"]["balanced_accuracy"] for report in reports]
            if args.folds:
                scores = [mean(report["validation"]["balanced_accuracy"]
                               for report in reports if report["fold"] == fold)
                          for fold in range(1, args.folds + 1)]
            result = {
                "settings": asdict(setting), "runs": reports, "val_balanced_mean": mean(scores),
                "val_balanced_std": stdev(scores) if len(scores) > 1 else None,
                "val_gesture_mean": mean(r["validation"]["gesture_accuracy"] for r in reports),
            }
            if args.folds:
                result["fold_balanced_means"] = scores
            ranking[variant].append(result)

    for variant, results in ranking.items():
        results.sort(key=lambda result: (-result["val_balanced_mean"], -result["val_gesture_mean"]))
        for result in results:
            print(f"{variant}: val balanced {result['val_balanced_mean']:.1%}, "
                  f"gestures {result['val_gesture_mean']:.1%}, {Settings(**result['settings'])}")
    with (output / "validation.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(output / "ranking.json", {**protocol, "ranking": ranking})
    print(f"Validation ranking: {output / 'ranking.json'}", flush=True)


def evaluate(args, takes, size, digest, device):
    output = args.sweep_dir.resolve()
    selection = json.loads((output / "ranking.json").read_text(encoding="utf-8"))
    if selection.get("cross_validation"):
        raise ValueError("Train on the original split with --from-sweep before evaluating.")
    if (selection["data_sha256"], selection["eval_stride"], selection["window"]) != (digest, EVAL_STRIDE, size):
        raise ValueError("The test data or window settings differ from the selected sweep.")
    test_x, test_y = windows(takes["test"], size, EVAL_STRIDE)
    results = {}
    for variant in args.variants:
        if not selection["ranking"].get(variant):
            raise ValueError(f"This run has no {variant} checkpoint. Select a matching --variant.")
        winner = selection["ranking"][variant][0]
        settings = Settings(**winner["settings"])
        runs = []
        for trial in winner["runs"]:
            model = (BaselineSNN(settings.beta) if variant == "base" else EventSNN(settings.beta)).to(device)
            model.load_state_dict(torch.load(output / trial["checkpoint"], map_location=device, weights_only=True))
            model.eval()
            encoded = encode(test_x, np.asarray(trial["thresholds"], dtype=np.int32))
            with torch.no_grad():
                scores = model(torch.from_numpy(encoded).float().to(device)).cpu().numpy()
            float_pred = scores.argmax(axis=1) if variant == "base" else predictions(scores)
            fixed_pred = fixed_predictions(variant, model, encoded, settings.beta)
            runs.append({"seed": trial["seed"], "checkpoint": trial["checkpoint"],
                         "float": metrics(test_y, float_pred), "fixed_point": metrics(test_y, fixed_pred)})
        fixed = [row["fixed_point"]["accuracy"] for row in runs]
        floating = [row["float"]["accuracy"] for row in runs]
        results[variant] = {"settings": winner["settings"], "runs": runs,
                            "fixed_accuracy_mean": mean(fixed), "float_accuracy_mean": mean(floating),
                            "fixed_accuracy_std": stdev(fixed) if len(fixed) > 1 else None}
        print(f"{variant}: {len(test_y)} test windows, mean fixed-point accuracy {mean(fixed):.1%}, "
              f"mean float accuracy {mean(floating):.1%}", flush=True)
    write_json(output / "test_summary.json", {"classes": CLASSES, "data_sha256": digest,
                                            "test_windows": len(test_y), "results": results})


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    sweep = modes.add_parser("sweep", help="train selected variants and rank by validation only")
    sweep.add_argument("--sweep", choices=[name.replace("_", "-") for name in SWEEPS],
                       help="vary one setting (omit to train the selected pair)")
    sweep.add_argument("--values", nargs="+", help="override the sweep's built-in candidate values")
    sweep.add_argument("--epochs", type=int, default=20)
    sweep.add_argument("--seeds", type=int, nargs="+", default=[42])
    sweep.add_argument("--output-dir", type=Path, required=True)
    sweep.add_argument("--from-sweep", type=Path, nargs="+",
                       help="use each model's best validation settings from comparable sweep directories")
    sweep.add_argument("--stride", type=int)
    sweep.add_argument("--beta", type=float)
    sweep.add_argument("--delta-threshold", type=float)
    sweep.add_argument("--lr", type=float)
    sweep.add_argument("--augmentation", choices=AUGMENTATION)
    sweep.add_argument("--time-stretch", type=float,
                       help="make two resampled copies per training take at duration factors 1 +/- this fraction")
    sweep.add_argument("--folds", type=int,
                       help="rank settings across N validation folds of whole capture runs")
    sweep.add_argument("--fold-seed", type=int, default=42,
                       help="random seed for forming validation folds")
    test = modes.add_parser("evaluate", help="test selected validation winners from a completed single-split sweep")
    test.add_argument("--sweep-dir", type=Path, required=True)
    for mode in (sweep, test):
        mode.add_argument("--variant", choices=("both", *VARIANTS), default="both",
                          help="which SNN variant to train or evaluate")
        mode.add_argument("--filter", choices=("raw", "fir", "iir"), default="fir",
                          help="input filter before spike encoding (evaluate: same as the sweep)")
        mode.add_argument("--data-root", type=Path, help="take folder (defaults to the repository data.zip)")
        mode.add_argument("--split-manifest", type=Path, help="shared, grouped take/group/split CSV")
        mode.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    args.variants = VARIANTS if args.variant == "both" else (args.variant,)
    if args.mode == "sweep" and args.values and not args.sweep:
        parser.error("--values requires --sweep.")
    if args.mode == "sweep" and (args.epochs < 1 or len(args.seeds) != len(set(args.seeds))
                                 or any(not 0 <= seed < 2**32 for seed in args.seeds)):
        parser.error("Use positive epochs and unique uint32 seeds.")
    if args.mode == "sweep" and args.folds is not None:
        if args.folds < 2 or not args.split_manifest:
            parser.error("--folds needs at least two folds and a --split-manifest.")
        if not 0 <= args.fold_seed < 2**32:
            parser.error("--fold-seed must be a uint32.")
    return args


def main():
    args = parse_args()
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch installation.")
    torch.set_num_threads(1)
    takes, size, digest = load_takes(args)
    if args.mode == "sweep":
        run_sweep(args, takes, size, digest, device)
    else:
        evaluate(args, takes, size, digest, device)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(str(error))
