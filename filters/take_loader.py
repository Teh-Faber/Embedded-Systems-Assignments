"""Loads recorded takes as raw, FIR or IIR data for the training scripts.

    from take_loader import load_class_takes
    takes = load_class_takes(Path("data/imu"), "circle", "iir")
    # -> [{"name": "circle_001.csv", "run": "20261126_174215", "data": int32[n][6]}, ...]

raw: the raw_* columns of the take.
fir, iir: the raw stream of the take's run (runs/<run>/stream.csv) filtered with
filter_model.py from the start of the run, then the take's rows cut out. This is
what the board does: the PL filter runs from the capture reset at the start of
the run, so the result is bit-exact with the filt_* columns the board recorded
(checked here for the filter the run was recorded with). The filter state is not
carried from one run to the next.
"""
import csv
from pathlib import Path

import numpy as np

import filter_model as fm

RAW = ["raw_a_x", "raw_a_y", "raw_a_z", "raw_g_x", "raw_g_y", "raw_g_z"]
FILT = [c.replace("raw_", "filt_") for c in RAW]
KINDS = ("raw", "fir", "iir")
GESTURE_CLASSES = ("circle", "square", "stroke", "triangle")
IDLE_CLASSES = (*GESTURE_CLASSES, "idle")

_design = None
_run_cache = {}   # (stream path, kind) -> (index array, filtered int32[n][6], raw int32[n][6])


def _read_csv(path, columns):
    """-> {column: int64 array} for the given columns (and 'index')."""
    with open(path, newline="") as f:
        header = next(csv.reader(f))
    names = ["index"] + list(columns)
    cols = [header.index(c) for c in names]
    a = np.loadtxt(path, delimiter=",", skiprows=1, usecols=cols, dtype=np.int64, ndmin=2)
    return {n: a[:, i] for i, n in enumerate(names)}


def _run_filtered(stream_path, kind):
    """Filter one run stream from its first sample (cached)."""
    key = (str(stream_path), kind)
    if key not in _run_cache:
        global _design
        if _design is None:
            _design = fm.load()
        d = _read_csv(stream_path, RAW + FILT)
        raw = np.stack([d[c] for c in RAW], axis=1)
        y = np.asarray(fm.apply(kind, raw, _design), dtype=np.int64)
        recorded = np.stack([d[c] for c in FILT], axis=1)
        _run_cache[key] = (d["index"], y.astype(np.int32), raw, recorded)
    return _run_cache[key]


def _find_run(class_dir, take_index, take_raw, kind):
    """Run whose stream holds these sample indices with the same raw values."""
    for stream in sorted(class_dir.glob("runs/*/stream.csv")):
        index, y, raw, recorded = _run_filtered(stream, kind)
        pos = np.searchsorted(index, take_index)
        if pos.max() >= len(index) or not np.array_equal(index[pos], take_index):
            continue
        if np.array_equal(raw[pos], take_raw):
            return stream.parent.name, y[pos], recorded[pos]
    return None, None, None


def load_class_takes(root, cname, kind):
    """All takes <root>/<cname>/<cname>_NNN.csv as int32[n][6] for kind raw|fir|iir."""
    if kind not in KINDS:
        raise ValueError(f"filter must be one of {KINDS}, got {kind!r}")
    class_dir = Path(root) / cname
    out = []
    for path in sorted(class_dir.glob(f"{cname}_*.csv")):    # takes only, not runs/
        d = _read_csv(path, RAW + FILT)
        raw = np.stack([d[c] for c in RAW], axis=1)
        run, y, recorded = _find_run(class_dir, d["index"], raw, "fir" if kind == "raw" else kind)
        if kind == "raw":
            data = raw.astype(np.int32)
        elif y is None:
            raise RuntimeError(f"{path}: no run stream with these samples, cannot apply {kind}")
        else:
            data = y
            # If the run was recorded with this filter, the board's output must equal the model's
            take_filt = np.stack([d[c] for c in FILT], axis=1)
            if _recorded_with(class_dir, run, kind) and not np.array_equal(take_filt, y):
                raise RuntimeError(f"{path}: board {kind} output differs from filter_model.py")
        out.append({"name": path.name, "run": run, "data": data})
    return out


def split_takes(root, classes, kind, window, val_fraction, test_fraction, seed, by_run=False):
    """Keep the same split across both models. Optionally keep each recording run together."""
    rng = np.random.RandomState(seed)
    splits = {"train": [], "val": [], "test": []}
    for label, name in enumerate(classes):
        takes = [t for t in load_class_takes(root, name, kind) if len(t["data"]) >= window]
        groups = {}
        for take in takes:
            if by_run and not take["run"]:
                raise ValueError(f"{name}/{take['name']}: no recording run found")
            group = take["run"] if by_run else take["name"]
            groups.setdefault(group, []).append((take["data"], label, take["name"]))
        keys = list(groups)
        n_test = max(1, round(test_fraction * len(keys))) if by_run else round(test_fraction * len(keys))
        n_val = max(1, round(val_fraction * len(keys))) if by_run else round(val_fraction * len(keys))
        unit = "recording runs" if by_run else "takes"
        if not n_test or not n_val or len(keys) <= n_test + n_val:
            raise ValueError(f"{Path(root) / name}: {len(keys)} eligible {unit}. "
                             f"Each split needs {name} recordings with at least {window} samples.")
        order = rng.permutation(keys)
        assignment = {"test": order[:n_test], "val": order[n_test:n_test + n_val],
                      "train": order[n_test + n_val:]}
        counts = {}
        for split, indices in assignment.items():
            rows = [take for key in indices for take in groups[key]]
            splits[split].extend(rows)
            counts[split] = len(rows)
        print(f"[LOAD] {name}: {len(takes)} takes -> train {counts['train']}, "
              f"val {counts['val']}, test {counts['test']}")
    return splits


def load_manifest_takes(root, classes, kind, window, split_ids):
    """Load the selected whole takes in manifest order for either model."""
    split_by_take = {take: split for split, takes in split_ids.items() for take in takes}
    loaded = {}
    split_by_run = {}
    for label, name in enumerate(classes):
        for take in load_class_takes(root, name, kind):
            take_id = f"{name}/{take['name']}"
            if take_id not in split_by_take:
                continue
            if len(take["data"]) < window:
                raise ValueError(f"{take_id}: fewer than {window} samples")
            if take["run"] is not None:
                run = (name, take["run"])
                split = split_by_take[take_id]
                if split_by_run.setdefault(run, split) != split:
                    raise ValueError(f"{name}/runs/{take['run']}: capture run crosses split boundaries")
            loaded[take_id] = (take["data"], label, take["name"])
    missing = split_by_take.keys() - loaded.keys()
    if missing:
        raise ValueError(f"Takes missing from {root}: {', '.join(sorted(missing))}")
    return {split: [loaded[take] for take in take_ids] for split, take_ids in split_ids.items()}


def augment_windows(windows, rng, scale=0.10, noise=0.02):
    """Training-data augmentation, shared by both training scripts.

    windows: list of int arrays (n_samples, 6) in raw sensor units (training split only).
    Per window and channel, the movement around the window mean is scaled by a
    random factor in [1-scale, 1+scale] (the gravity offset stays), and Gaussian
    noise with noise x the channel's std (over these windows) is added. The result
    is rounded to int16, like the board's data, so the SNN encoder works unchanged.
    """
    ch_std = np.concatenate(windows, axis=0).astype(np.float64).std(axis=0)
    out = []
    for w in windows:
        w = w.astype(np.float64)
        mean = w.mean(axis=0)
        s = rng.uniform(1.0 - scale, 1.0 + scale, size=w.shape[1])
        y = mean + s * (w - mean) + rng.normal(0.0, noise * ch_std, size=w.shape)
        out.append(np.clip(np.round(y), -32768, 32767).astype(np.int32))
    return out


def _recorded_with(class_dir, run, kind):
    """True if run.json says the run was recorded with filter `kind`."""
    import json
    meta = Path(class_dir) / "runs" / run / "run.json"
    if not meta.exists():
        return False
    return str(json.loads(meta.read_text()).get("filter", "")).lower() == kind
