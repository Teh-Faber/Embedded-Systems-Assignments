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
