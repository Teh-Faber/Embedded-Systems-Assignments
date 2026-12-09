#!/usr/bin/env python3
"""Comparison figures from results/*/summary.json (written by results/collect.py).

    python results/plot_results.py
    python results/plot_results.py --config cnn_fir_s1_idle_final_grouped --config snn_fir_s43_idle_event

Writes PNGs to results/figures/:
    accuracy.png      test accuracy per model and filter: Python, HLS C-sim, board
    agreement.png     board and C-sim predictions equal to Python's, in %
    latency.png       inference time per model: HLS estimate and board (log axis)
    resources.png     partition use per model after implementation, in % of the partition
    training_<cfg>.png  train/val accuracy per epoch
    spikes_<cfg>.png  SNN spikes per test window and layer, per class
    spike_sources_<cfg>.png  SNN mean spikes per layer: Python vs HLS C-sim vs board
    confusion_<cfg>.png  board confusion matrix (Python's if no board run yet)
Configurations with several seeds are averaged; the whisker spans min..max.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path(__file__).resolve().parent
FIG = RESULTS / "figures"

# Reference palette (light), fixed order; validated for 4 slots (labels carry the contrast)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
# The same source keeps its color in every figure
SOURCE = {"Python": SERIES[0], "HLS": SERIES[1], "Board": SERIES[2]}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = "Blues"
FILTER_ORDER = ["raw", "fir", "iir"]

plt.rcParams.update({
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def load_summaries():
    return [json.loads(p.read_text()) for p in sorted(RESULTS.glob("*/summary.json"))]


def model_name(summary):
    return "Event-SNN" if summary.get("architecture") == "event" else summary["model"]


def class_names(r):
    """Class names of a configuration: test_results.json, else run_info.txt (older runs)."""
    tr = RESULTS / r["config"] / "train" / "reports" / "test_results.json"
    if tr.exists():
        return json.loads(tr.read_text())["classes"]
    info = RESULTS / r["config"] / "train" / "run_info.txt"
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("classes="):
                return [c.strip(" '\"") for c in line.split("=", 1)[1].strip("[]").split(",")]
    return None


def groups(rows):
    """(model, filter label) -> list of summaries (one per seed), in a fixed order.
    Group runs with the same augmentation and class set."""
    out = {}
    for r in rows:
        tags = r["config"].split("_")
        flt = r["filter"] + (" no aug" if "noaug" in tags else "") + (" + idle" if "idle" in tags else "")
        out.setdefault((model_name(r), flt), []).append(r)

    def order(k):
        base = k[1].split()[0]
        return (k[0], FILTER_ORDER.index(base) if base in FILTER_ORDER else 9, k[1])
    return [(k, out[k]) for k in sorted(out, key=order)]


def stat(runs, key, scale=1.0):
    """mean, min, max of runs[key] (None if no run has it)"""
    v = [r[key] * scale for r in runs if r.get(key) is not None]
    return (float(np.mean(v)), min(v), max(v)) if v else None


def grouped_bars(ax, labels, series, fmt, colors=None):
    """series: [(name, [stat or None per label])]. Bars with min..max whiskers and value labels.
    colors: one per series (default: the palette in order)."""
    n = len(series)
    colors = colors or SERIES[:n]
    width = 0.8 / n
    x = np.arange(len(labels))
    for i, (name, vals) in enumerate(series):
        xs = x - 0.4 + width * (i + 0.5)
        for xi, s in zip(xs, vals):
            if s is None:
                continue
            mean, lo, hi = s
            ax.bar(xi, mean, width * 0.92, color=colors[i])
            if hi > lo:
                ax.errorbar(xi, mean, yerr=[[mean - lo], [hi - mean]], color=TEXT2, capsize=3, lw=1)
            ax.annotate(fmt(mean), (xi, hi), xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8, color=TEXT)
    # One legend entry per series
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[i]) for i in range(n)]
    ax.legend(handles, [s[0] for s in series], loc="upper left", bbox_to_anchor=(0, 1.12), ncol=n)
    ax.set_xticks(x, labels)


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / name, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  {FIG / name}")


def fig_accuracy(gs):
    labels = [f"{m.upper()}\n{f}" + (f"\n{len(r)} seeds" if len(r) > 1 else "") for (m, f), r in gs]
    series = [(name, [stat(r, key, 100) for _, r in gs]) for name, key in
              [("Python", "python_accuracy"), ("HLS C-sim", "csim_accuracy"), ("Board", "board_accuracy")]]
    fig, ax = plt.subplots(figsize=(max(5, 1.6 * len(gs)), 3.6))
    grouped_bars(ax, labels, series, lambda v: f"{v:.1f}",
                 [SOURCE["Python"], SOURCE["HLS"], SOURCE["Board"]])
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(0, 105)
    save(fig, "accuracy.png")


def fig_agreement(gs):
    labels = [f"{m.upper()}\n{f}" for (m, f), _ in gs]

    def pct(r, a, n):
        return [100.0 * x[a] / x[n] for x in r if x.get(a) is not None]

    series = []
    for name, a, n in [("HLS C-sim", "csim_agreement", "csim_windows"),
                       ("Board", "board_agreement", "board_windows")]:
        vals = []
        for _, r in gs:
            v = pct(r, a, n)
            vals.append((float(np.mean(v)), min(v), max(v)) if v else None)
        series.append((name, vals))
    fig, ax = plt.subplots(figsize=(max(5, 1.4 * len(gs)), 3.4))
    grouped_bars(ax, labels, series, lambda v: f"{v:.1f}", [SOURCE["HLS"], SOURCE["Board"]])
    ax.set_ylabel("Same prediction as Python (%)")
    ax.set_ylim(0, 105)
    save(fig, "agreement.png")


def fig_latency(gs):
    labels = [f"{m.upper()}\n{f}" for (m, f), _ in gs]
    series = [("HLS estimate", [stat(r, "latency_us") for _, r in gs]),
              ("Board", [stat(r, "board_infer_us_mean") for _, r in gs])]
    fig, ax = plt.subplots(figsize=(max(5, 1.4 * len(gs)), 3.4))
    grouped_bars(ax, labels, series, lambda v: f"{v:,.0f}", [SOURCE["HLS"], SOURCE["Board"]])
    ax.set_yscale("log")
    ax.set_ylabel("Inference time per window (µs, log)")
    save(fig, "latency.png")


def fig_resources(rows):
    # One build holds both models; take the latest summary per model that has implementation numbers
    by_model = {}
    for r in rows:
        if r.get("impl_lut") is not None:
            by_model[model_name(r)] = r
    if not by_model:
        return
    res = [("LUT", "lut"), ("FF", "ff"), ("BRAM", "bram_tiles"), ("DSP", "dsp")]
    labels = [n for n, _ in res]
    series = []
    for m, r in sorted(by_model.items()):
        vals = []
        for _, k in res:
            used, avail = r.get(f"impl_{k}"), r.get(f"rp_available_{k}")
            vals.append((100.0 * used / avail,) * 3 if used is not None and avail else None)
        series.append((f"{m.upper()} ({r['filter']} build)", vals))
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    grouped_bars(ax, labels, series, lambda v: f"{v:.1f}")
    ax.set_ylabel("Share of the partition (%)")
    save(fig, "resources.png")


def fig_training(r):
    hist = RESULTS / r["config"] / "train" / "reports" / "history.csv"
    if not hist.exists():
        return
    rows = list(csv.DictReader(hist.open()))
    keys = rows[0].keys()
    # CNN (Keras) uses accuracy/val_accuracy, SNN uses train_acc/val_acc
    tk = "accuracy" if "accuracy" in keys else next((k for k in keys if "train" in k and "acc" in k), None)
    vk = "val_accuracy" if "val_accuracy" in keys else next((k for k in keys if "val" in k and "acc" in k), None)
    if not tk or not vk:
        return
    ep = np.arange(1, len(rows) + 1)
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    for i, (k, name) in enumerate([(tk, "Train"), (vk, "Validation")]):
        y = [100 * float(x[k]) for x in rows]
        ax.plot(ep, y, color=SERIES[i], lw=2, label=name)
        ax.annotate(f"{name} {y[-1]:.0f}", (ep[-1], y[-1]), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=TEXT)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(r["config"], color=TEXT, fontsize=10, loc="left")
    ax.legend(loc="lower right")
    save(fig, f"training_{r['config']}.png")


def fig_spikes(r):
    f = RESULTS / r["config"] / "train" / "reports" / "test_spikes.csv"
    if not f.exists():
        return
    rows = list(csv.DictReader(f.open()))
    classes = class_names(r)
    labels_idx = sorted({int(x["label"]) for x in rows})
    labels = [classes[i] if classes else str(i) for i in labels_idx]
    series = []
    for name, k in [("Input", "input"), ("Layer 1 (64)", "layer1"), ("Layer 2 (32)", "layer2"),
                    ("Output layer", "layer3")]:
        vals = []
        for c in labels_idx:
            v = [float(x[k]) for x in rows if int(x["label"]) == c]
            vals.append((float(np.mean(v)), min(v), max(v)))
        series.append((name, vals))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    grouped_bars(ax, labels, series, lambda v: f"{v:,.0f}")
    ax.set_ylabel("Spikes per window (200 steps)")
    ax.set_title(r["config"], color=TEXT, fontsize=10, loc="left", pad=28)
    save(fig, f"spikes_{r['config']}.png")


def fig_spike_sources(r):
    """Mean spikes per window and layer: Python vs HLS C-sim vs board (SNN only)."""
    layers = [("Input", "input"), ("Layer 1 (64)", "layer1"), ("Layer 2 (32)", "layer2"),
              ("Output layer", "layer3")]
    srcs = [("Python", "spikes", "Python"), ("HLS C-sim", "csim_spikes", "HLS"), ("Board", "board_spikes", "Board")]
    # Keep only the sources this configuration has
    srcs = [s for s in srcs if r.get(f"{s[1]}_input_mean") is not None]
    if len(srcs) < 2:
        return
    series = [(name, [(r[f"{p}_{k}_mean"],) * 3 for _, k in layers]) for name, p, _ in srcs]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    grouped_bars(ax, [n for n, _ in layers], series, lambda v: f"{v:,.0f}", [SOURCE[c] for *_, c in srcs])
    ax.set_ylabel("Mean spikes per window (200 steps)")
    ax.set_title(r["config"], color=TEXT, fontsize=10, loc="left", pad=28)
    save(fig, f"spike_sources_{r['config']}.png")


def fig_confusion(r):
    cm = r.get("board_confusion") or r.get("python_confusion")
    if cm is None:
        return
    src = "board" if r.get("board_confusion") else "Python"
    cm = np.array(cm)
    rates = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    classes = class_names(r) or [str(i) for i in range(len(cm))]
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(rates, cmap=SEQ, vmin=0, vmax=1)
    ax.grid(False)
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, f"{cm[i, j]}\n{100 * rates[i, j]:.0f}%", ha="center", va="center", fontsize=8,
                    color="white" if rates[i, j] > 0.55 else TEXT)
    ax.set_xticks(range(len(cm)), classes, rotation=30)
    ax.set_yticks(range(len(cm)), classes)
    ax.set_xlabel(f"Predicted ({src})")
    ax.set_ylabel("True")
    ax.set_title(r["config"], color=TEXT, fontsize=10, loc="left")
    save(fig, f"confusion_{r['config']}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", action="append", help="limit plots to this result configuration (repeatable)")
    args = parser.parse_args()
    rows = load_summaries()
    if not rows:
        raise SystemExit("No results/*/summary.json yet: run results/collect.py first")
    if args.config:
        missing = set(args.config) - {row["config"] for row in rows}
        if missing:
            parser.error("No collected summary for " + ", ".join(sorted(missing)))
        rows = [row for row in rows if row["config"] in args.config]
    gs = groups(rows)
    print(f"{len(rows)} configurations")
    fig_accuracy(gs)
    fig_agreement(gs)
    fig_latency(gs)
    fig_resources(rows)
    for r in rows:
        fig_training(r)
        fig_spikes(r)
        fig_spike_sources(r)
        fig_confusion(r)


if __name__ == "__main__":
    main()
