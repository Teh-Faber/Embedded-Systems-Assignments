#!/usr/bin/env python3
"""Collects the numbers of the current build into results/ and summarizes them.

    python results/collect.py

Run it after a full pass (training -> HLS -> Vivado + report_rp.tcl -> board
replay). For each model it finds the configuration (filter, seed) of the model
that is currently built, from the training run folder:
    cnn/trained_model/run_info.txt, snn/event_model/run_info.txt
and fills results/<model>_<filter>_s<seed>/:
    train/      copy of the training run (written by the training script)
    hls/        C-sim log and synthesis report (copied from the selected HLS build)
    board/      replay.json (written by pc/replay_test.py)
    summary.json  all numbers below in one file
Vivado numbers come from results/vivado_<filter>/ (written by report_rp.tcl).

Finally results/summary.csv gets one row per configuration found in results/.
"""
import csv
import json
import re
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"

# HLS work folder per model; {filter} is the model's filter from run_info.txt (build_guide.md naming)
MODELS = {
    "cnn": {"run_dir": REPO / "cnn" / "trained_model", "top": "imu_cnn", "hls": REPO / "cnn" / "build" / "{filter}250"},
    "snn": {"run_dir": REPO / "snn" / "event_model", "top": "imu_snn", "hls": REPO / "snn" / "build" / "event_{filter}250"},
}


# ---------------------- small helpers ----------------------
def run_info(path):
    """key=value lines -> dict"""
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip()
    return out


def number(s):
    """'7.300 ns' -> 7.3, '91.850 us' -> 91.85, '-' -> None"""
    m = re.search(r"-?\d+(\.\d+)?", s or "")
    return float(m.group(0)) if m else None


def table_row(text, first_cell):
    """Cells of the first '|'-table row whose first cell is first_cell."""
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells and cells[0] == first_cell:
            return cells
    return None


# ---------------------- parsers ----------------------
def parse_csynth(path):
    """Vitis HLS <top>_csynth.rpt -> clock, latency, resource estimates."""
    t = path.read_text()
    out = {}
    clk = table_row(t, "ap_clk")
    if clk:
        out["clock_target_ns"], out["clock_estimated_ns"] = number(clk[1]), number(clk[2])
    # Latency summary: first data row of the table after "+ Latency:"
    lat = t.split("+ Latency:", 1)[-1]
    for line in lat.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 4 and cells[0].isdigit():
            out["latency_cycles"] = int(cells[1])
            out["latency_us"] = number(cells[3]) * (1000.0 if "ms" in cells[3] else 1.0)
            break
    total = table_row(t, "Total")          # first "Total" row = utilization summary
    if total:
        for name, v in zip(["bram_18k", "dsp", "ff", "lut"], total[1:5]):
            out[f"est_{name}"] = int(v) if v.isdigit() else None
    fmax = re.search(r"Estimated Fmax:\s*([\d.]+)", t)
    if fmax:
        out["fmax_mhz"] = float(fmax.group(1))
    return out


def parse_csim(path):
    """C-sim log -> accuracy and agreement with Python (CNN and SNN testbench formats)."""
    t = path.read_text()
    out = {}
    m = re.search(r"Accuracy:\s*([\d.]+)(%?)", t)
    if m:
        out["csim_accuracy"] = float(m.group(1)) / (100.0 if m.group(2) else 1.0)
    m = re.search(r"Agreement with \w+:\s*(\d+)/(\d+)", t)
    if m:
        out["csim_agreement"], out["csim_windows"] = int(m.group(1)), int(m.group(2))
    m = re.search(r"Logit error vs Keras: mean ([\d.]+), max ([\d.]+)", t)
    if m:
        out["csim_logit_err_mean"], out["csim_logit_err_max"] = float(m.group(1)), float(m.group(2))
    return out


def parse_util(path):
    """report_utilization -pblocks -> partition usage (Used column)."""
    t = path.read_text()
    out = {}
    for key, row in [("lut", "Slice LUTs"), ("ff", "Slice Registers"),
                     ("bram_tiles", "Block RAM Tile"), ("dsp", "DSPs")]:
        cells = table_row(t, row)
        if cells:
            # Columns: Site Type | Parent | Child | Non-Assigned | Used | Fixed | Prohibited | Available | Util%
            out[f"impl_{key}"] = number(cells[4])
            out[f"rp_available_{key}"] = number(cells[7])
    return out


def parse_timing(path):
    """report_timing_summary -> WNS and WHS of the design."""
    lines = path.read_text().splitlines()
    for i, line in enumerate(lines):
        if "Design Timing Summary" in line:
            for row in lines[i:i + 12]:
                vals = row.split()
                if len(vals) >= 6 and re.fullmatch(r"-?\d+\.\d+", vals[0]):
                    return {"wns_ns": float(vals[0]), "whs_ns": float(vals[4])}
    return {}


def parse_board(path):
    """pc/replay_test.py JSON -> agreement, accuracy, timing on the board."""
    s = json.loads(path.read_text())["summary"]
    out = {
        "board_agreement": s["agreement"], "board_windows": s["windows"],
        "board_accuracy": s["accuracy_pct"] / 100.0, "board_confusion": s["confusion"],
        "board_infer_us_mean": s["infer_us_mean"], "board_infer_us_std": s["infer_us_std"],
        "board_repeat": s["repeat"], "dfx_us": s["dfx_us"],
    }
    for k, v in s.get("spikes_mean", {}).items():      # SNN spike counts read from the IP
        out[f"board_spikes_{k}_mean"] = v
    return out


def spike_means(path, prefix):
    """test_spikes.csv / hls_spikes.csv -> {prefix_input_mean: ..., ...}"""
    rows = list(csv.DictReader(path.open()))
    return {f"{prefix}_{k}_mean": sum(float(r[k]) for r in rows) / len(rows)
            for k in ("input", "layer1", "layer2", "layer3")} if rows else {}


# ---------------------- main ----------------------
def collect_model(model, cfg, default_filter):
    info = run_info(cfg["run_dir"] / "run_info.txt")
    # Runs made before --filter existed have no filter line: they used the FIR columns
    flt, seed = info.get("filter", default_filter), info.get("seed")
    if flt is None or seed is None:
        print(f"{model}: no filter/seed in {cfg['run_dir'] / 'run_info.txt'} (train it first, "
              f"or give --filter for an older run)")
        return None
    augment = not info.get("augment", "False").startswith("False")   # older runs: no augmentation line
    name = f"{model}_{flt}_s{seed}" + ("" if augment or "augment" not in info else "_noaug")
    if info.get("include_idle") == "True":
        name += "_idle"
    if info.get("tag"):
        name += f"_{info['tag']}"
    name = info.get("config", name)
    out_dir = RESULTS / name
    summary = {"model": model, "filter": flt, "seed": int(seed), "config": name, "augment": augment}
    if "architecture" in info:
        summary["architecture"] = info["architecture"]

    # Training (test_results.json is written by both training scripts)
    tr = cfg["run_dir"] / "reports" / "test_results.json"
    if tr.exists():
        r = json.loads(tr.read_text())
        summary["python_accuracy"] = r["test_accuracy"]
        summary["python_confusion"] = r["confusion"]
        if "reference_precision" in r:
            summary["reference_precision"] = r["reference_precision"]
    else:
        # Older runs: exact accuracy and confusion from the test vectors (label, Python prediction).
        # The Keras text report rounds to 2 decimals, so it is not used.
        tv = cfg["run_dir"] / "reports" / "test_vectors.txt"
        if tv.exists():
            pairs = [tuple(int(v) for v in line.split()[:2]) for line in tv.read_text().splitlines() if line]
            n_cls = max(max(p) for p in pairs) + 1
            cm = [[0] * n_cls for _ in range(n_cls)]
            for label, pred in pairs:
                cm[label][pred] += 1
            summary["python_accuracy"] = sum(l == p for l, p in pairs) / len(pairs)
            summary["python_confusion"] = cm
    if not (out_dir / "train").exists():
        # Older scripts did not copy the run to results/: do it here
        shutil.copytree(cfg["run_dir"], out_dir / "train", dirs_exist_ok=True)
    spikes = cfg["run_dir"] / "reports" / "test_spikes.csv"
    if spikes.exists():
        summary.update(spike_means(spikes, "spikes"))          # Python (PyTorch)

    # HLS: copy the reports, then parse the copies
    hls_out = out_dir / "hls"
    hls_dir = cfg["hls"].with_name(cfg["hls"].name.format(filter=flt))   # e.g. build/iir250
    hls_out.mkdir(parents=True, exist_ok=True)
    trained_at = (cfg["run_dir"] / "run_info.txt").stat().st_mtime
    for src, dst, parser in [
        (hls_dir / "hls" / "csim" / "report" / f"{cfg['top']}_csim.log", "csim.log", parse_csim),
        (hls_dir / "hls" / "syn" / "report" / f"{cfg['top']}_csynth.rpt", "csynth.rpt", parse_csynth),
    ]:
        if src.exists():
            if src.stat().st_mtime < trained_at:
                print(f"{model}: WARNING {src.name} is older than the training run; rerun HLS")
            shutil.copy2(src, hls_out / dst)
        if (hls_out / dst).exists():
            summary.update(parser(hls_out / dst))
    # SNN spike counts from the C-sim (written by imu_snn_tb.cpp next to the test vectors)
    hls_spikes = cfg["run_dir"] / "reports" / "hls_spikes.csv"
    if hls_spikes.exists():
        shutil.copy2(hls_spikes, hls_out / "hls_spikes.csv")
        summary.update(spike_means(hls_out / "hls_spikes.csv", "csim_spikes"))

    # Vivado (both modules in one build per static filter design)
    viv = RESULTS / f"vivado_{flt}"
    for f, parser in [(viv / f"util_rp_{model}.rpt", parse_util), (viv / f"timing_{model}.rpt", parse_timing)]:
        if f.exists():
            summary.update(parser(f))

    # Board
    board = out_dir / "board" / "replay.json"
    if board.exists():
        summary.update(parse_board(board))

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{model}: {out_dir / 'summary.json'}")
    return summary


def write_overview():
    """results/summary.csv: one row per configuration that has a summary.json."""
    rows = [json.loads(p.read_text()) for p in sorted(RESULTS.glob("*/summary.json"))]
    if not rows:
        return
    keys = [k for k in rows[0] if not isinstance(rows[0][k], list)]
    for r in rows[1:]:
        keys += [k for k in r if k not in keys and not isinstance(r[k], list)]
    with open(RESULTS / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"overview: {RESULTS / 'summary.csv'} ({len(rows)} configurations)")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--filter", choices=["raw", "fir", "iir"],
                    help="filter of runs made before the training scripts had --filter (they used fir)")
    args = ap.parse_args()
    for m, c in MODELS.items():
        collect_model(m, c, args.filter)
    write_overview()
