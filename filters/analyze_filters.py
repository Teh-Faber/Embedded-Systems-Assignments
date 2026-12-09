#!/usr/bin/env python3
"""Filter analysis on recorded data: cutoff justification, noise attenuation,
in-band distortion and delay of the deployed FIR and IIR filters.

Uses only the training and validation takes of a split manifest (the spec
forbids tuning the filters on test data). Filtered signals come from
take_loader.py, i.e. the bit-exact board filters applied from the start of
each run, so no filter transient is inside a take.

    python filters/analyze_filters.py --data-root data/imu_v2 \
        --split-manifest data/imu_v2_splits/final.csv

Writes results/filter_analysis/summary.json, spectrum.png and traces.png.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy import signal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from filter_model import load as load_design  # noqa: E402
from split_manifest import read_split_manifest  # noqa: E402
from take_loader import IDLE_CLASSES, load_manifest_takes  # noqa: E402

CHANNELS = ["a_x", "a_y", "a_z", "g_x", "g_y", "g_z"]
GROUPS = {"accel": [0, 1, 2], "gyro": [3, 4, 5]}
IDLE = IDLE_CLASSES.index("idle")
NPERSEG = 128          # Welch segment: takes are ~297 samples long
GESTURE_BAND = (0.5, 4.0)   # Hz, band of the drawn shapes (checked by the spectrum below)
DELAY_BAND = (1.5, 4.0)     # Hz, delay estimate; lower bins are biased by the short takes
TF_NPERSEG = 256            # samples per segment for the transfer estimate


def measured_fs(root):
    """Mean measured sample rate over all recording runs (run.json)."""
    rates = [json.loads(p.read_text()).get("fs_measured_hz") for p in Path(root).glob("*/runs/*/run.json")]
    rates = [r for r in rates if r]
    if not rates:
        raise SystemExit("No fs_measured_hz in runs/*/run.json; give --fs")
    return float(np.mean(rates))


def dev_takes(root, manifest, window):
    """Training + validation takes for raw, FIR and IIR, in the same order."""
    ids = read_split_manifest(manifest, IDLE_CLASSES)
    out = {}
    for kind in ("raw", "fir", "iir"):
        split = load_manifest_takes(root, IDLE_CLASSES, kind, window, ids)
        out[kind] = split["train"] + split["val"]
    names = [[n for _, _, n in out[k]] for k in out]
    if not (names[0] == names[1] == names[2]):
        raise SystemExit("Take order differs between filters")
    return out


def mean_psd(takes, fs):
    """Mean Welch PSD per channel over takes (mean removed per take)."""
    psds = []
    for samples, _, _ in takes:
        f, p = signal.welch(np.asarray(samples, float), fs=fs, nperseg=NPERSEG, detrend="constant", axis=0)
        psds.append(p)
    return f, np.mean(psds, axis=0)          # (freq, channel)


FLOOR_BAND = (20.0, 45.0)   # Hz, where the gesture spectrum is flat (broadband motion noise)


def energy_freq(f, p, fraction):
    """Frequency below which `fraction` of the non-DC power above the
    broadband floor lies. Motion adds a flat floor at all frequencies, so the
    floor (median PSD in FLOOR_BAND) is removed before integrating."""
    floor = np.median(p[(f >= FLOOR_BAND[0]) & (f <= FLOOR_BAND[1])])
    excess = np.maximum(p[1:] - floor, 0)
    c = np.cumsum(excess) / np.sum(excess)
    return float(f[1:][np.searchsorted(c, fraction)])


def band_power(samples, fs, lo, hi):
    f, p = signal.welch(np.asarray(samples, float), fs=fs, nperseg=NPERSEG, detrend="constant", axis=0)
    m = (f >= lo) & (f <= hi)
    return np.trapezoid(p[m], f[m], axis=0)   # per channel


def transfer(raw, filt, fs, lo, hi):
    """Measured H(f) = Pxy / Pxx from the data (no clean reference needed)."""
    x, y = np.asarray(raw, float), np.asarray(filt, float)
    # longer segments than the PSD for finer frequency steps (0.39 Hz)
    f, pxx = signal.welch(x, fs=fs, nperseg=TF_NPERSEG, detrend="constant", axis=0)
    _, pxy = signal.csd(x, y, fs=fs, nperseg=TF_NPERSEG, detrend="constant", axis=0)
    m = (f >= lo) & (f <= hi)
    return f[m], pxy[m], pxx[m]


def analyze(args):
    design = load_design()
    fs = args.fs or measured_fs(args.data_root)
    fs_design = float(design["fs_hz"])
    takes = dev_takes(args.data_root, args.split_manifest, int(design["n_samples"]))
    gest = {k: [t for t in v if t[1] != IDLE] for k, v in takes.items()}
    idle = {k: [t for t in v if t[1] == IDLE] for k, v in takes.items()}

    # 1. Spectrum of the raw data: where gesture energy lies, where idle noise lies
    f, pg = mean_psd(gest["raw"], fs)
    _, pi = mean_psd(idle["raw"], fs)
    spectrum = {}
    for name, ch in GROUPS.items():
        g, i = pg[:, ch].sum(axis=1), pi[:, ch].sum(axis=1)
        floor = (f >= FLOOR_BAND[0]) & (f <= FLOOR_BAND[1])
        spectrum[name] = {
            "gesture_f95_hz": energy_freq(f, g, 0.95), "gesture_f99_hz": energy_freq(f, g, 0.99),
            "gesture_floor_psd": float(np.median(g[floor])), "idle_floor_psd": float(np.median(i[floor])),
            "idle_peak_hz": float(f[1:][np.argmax(i[1:])]),
            "gesture_to_idle_power_db_0p5_4hz": float(10 * np.log10(
                g[(f >= 0.5) & (f <= 4)].sum() / i[(f >= 0.5) & (f <= 4)].sum())),
        }

    # Effective -3 dB points at the measured rate (filters scale with fs)
    cutoff = {k: {"design_fs_hz": fs_design, "f3db_at_design_fs_hz": design[k]["quantized"]["f_3db_hz"],
                  "f3db_at_measured_fs_hz": design[k]["quantized"]["f_3db_hz"] * fs / fs_design}
              for k in ("fir", "iir")}
    # Noise band: above the gesture band (95 % of the excess power) up to Nyquist.
    # f99 is not used: small bumps in the floor make it jump to tens of Hz.
    noise_lo = max(s["gesture_f95_hz"] for s in spectrum.values())
    noise_band = (max(noise_lo, cutoff["fir"]["f3db_at_measured_fs_hz"]), fs / 2)

    # 2. Noise attenuation: power in the noise band, filtered vs raw (gestures and idle)
    attenuation = {}
    for label, group in (("gesture_takes", gest), ("idle_takes", idle)):
        raw_p = np.sum([band_power(s, fs, *noise_band) for s, _, _ in group["raw"]], axis=0)
        attenuation[label] = {}
        for k in ("fir", "iir"):
            filt_p = np.sum([band_power(s, fs, *noise_band) for s, _, _ in group[k]], axis=0)
            attenuation[label][k] = {
                name: float(10 * np.log10(filt_p[ch].sum() / raw_p[ch].sum())) for name, ch in GROUPS.items()}
            raw_d = np.mean([np.diff(np.asarray(s, float), axis=0).std(axis=0) for s, _, _ in group["raw"]], axis=0)
            filt_d = np.mean([np.diff(np.asarray(s, float), axis=0).std(axis=0) for s, _, _ in group[k]], axis=0)
            attenuation[label][k]["sample_to_sample_std_ratio"] = {
                name: float(filt_d[ch].mean() / raw_d[ch].mean()) for name, ch in GROUPS.items()}

    # 3. In-band distortion and delay, measured from the data (gesture takes)
    distortion = {}
    for k in ("fir", "iir"):
        pxy = pxx = None
        for (r, _, _), (y, _, _) in zip(gest["raw"], gest[k]):
            fb, a, b = transfer(r, y, fs, *GESTURE_BAND)
            pxy = a if pxy is None else pxy + a
            pxx = b if pxx is None else pxx + b
        h = (pxy / pxx).mean(axis=1)            # mean over channels
        mag_db = 20 * np.log10(np.abs(h))
        phase = np.unwrap(np.angle(h))
        delay = -np.gradient(phase, 2 * np.pi * fb) * fs   # group delay in samples
        distortion[k] = {
            "band_hz": list(GESTURE_BAND), "freqs_hz": fb.round(3).tolist(),
            "gain_db_min": float(mag_db.min()), "gain_db_max": float(mag_db.max()),
            "group_delay_samples_measured": delay.round(2).tolist(),
            "delay_band_hz": list(DELAY_BAND),
            "group_delay_samples_measured_mean": float(delay[fb >= DELAY_BAND[0]].mean()),
            "group_delay_ms_measured_mean": float(delay[fb >= DELAY_BAND[0]].mean() / fs * 1000),
            "group_delay_samples_design": design[k]["quantized"]["group_delay_samples"],
        }

    summary = {
        "generated_by": "filters/analyze_filters.py", "fs_measured_hz": fs, "fs_design_hz": fs_design,
        "takes": {"gesture": len(gest["raw"]), "idle": len(idle["raw"]), "splits": ["train", "val"]},
        "spectrum": spectrum, "cutoff": cutoff, "noise_band_hz": [round(noise_band[0], 2), round(noise_band[1], 2)],
        "attenuation_db": attenuation, "in_band": distortion,
    }
    return summary, f, pg, pi, takes, fs


def plot(out, summary, f, pg, pi, takes, fs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    design = load_design()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    for ax, (name, ch) in zip(axes, GROUPS.items()):
        ax.semilogy(f, pg[:, ch].sum(axis=1), label="gesture takes (raw)")
        ax.semilogy(f, pi[:, ch].sum(axis=1), label="idle takes (raw)")
        for k, style in (("fir", "--"), ("iir", ":")):
            ax.axvline(summary["cutoff"][k]["f3db_at_measured_fs_hz"], color="k", ls=style,
                       label=f"{k.upper()} -3 dB ({summary['cutoff'][k]['f3db_at_measured_fs_hz']:.1f} Hz)")
        ax.axvspan(*GESTURE_BAND, color="g", alpha=0.08, label="gesture band")
        ax.set(title=f"{name}: mean PSD, train+val", xlabel="frequency (Hz)", ylabel="PSD (LSB²/Hz)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "spectrum.png", dpi=150)
    plt.close(fig)

    # Raw / FIR / IIR traces of the same gesture take
    pick = next(i for i, t in enumerate(takes["raw"]) if t[1] != IDLE)
    name = takes["raw"][pick][2]
    t = np.arange(len(takes["raw"][pick][0])) / fs
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    for ax, ch in zip(axes, (0, 3)):
        for k in ("raw", "fir", "iir"):
            ax.plot(t, np.asarray(takes[k][pick][0])[:, ch], label=k.upper(), lw=0.8 if k == "raw" else 1.4)
        ax.set(ylabel=f"{CHANNELS[ch]} (LSB)")
        ax.legend(fontsize=8)
    axes[0].set_title(f"{name}: raw vs FIR vs IIR (board filters, train take)")
    axes[1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(out / "traces.png", dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--split-manifest", type=Path, required=True)
    p.add_argument("--fs", type=float, help="sample rate in Hz (default: mean fs_measured_hz of the runs)")
    p.add_argument("--out", type=Path, default=HERE.parent / "results" / "filter_analysis")
    args = p.parse_args()
    summary, f, pg, pi, takes, fs = analyze(args)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot(args.out, summary, f, pg, pi, takes, fs)
    print(json.dumps({k: summary[k] for k in ("fs_measured_hz", "spectrum", "cutoff", "noise_band_hz",
                                              "attenuation_db")}, indent=1))
    for k, d in summary["in_band"].items():
        print(f"{k}: gain {d['gain_db_min']:.2f} to {d['gain_db_max']:.2f} dB in {d['band_hz']} Hz, "
              f"delay {d['group_delay_ms_measured_mean']:.0f} ms (measured)")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
