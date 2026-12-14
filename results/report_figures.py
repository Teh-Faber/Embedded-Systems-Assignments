"""Figures for the report, drawn at their printed size so the text stays readable.

The plots in results/filter_analysis/ and the confusion PNGs are drawn about 10 in
wide and shrink 3-4x in the report. This script draws the same data at the size
it is printed (text width 6.7 in, 8 pt text) and saves vector PDFs:

    filters.pdf    raw/FIR/IIR trace + mean spectra with the FIR and IIR responses
    confusion.pdf  board confusion matrices of the IIR CNN and SNN

    py results/report_figures.py --data-root data/imu_v2
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import signal

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "filters"))
import analyze_filters as af  # noqa: E402  (spectra and takes, train+val only)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TEXT_WIDTH_IN = 6.69          # A4 with 2 cm margins
plt.rcParams.update({"font.family": "serif",   # Times-like, to match the report (falls back to DejaVu Serif)
                     "font.serif": ["Nimbus Roman", "TeX Gyre Termes", "Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42})
CLASSES = ["circle", "square", "stroke", "triangle", "idle"]


def responses(design, fs, f):
    """|H| in dB of the implemented FIR and IIR at the measured sample rate."""
    taps = np.asarray(design["fir"]["coeffs_int"], float) / 2 ** design["fir"]["coeff_frac_bits"]
    sos = np.asarray(design["iir"]["sos_quantized"], float)
    _, h_fir = signal.freqz(taps, worN=f, fs=fs)
    _, h_iir = signal.sosfreqz(sos, worN=f, fs=fs)
    return 20 * np.log10(np.abs(h_fir) + 1e-12), 20 * np.log10(np.abs(h_iir) + 1e-12)


def filter_figure(args, out):
    summary, f, pg, pi, takes, fs = af.analyze(argparse.Namespace(
        data_root=args.data_root, split_manifest=args.split_manifest, fs=None))
    design = af.load_design()
    h_fir, h_iir = responses(design, fs, f[1:])

    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 1.9),
                             gridspec_kw={"width_ratios": [1.15, 1, 1]})
    # (a) one gesture take, raw vs FIR vs IIR (same take as analyze_filters.py)
    pick = next(i for i, t in enumerate(takes["raw"]) if t[1] != af.IDLE)
    t = np.arange(len(takes["raw"][pick][0])) / fs
    ax = axes[0]
    for k, lw, c in (("raw", 0.6, "0.6"), ("fir", 1.2, "C0"), ("iir", 1.2, "C3")):
        ax.plot(t, np.asarray(takes[k][pick][0])[:, 0] * 0.122e-3, lw=lw, color=c, label=k.upper())
    ax.set(xlabel="time (s)", ylabel="$a_x$ (g)", title="(a) one take, raw vs filtered")
    ax.legend(loc="lower right", frameon=False, handlelength=1.6, labelspacing=0.25)

    # (b, c) mean PSD of the raw gesture and idle takes, with the filter responses
    for ax, (name, ch), tag in zip(axes[1:], af.GROUPS.items(), ("(b)", "(c)")):
        ax.semilogy(f, pg[:, ch].sum(axis=1), color="k", lw=1, label="gestures")
        ax.semilogy(f, pi[:, ch].sum(axis=1), color="0.6", lw=1, label="idle")
        ax.axvspan(0, 10, color="g", alpha=0.07)
        ax.set(xlabel="frequency (Hz)", title=f"{tag} {name}: PSD and filters", xlim=(0, fs / 2))
        ax.set_ylabel("PSD (LSB$^2$/Hz)", labelpad=1)
        ax2 = ax.twinx()
        ax2.plot(f[1:], h_fir, color="C0", ls="--", lw=1, label="FIR")
        ax2.plot(f[1:], h_iir, color="C3", ls="--", lw=1, label="IIR")
        ax2.set_ylim(-60, 5)
        ax2.set_ylabel("|H| (dB)", labelpad=1)
        if tag == "(b)":   # one legend for (b) and (c), in the free upper right corner
            lines = ax.get_lines()[:2] + ax2.get_lines()
            ax.legend(lines, [l.get_label() for l in lines], loc="upper right", frameon=False, handlelength=1.1, handletextpad=0.4,
                      borderaxespad=0.1, labelspacing=0.2, bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(out / "filters.pdf")
    plt.close(fig)


def confusion_figure(out):
    runs = {"CNN, IIR": REPO / "results" / "cnn_iir_s3_idle" / "board" / "replay.json",
            "SNN, IIR": REPO / "results" / "snn_iir_s45_idle_event" / "board" / "replay.json"}
    fig, axes = plt.subplots(1, 2, figsize=(4.9, 1.95), sharey=True)
    for ax, (name, path) in zip(axes, runs.items()):
        cm = np.array(json.loads(path.read_text())["summary"]["confusion"])
        # colour by recall, so idle (300 windows) does not dominate the scale
        ax.imshow(cm / cm.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                if cm[i, j]:
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                            color="white" if cm[i, j] / cm[i].sum() > 0.6 else "black")
        ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=40, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(len(CLASSES)), CLASSES)
        acc = np.trace(cm) / cm.sum()
        ax.set(title=f"{name} ({acc:.1%})", xlabel="predicted")
    axes[0].set_ylabel("true")
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(out / "confusion.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", type=Path, required=True, help="imu_v2 folder of data_final.zip")
    ap.add_argument("--split-manifest", type=Path, default=REPO / "snn" / "event_model" / "split.csv")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "report_figures")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    filter_figure(args, args.out)
    confusion_figure(args.out)
    print(f"wrote {args.out / 'filters.pdf'} and {args.out / 'confusion.pdf'}")


if __name__ == "__main__":
    main()
