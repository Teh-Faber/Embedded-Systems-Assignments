"""Plot the confusion matrix of a board replay (pc/replay_test.py output).

Same style as plot_confusion_matrices() in cnn/train_cnn.py, so CNN and SNN
figures match in the report. Works for CNN and SNN replays.

    py results/plot_board_confusion.py results/snn_iir_s45_idle_event/board/replay.json

Writes confusion_counts.png and confusion_normalized.png next to replay.json.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                 # files only, no window
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay

# Class order of the label indices in replay.json (run_info.txt "classes=")
CLASSES = ["circle", "square", "stroke", "triangle", "idle"]


def plot(cm, fmt, title, out_path):
    """One confusion matrix figure, styled as in train_cnn.py."""
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASSES)\
        .plot(values_format=fmt, cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)
    print("wrote", out_path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("replay", type=Path, help="board/replay.json from pc/replay_test.py")
    ap.add_argument("--title", default="Board Test", help="title prefix (default: Board Test)")
    args = ap.parse_args()

    summary = json.loads(args.replay.read_text())["summary"]
    cm = np.array(summary["confusion"])          # rows = true class, columns = predicted
    if cm.shape != (len(CLASSES), len(CLASSES)):
        raise SystemExit(f"confusion is {cm.shape}, expected {len(CLASSES)} classes {CLASSES}")

    out = args.replay.parent
    plot(cm, "d", f"Confusion Matrix ({args.title} Counts)", out / "confusion_counts.png")
    cmn = cm / cm.sum(axis=1, keepdims=True)     # row-normalised = recall per class
    plot(cmn, ".2f", f"Confusion Matrix ({args.title} Normalized)", out / "confusion_normalized.png")
    print(f"accuracy {np.trace(cm) / cm.sum():.4f} on {cm.sum()} windows")


if __name__ == "__main__":
    main()
