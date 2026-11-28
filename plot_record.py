import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# Keep text selectable/copyable in the vector outputs.
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["svg.fonttype"] = "none"


def plot(record_path, out_dir, show=False):
    record_path = Path(record_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(record_path, "r", encoding="utf-8") as f:
        record = json.load(f)

    train_loss = record["train_loss"]
    epoch_train_loss = record["epoch_train_loss"]
    valid_loss = record["valid_loss"]
    macro_f1 = record["macro_f1"]

    fig, axes = plt.subplots(3, 1, figsize=(10, 9))

    axes[0].plot(np.arange(1, len(train_loss) + 1), train_loss)
    axes[0].set_xlabel("step")
    axes[0].set_ylabel("loss")
    axes[0].set_title("Step-level training loss")
    axes[0].grid(True)

    axes[1].plot(
        np.arange(1, len(epoch_train_loss) + 1),
        epoch_train_loss,
        color="tab:blue",
        marker="o",
        label="train",
    )
    axes[1].plot(
        np.arange(1, len(valid_loss) + 1),
        valid_loss,
        color="tab:orange",
        marker="s",
        label="valid",
    )
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("loss")
    axes[1].set_title("Epoch-level train/valid loss")
    axes[1].legend()
    axes[1].grid(True)

    axes[2].plot(
        np.arange(1, len(macro_f1) + 1),
        macro_f1,
        color="tab:green",
        marker="o",
    )
    axes[2].set_xlabel("epoch")
    axes[2].set_ylabel("macro-F1")
    axes[2].set_title("Validation macro-F1")
    axes[2].grid(True)

    fig.tight_layout()

    stem = record_path.stem
    pdf_path = out_dir / f"{stem}.pdf"
    svg_path = out_dir / f"{stem}.svg"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    fig.savefig(svg_path, format="svg", bbox_inches="tight")
    print(f"Saved: {pdf_path}")
    print(f"Saved: {svg_path}")

    if show:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--record",
        default="result/e2_MLP_train_record_256.json",
        help="path to *_MLP_train_record_*.json",
    )
    parser.add_argument("--out-dir", default="result/figures")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    plot(args.record, args.out_dir, show=args.show)


if __name__ == "__main__":
    main()
