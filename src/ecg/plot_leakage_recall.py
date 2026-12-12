"""Plot pooled DS1 recall by class from the saved leakage experiment."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    report = root / "reports" / "leakage_results.csv"
    output = root / "reports" / "figures" / "leakage_per_class_recall.png"
    recall = defaultdict(list)
    support = {}
    with report.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["fold"] == "pooled":
                label = row["class"]
                recall[row["setup"], label].append(float(row["recall"]))
                count = int(float(row["support"]))
                if support.setdefault(label, count) != count:
                    raise ValueError(
                        f"Pooled support disagrees across runs for class {label}"
                    )

    labels = ("N", "S", "V", "F", "Q")
    positions = np.arange(len(labels))
    width = 0.34
    fig, ax = plt.subplots(figsize=(9, 5.2), layout="constrained")
    for setup, offset, color, legend in (
        ("random_beat", -width / 2, "#b75c1e", "Random beat split (mean of 3 seeds)"),
        ("patient_grouped", width / 2, "#147481", "Patient-level split"),
    ):
        values = [mean(recall[setup, label]) for label in labels]
        bars = ax.bar(positions + offset, values, width, label=legend, color=color)
        ax.bar_label(
            bars, labels=[f"{value:.1%}" for value in values], padding=4, fontsize=10
        )

    ax.set_title("Per-class recall on DS1", loc="left", fontweight="bold")
    ax.set_ylabel("Pooled held-out recall")
    ax.set_xticks(positions, [f"{label}\n{support[label]:,} beats" for label in labels])
    ax.set_ylim(0, 1.22)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", frameon=False, ncols=2)

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"Saved {output.relative_to(root)}")


if __name__ == "__main__":
    main()
