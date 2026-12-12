"""Plot the previous RR interval by beat class on the training split."""

import json

import matplotlib.pyplot as plt
import numpy as np
import yaml

from .data.beat_dataset import PROJECT_ROOT, load_beat_split
from .rr_features import compute_rr_intervals


def main() -> None:
    config_path = PROJECT_ROOT / "configs" / "data.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    labels = tuple(dict.fromkeys(config["symbol_to_aami"].values()))
    metadata_path = PROJECT_ROOT / "data" / "processed" / "beats_metadata.json"
    sampling_rate = json.loads(metadata_path.read_text(encoding="utf-8"))[
        "sampling_rate_hz"
    ]
    train = load_beat_split("train", config_path=config_path)
    rr_pre = compute_rr_intervals(
        train.record_ids, train.sample_indices, sampling_rate
    )["rr_pre"]
    samples_by_class = [
        rr_pre[train.labels == label].dropna().to_numpy() for label in labels
    ]

    fig, ax = plt.subplots(figsize=(8.5, 4.8), layout="constrained")
    ax.set_title(
        "Previous RR interval by class on the training split",
        loc="left",
        fontweight="bold",
    )
    ax.boxplot(
        samples_by_class,
        tick_labels=[
            f"{label}\n{len(samples):,} beats"
            for label, samples in zip(labels, samples_by_class)
        ],
        whis=(5, 95),
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": "#cce6e9", "edgecolor": "#28727b"},
        medianprops={"color": "#934315", "linewidth": 2},
    )
    ax.set_ylabel("Time since previous beat (seconds)")
    ax.set_xlabel(
        "Boxes show the middle 50%. Whiskers end at the outermost observed values\n"
        "within the 5th to 95th percentile range."
    )
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)

    output = PROJECT_ROOT / "reports" / "figures" / "training_rr_pre_by_class.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    for label, samples in zip(labels, samples_by_class):
        print(f"{label}: {len(samples):,} intervals, median {np.median(samples):.3f} s")
    print(
        f"Excluded {rr_pre.isna().sum()} missing intervals. Saved {output.relative_to(PROJECT_ROOT)}"
    )


if __name__ == "__main__":
    main()
