"""Plot annotation-aligned ECG windows from DS1 by AAMI class."""

import json
from itertools import islice, zip_longest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.lines import Line2D
from numpy.random import Generator
from numpy.typing import NDArray

AAMI_CLASSES = ("N", "S", "V", "F", "Q")
TRACE_COLOR = "#26748d"
MEAN_COLOR = "#9b351d"
ANCHOR_COLOR = "#545c65"


def select_rows(
    rows: NDArray[np.intp],
    record_ids: NDArray[np.str_],
    limit: int,
    rng: Generator,
) -> NDArray[np.intp]:
    """Take at most one randomly ordered beat per record on each pass."""
    if rows.size <= limit:
        return rows

    candidate_ids = record_ids[rows]
    records = rng.permutation(np.unique(candidate_ids))
    groups = [
        rng.permutation(rows[candidate_ids == record_id]) for record_id in records
    ]
    interleaved = (
        row for batch in zip_longest(*groups) for row in batch if row is not None
    )
    return np.fromiter(islice(interleaved, limit), dtype=np.intp)


def plot_overlays(
    waveforms: NDArray,
    record_ids: NDArray[np.str_],
    classes: NDArray[np.str_],
    time_ms: NDArray,
    output_path: Path,
    *,
    lead: str,
) -> None:
    rng = np.random.default_rng(42)
    fig, axes = plt.subplot_mosaic(
        [
            ["legend"] * 6,
            ["N", "N", "S", "S", "V", "V"],
            [".", "F", "F", "Q", "Q", "."],
        ],
        sharex=True,
        sharey=True,
        height_ratios=(0.12, 1, 1),
        figsize=(13, 7),
        layout="constrained",
    )
    for label in AAMI_CLASSES:
        ax = axes[label]
        rows = select_rows(np.flatnonzero(classes == label), record_ids, 50, rng)
        ax.axvline(0, color=ANCHOR_COLOR, linestyle="--", linewidth=1)
        if rows.size:
            displayed = waveforms[rows]
            ax.plot(time_ms, displayed.T, color=TRACE_COLOR, alpha=0.25, linewidth=0.7)
            ax.plot(time_ms, displayed.mean(axis=0), color=MEAN_COLOR, linewidth=2)
        recording_count = np.unique(record_ids[rows]).size
        ax.set_title(
            f"{label}  ·  {rows.size} beats from {recording_count} records", loc="left"
        )
        ax.set_xlim(time_ms[0], time_ms[-1])
        ax.tick_params(labelbottom=True, labelleft=True)
        ax.grid(alpha=0.2)

    fig.suptitle("ECG beat overlays by class · DS1", fontsize=18)
    axes["legend"].set_axis_off()
    axes["legend"].legend(
        handles=[
            Line2D([], [], color=TRACE_COLOR, alpha=0.55, label="Individual beat"),
            Line2D(
                [], [], color=MEAN_COLOR, linewidth=2, label="Mean of displayed beats"
            ),
            Line2D([], [], color=ANCHOR_COLOR, linestyle="--", label="Annotation"),
        ],
        loc="center",
        frameon=False,
        ncols=3,
    )
    fig.supxlabel("Time from beat annotation (ms)")
    fig.supylabel(f"{lead} amplitude (mV)")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main() -> None:
    project_root = Path(__file__).resolve().parents[3]
    config_path = project_root / "configs" / "data.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    processed = project_root / "data" / "processed"
    metadata = json.loads(
        (processed / "beats_metadata.json").read_text(encoding="utf-8")
    )
    with np.load(processed / "beats.npz", allow_pickle=False) as data:
        record_ids = data["record_ids"]
        development = np.isin(record_ids, config["splits"]["ds1"])
        waveforms = data["waveforms"][development]
        classes = data["classes"][development]

    anchor = metadata["segmentation"]["pre_samples"]
    time_ms = (np.arange(waveforms.shape[1]) - anchor) * (
        1000 / metadata["sampling_rate_hz"]
    )
    output_path = project_root / "reports" / "figures" / "ds1_beat_overlays.png"
    plot_overlays(
        waveforms,
        record_ids[development],
        classes,
        time_ms,
        output_path,
        lead=metadata["lead"],
    )
    print(f"Saved {output_path.relative_to(project_root)}")


if __name__ == "__main__":
    main()
