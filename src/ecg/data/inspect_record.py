"""Download MIT-BIH and plot the first ten seconds of record 100."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import wfdb
import yaml

from .records import ECGRecord, load_record


def plot_record(record: ECGRecord, output_path: Path) -> None:
    window_end = min(round(10 * record.fs), record.waveform.size)
    time = np.arange(window_end) / record.fs
    lead = record.channel_names[record.lead_index]
    unit = record.units[record.lead_index]

    fig, ax = plt.subplots(figsize=(12, 3.5), layout="constrained")
    ax.plot(time, record.waveform[:window_end], color="#125a75", linewidth=1)
    for sample, symbol in zip(record.annotation_samples, record.annotation_symbols):
        if 0 <= sample < window_end:
            ax.annotate(
                symbol,
                (time[sample], record.waveform[sample]),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                color="#a32638",
            )

    ax.set(
        title=f"MIT-BIH record {record.record_id} · {lead}",
        xlabel="Time (s)",
        ylabel=f"Amplitude ({unit})",
    )
    ax.set_xlim(0, window_end / record.fs)
    ax.margins(y=0.18)
    ax.grid(alpha=0.25)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download", action="store_true", help="Download MIT-BIH first."
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[3]
    config_path = project_root / "configs" / "data.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    raw_dir = project_root / config["raw_dir"]
    if args.download:
        wfdb.dl_database("mitdb", str(raw_dir))

    record = load_record(raw_dir, "100", config["lead"])
    print(f"fs: {record.fs} Hz")
    print(f"sig_name: {list(record.channel_names)}")
    print(f"units: {list(record.units)}")
    print(f"Signal length: {record.waveform.size:,} samples per channel")
    print(f"Annotation count: {record.annotation_samples.size:,}")

    lead = record.channel_names[record.lead_index].lower()
    figure_path = project_root / "reports" / "figures" / f"record_100_{lead}.png"
    plot_record(record, figure_path)
    print(f"Saved {figure_path.relative_to(project_root)}")


if __name__ == "__main__":
    main()
