"""Read raw MIT-BIH signals and reference annotations."""

from dataclasses import dataclass
from pathlib import Path

import wfdb
from numpy.typing import NDArray


@dataclass(frozen=True)
class ECGRecord:
    record_id: str
    fs: float
    channel_names: tuple[str, ...]
    units: tuple[str, ...]
    lead_index: int
    waveform: NDArray
    annotation_samples: NDArray
    annotation_symbols: tuple[str, ...]


def load_record(raw_dir: Path, record_id: str, lead: str) -> ECGRecord:
    """Read a recording and select one lead by its name."""
    record_path = str(raw_dir / record_id)
    record = wfdb.rdrecord(record_path)
    if lead not in record.sig_name:
        raise ValueError(f"{record_id}: no {lead}, has {record.sig_name}")

    lead_index = record.sig_name.index(lead)
    annotations = wfdb.rdann(record_path, "atr")
    return ECGRecord(
        record_id=record_id,
        fs=record.fs,
        channel_names=tuple(record.sig_name),
        units=tuple(record.units),
        lead_index=lead_index,
        waveform=record.p_signal[:, lead_index],
        annotation_samples=annotations.sample,
        annotation_symbols=tuple(annotations.symbol),
    )
