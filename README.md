# ECG Heartbeat Classification

An educational machine learning project using the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/). Week 1 covers beat preparation, split verification, and an experiment measuring the effect of data leakage on classification scores.

This project is not a medical device and is not intended for clinical use.

## Day 1

From the repository root in PowerShell with Python 3.12 installed:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m ecg.data.inspect_record --download
```

The command downloads the database to `data/raw/mitdb/`, prints record 100 metadata, and saves the first ten seconds of the configured lead with reference annotation symbols to `reports/figures/record_100_mlii.png`. Omit `--download` to use the local files.

## Day 2 inventory

After downloading the database, run from the repository root in PowerShell.

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m ecg.data.inventory
```

The command regenerates `reports/record_inventory.csv`. `lead_index` is zero-based and is blank when the lead configured in `configs/data.yaml` is missing. Each `count_` column refers to a raw WFDB annotation symbol, including symbols for events such as rhythm changes.

## Day 3 beat dataset

After downloading the database, run `make data` with the Python environment active. From PowerShell, you can run the same module directly.

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m ecg.data.build_beats
```

`data/processed/beats.npz` stores the waveform windows and their aligned record IDs, original annotation sample indices, raw symbols, and class labels. `data/processed/beats_metadata.json` records the build settings, per-record counts, skipped annotations, boundary drops, and the SHA-256 of the matching archive.

After building the dataset, generate `reports/figures/ds1_beat_overlays.png` from DS1 with:

```powershell
.\.venv\Scripts\python.exe -m ecg.data.plot_beat_overlays
```
