# ECG Heartbeat Classification

An educational machine learning project using the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/). Week 1 covers beat preparation, split verification, and an experiment measuring the effect of data leakage on classification scores.

This project is not a medical device and is not intended for clinical use.

## Final results

The 1D CNN and the morphology-and-wavelet HistGradientBoosting baseline used the same **42,269 training beats** and **8,739 validation beats**. The CNN reached **0.420 validation macro-F1** over `N`, `S`, and `V`. Training stopped after epoch 15 and restored the best checkpoint from epoch 13.

| Validation metric | Morphology and wavelet baseline | 1D CNN |
| --- | ---: | ---: |
| Macro-F1 over `N`, `S`, and `V` | 0.363 | **0.420** |
| N F1 | 0.728 | 0.945 |
| S recall | 1.9% (4/214) | 0.0% (0/214) |
| V recall | 61.7% (494/801) | 24.7% (198/801) |

The gain in macro-F1 came from class N. The CNN missed all S beats and all 30 F beats in validation. Validation contained zero Q beats, so Q recall was unavailable. [Full experiment results](docs/experiment_log.md#week-3-day-4-first-full-cnn-run)

## Baseline

The classical models use 40 RR, morphology, and wavelet features. Each model was fitted on 42,269 training beats using the [frozen baseline configuration](configs/baseline-frozen.yaml).

The published DS2 benchmark contains 49,697 beats. The patient-disjoint result uses the same predictions with record `202` excluded, leaving 47,561 beats.

| Model | DS2 accuracy | DS2 macro-F1 | Patient-disjoint accuracy | Patient-disjoint macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 84.12% | **0.6086** | 84.11% | **0.6130** |
| Random Forest | **89.53%** | 0.5647 | **89.19%** | 0.5622 |
| HistGradientBoosting | 88.73% | 0.5791 | 88.53% | 0.5789 |

Macro-F1 averages `N`, `S`, `V`, and `F`. The evaluation reports `Q` separately. DS2 contains only **seven Q beats**, and all three models missed all seven, so the observed Q recall is based on a very small sample. [Per-class results and confusion matrices](reports/baseline/final-ds2.json) · [Experiment summary](docs/experiment_log.md#classical-baseline-summary)

With GNU Make, the project Python environment active, and the raw records under `data/raw/mitdb`, run `make data && make features && make baseline`. This rebuilds the dataset, feature table, tuning and ablation reports, and frozen DS2 results. The build also generates the validation and DS2 calibration plots. MLflow tracking runs through separate commands.

## CNN training

Once the beat archive and PyTorch environment are ready, run `make train` with the project Python environment active. Use `make train CNN_CONFIG=configs/your_config.yaml` to choose another config. In PowerShell, run the same entry point directly.

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m ecg.train --config configs/cnn_base.yaml
```

Data and output paths in the YAML are relative to the repository root, and absolute paths also work. Each run gets a directory under `data/runs/` by default, with its config snapshot, epoch history, best and last checkpoints, validation metrics, and learning curves. The validation report uses the selected checkpoint and includes precision, recall, F1, and support for each class.

## Day 1

From the repository root in PowerShell, use Python 3.12 or 3.13. The
SciPy pin in `requirements.txt` requires Python 3.12 or later. Check
`python --version` before creating the environment.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m ecg.data.inspect_record --download
```

The command downloads the database to `data/raw/mitdb/`, prints record 100 metadata, and saves the first ten seconds of the configured lead with reference annotation symbols to `reports/figures/record_100_mlii.png`. Omit `--download` to use the local files.

In VS Code, use **Python: Select Interpreter** to select
`.venv\Scripts\python.exe` for this workspace.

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

## Day 4 splits

Validation uses four DS1 recordings selected before training. Records 205 and 124 add F beats, 207 adds S and V beats, and 223 contributes to all three classes. They total 8,739 beats (17.13% of DS1). Training uses the other DS1 recordings, including 208, which contains 372 of DS1's 414 F beats.

The published benchmark keeps 201 in training and 202 in DS2. [PhysioNet confirms that they are recordings from the same patient](https://physionet.org/content/mitdb/1.0.0/#usage-notes). For the final evaluation, report the full DS2 benchmark and a subject-disjoint sensitivity result using the same trained model's predictions with record 202 removed. Report the test beat counts alongside both scores.

To generate `reports/split_class_counts.csv` and run the split checks from PowerShell:

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m ecg.data.split
.\.venv\Scripts\python.exe -m pytest -q
```

## Day 5 leakage experiment

After building the beat dataset, run the experiment from PowerShell:

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m ecg.leakage_experiment
```

The experiment uses DS1 and the fixed Random Forest in `configs/leakage.yaml`.
It runs five-fold cross-validation with three beat-level split seeds and one
deterministic patient-grouped split. Each pooled score uses one held-out
prediction per beat and macro-F1 gives equal weight to all five classes.
`reports/leakage_results.csv` includes fold and pooled scores, per-class
precision, recall, F1 and support, and fold-level patient overlap and training
support. The pre-run hypothesis is in `docs/experiment_log.md`.

## Leakage

On DS1, the same Random Forest scored **0.684 macro-F1** with random beat splits and **0.302** with patient-level folds. The random split exposes the model to other beats from the patients it is evaluated on. F recall fell from **64.73% to 0%** when holding out whole patients, even though accuracy was still 90.09%. [Full experiment write-up](docs/experiment_log.md)

![Pooled recall by class for the random beat and patient-level splits](reports/figures/leakage_per_class_recall.png)

Regenerate the chart from the saved results after setting `PYTHONPATH` as above.

```powershell
.\.venv\Scripts\python.exe -m ecg.plot_leakage_recall
```
