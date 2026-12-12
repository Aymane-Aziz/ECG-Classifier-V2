# ECG features

| Feature | Group | Formula | Which beats it reads | Why it might help |
| --- | --- | --- | --- | --- |
| `rr_pre` | RR timing | `(current annotation sample index − previous annotation sample index) / sampling_rate_hz` in seconds | Current beat and immediately previous beat in the same recording | A short interval can help identify a beat that arrived early. |
| `rr_post` | RR timing | `(next annotation sample index − current annotation sample index) / sampling_rate_hz` in seconds | Current beat and next beat in the same recording (one-beat lookahead) | The interval after the beat can help describe how the rhythm changes. |
| `rr_pre_over_post` | RR timing | `rr_pre / rr_post` | Previous, current, and next beats in the same recording (one-beat lookahead) | Compares the timing before and after the beat relative to each other. |
| `local_avg_rr` (stored as `rr_local_avg`) | RR timing | Mean of up to 10 intervals that ended before the current beat, in seconds | Earlier beats in the same recording (past only) | Estimates the recent rhythm for comparison with the current beat. |
| `rr_pre_over_local_avg` | RR timing | `rr_pre / local_avg_rr` | Current beat and earlier beats in the same recording (past only) | Shows how early or late the current beat arrived relative to recent rhythm. |
| `rr_post_over_local_avg` | RR timing | `rr_post / local_avg_rr` | Earlier beats, the current beat, and the next beat in the same recording (one-beat lookahead) | Shows how the following gap compares with recent rhythm. |
| `morph_max` | Morphology | Highest voltage in the window, in mV | Current beat window only | Captures the highest point of the waveform. |
| `morph_min` | Morphology | Lowest voltage in the window, in mV | Current beat window only | Captures the lowest point of the waveform. |
| `morph_peak_to_peak` | Morphology | `morph_max − morph_min` in mV | Current beat window only | Measures the full voltage swing. |
| `morph_r_amplitude` | Morphology | Signed voltage at the saved annotation, at the zero-based index `pre_samples`, in mV | Current beat window only | Captures the size and direction of the deflection at the aligned reference point. |
| `morph_mean` | Morphology | Average voltage in mV | Current beat window only | Describes the overall voltage level, including baseline offset. |
| `morph_std` | Morphology | Population standard deviation in mV | Current beat window only | Measures how much the voltage varies around its mean. |
| `morph_skewness` | Morphology | Mean cubed standardized voltage | Current beat window only | Describes asymmetry in the distribution of voltages. |
| `morph_kurtosis` | Morphology | Mean fourth power of standardized voltage minus 3 | Current beat window only | Highlights how strongly large deviations contribute to the distribution of voltages. |
| `morph_energy` | Morphology | Sum of squared voltages in mV² | Current beat window only | Gives larger deflections more weight. |
| `morph_abs_area` | Morphology | Trapezoidal integral of the absolute voltage in mV·s | Current beat window only | Measures voltage magnitude accumulated over the window. |
| `morph_width_samples` | Morphology | Count of samples with absolute voltage strictly greater than half the absolute annotation voltage | Current beat window only | Provides a rough measure of how much of the window has a large deflection, in either direction. |
| `wav_a4_00` through `wav_a4_18` | Wavelet | The 19 level-four approximation coefficients from the 200-sample `db4` decomposition, in order | Current beat window only | Gives a compact description of the broad waveform shape at different positions in the window. |
| `wav_d1_energy` through `wav_d4_energy` | Wavelet | Sum of squared detail coefficients at each of levels 1–4 | Current beat window only | Measures the amount of waveform detail at each scale, from finer to coarser. |

The MIT-BIH recordings used here are sampled at 360 Hz. We checked the archived indices against the raw beat annotations for all 44 included recordings. Segmentation dropped 28 beats at recording edges and zero between retained beats. The first retained beat in each recording has `NaN` for `rr_pre`, the last has `NaN` for `rr_post`, and the ratio is `NaN` at both edges.

The local average starts at the third retained beat, when the gap between the first two beats is available. Each ratio is `NaN` if either input is missing. The rolling average uses only past beats, so it is available without calculating statistics across the whole recording.

The morphology features use the raw millivolt samples in each beat window. They use no normalization based on a whole recording or patient.
Skewness and excess kurtosis are set to zero for a flat window, where standardization is undefined.
The width count covers the entire window, including separated excursions above the threshold. An annotation voltage of zero sets the threshold to zero, so in that case the feature counts all nonzero samples.

Wavelets use the raw millivolt samples and symmetric extension at the edges of each beat window. The extension reflects samples from that same window.

## Previous RR interval by class

The training split provided 42,251 usable intervals after excluding the first retained beat of each of its 18 recordings.

| Class | Usable intervals | Median `rr_pre` (s) |
| --- | ---: | ---: |
| N | 38,143 | 0.758 |
| S | 730 | 0.471 |
| V | 2,986 | 0.514 |
| F | 384 | 0.583 |
| Q | 8 | 0.778 |

As predicted, S beats had a shorter median interval than N beats. V beats also had a shorter median than N, and the middle halves of the S and V distributions overlap. A short previous interval may help distinguish an early beat from N, while beat shape and other timing features may help distinguish S from V. The Q estimate is based on eight intervals.

![Training box plots of the previous RR interval for each beat class](../reports/figures/training_rr_pre_by_class.png)

With `src` on `PYTHONPATH`, run `python -m ecg.plot_rr_pre` to regenerate the plot.

## Combined feature table

`make features` reads the saved beat archive and regenerates `data/processed/features.parquet`. In PowerShell, set `$env:PYTHONPATH = 'src'` and run `python -m ecg.feature_table` with the project environment active.

Each beat appears once in its primary split. The table stores the split, label, record ID, and original sample index alongside the `rr_*`, `morph_*`, and `wav_*` feature columns. For training, select the prefixed columns as model inputs and use `label` as the target. For the patient-disjoint result, filter the test rows to exclude record `202`.

### MLflow trace for a feature build

With the local MLflow server running at `http://127.0.0.1:5000`, add `--trace` to send one feature build trace to the existing experiment `1`.

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m ecg.feature_table --trace
```

The trace records the build, each split's feature generation, and the Parquet write. It captures relative artifact paths, split names, dimensions, and feature configuration. The command prints its trace ID for lookup in MLflow.
