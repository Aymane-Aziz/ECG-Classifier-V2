# Week 1 experiment log

## Day 5 hypothesis recorded before fitting

- Random beat split expected macro-F1: **0.80**.
- Patient-level split expected macro-F1: **0.55**.
- Expected gap: **0.25 macro-F1**.
- Expected largest recall drop: **F**. Record `208` accounts for 372 of the 414 F beats in DS1. A random split can expose the model to F beats from `208` in training. A grouped fold holding out `208` leaves at most 42 F beats for training.

## Day 5 observed results

| Split | Pooled macro-F1 | Pooled accuracy | Pooled F recall |
|---|---:|---:|---:|
| Random beat split, mean of three seeds | 0.6840 | 98.30% | 64.73% |
| Patient-grouped split | 0.3023 | 90.09% | 0.00% |

The observed macro-F1 gap was 0.3818. F had the largest recall drop.
The grouped fold that held out record `208` had 37 F beats for training
and correctly classified 0 of its 377 held-out F beats.
All fold-level results are in [leakage_results.csv](../reports/leakage_results.csv).

## Day 6 leakage analysis

We predicted macro-F1 of 0.80 for the random beat split and 0.55 for the patient-level split, with F recall dropping the most. Using the same fixed Random Forest on 51,008 beats from 22 DS1 records, we measured macro-F1 of 0.684 across three random-split runs and 0.302 with patient-level folds, a gap of 0.382 versus the predicted 0.250. Accuracy fell by 8.20 percentage points, from 98.30% to 90.09%, and nearly 90% of the beats were N. The random split allows the model to train on beats from patients it will also see during evaluation, so it can use patient-specific ECG patterns that may differ in unseen patients. As predicted, F recall dropped the most, from 64.73% to zero, and S recall also fell from 54.20% to zero. Record `208` supplied 372 of the 414 F beats, so the fold holding it out had only 37 F beats to train on and correctly classified none of its 377 held-out F beats. That concentration, along with just eight Q beats in all of DS1, makes rare-class recall sensitive to which patients are sampled.

![Grouped bars showing pooled recall and beat counts for all five DS1 classes](../reports/figures/leakage_per_class_recall.png)

For each run and class, pooled recall divides the total correctly classified held-out beats by the total actual beats of that class across all five folds. The random-split bars average those pooled recalls across three seeds.

## Week 2 Day 2 RR feature hypotheses

Many S beats arrive early and can have a waveform similar to N beats. The interval from the previous beat may help distinguish them. [Study on RR intervals and beat shape](https://onlinelibrary.wiley.com/doi/10.1155/2014/712474)

- On the training split, the median `rr_pre` for S beats will be shorter than for N beats.
- In a later comparison using the same model and patient-grouped folds with and without RR features, S recall will gain the most of any class.

## Week 2 Day 4 tuning score

The tuning objective is macro-F1 over `N`, `S`, `V`, and `F`. Training, prediction, and accuracy still include all five classes. For example, predicting `Q` for an actual `S` beat still lowers S recall. The training split contains eight Q beats, and two grouped folds had zero actual Q beats.

The tuning report gives Q its own section with precision, recall, F1, actual and predicted counts, and the counts of confusions in both directions. It records Q recall as unavailable when the fold contains zero actual Q beats.

The [Week 1 leakage results](../reports/leakage_results.csv), [fixed-split baselines](../reports/baseline-logs.json), and [original grouped-CV results](../reports/baseline-cv.json) used macro-F1 over all five classes. The [four-class grouped-CV report](../reports/baseline-cv-tuning.json) applies the new score to the existing held-out predictions. Model selection will use the mean score across the grouped folds.

## Week 2 Day 5 hypotheses recorded before tuning

- **Model ranking.** With all feature groups, I expect HistGradientBoosting to lead logistic regression, followed by Random Forest, based on the order of their mean four-class macro-F1 scores before tuning.
- **Hardest class.** Of the four scored classes, I expect F to have the lowest pooled recall. Record `208` contributes 372 of the 384 training F beats, so holding it out leaves very few F examples for fitting.
- **Feature comparison.** For the later ablation, I expect RR-only to trail morphology plus wavelets by roughly 0.05 mean macro-F1 because waveform shape can help distinguish classes with overlapping RR intervals. I expect RR features to be especially helpful for S when added to the shape features.

## Week 2 Day 5 grid search

The search evaluated 15 settings across the same five patient-grouped training folds as the baseline. It ranked settings by mean macro-F1 over N, S, V, and F. All five labels, including Q, remained in training.

| Model | Best parameters | Default mean macro-F1 | Tuned mean macro-F1 ± fold SD |
| --- | --- | ---: | ---: |
| Logistic regression | `C=10` | 0.4462 | 0.4492 ± 0.0837 |
| Random Forest | `max_depth=12`, `min_samples_leaf=5` | 0.4293 | 0.4818 ± 0.0962 |
| HistGradientBoosting | `learning_rate=0.05`, `max_depth=4`, `max_iter=200` | 0.4642 | 0.4829 ± 0.0958 |

HistGradientBoosting came first as expected, and Random Forest moved ahead of logistic regression. The two tree models were only about 0.001 apart, much smaller than their fold-to-fold variation. The hardest-class and feature-group hypotheses will be checked with the selected settings during the ablation.

The [candidate report](../reports/baseline/grid-search.csv) contains all 75 fold scores. To regenerate it, run `python -m ecg.classical_tuning` with `src` on `PYTHONPATH` after building the feature table.

## Week 2 Day 5 feature ablation

The ablation used the same five patient-grouped training folds and the winning HistGradientBoosting settings (`learning_rate=0.05`, `max_depth=4`, `max_iter=200`) for every feature set. Macro-F1 averages N, S, V, and F. S recall uses all 730 held-out S beats across the five folds.

| Feature set | Features | Mean macro-F1 ± fold SD | Pooled S recall |
| --- | ---: | ---: | ---: |
| RR only | 6 | 0.3989 ± 0.0663 | 20.27% (148/730) |
| Morphology and wavelets | 34 | 0.3975 ± 0.0927 | 5.75% (42/730) |
| All features | 40 | 0.4829 ± 0.0958 | 20.55% (150/730) |

Adding RR to morphology and wavelets correctly classified 108 more S beats, raising pooled S recall by 14.79 percentage points. The improvement appeared in four folds, with 78 additional correct S predictions in fold 4. The two feature sets used separately were nearly tied on mean macro-F1, so the expected 0.05 advantage for morphology and wavelets did not appear. All three feature sets correctly classified zero of the 384 F beats.

The [ablation report](../reports/baseline/feature-ablation.csv) contains fold and pooled metrics, class counts, and Q results. Run `python -m ecg.classical_ablation` with `src` on `PYTHONPATH` after the grid search to regenerate it.

## Week 2 Day 5 MLflow tracking

The local `ecg-classical-baselines` experiment records one run per model using its winning grid settings and all 40 features. Each run stores the classifier parameters, mean and standard deviation of four-class macro-F1, pooled per-class recall and support, and a `cv-report.json` artifact with the full fold results. The three tracked runs reproduced all 15 winning grid-search fold scores.

The [tuned CV report](../reports/baseline/tuned-cv.csv) links each row to its MLflow run ID. From the project root in PowerShell, use the project environment to run the tracking step again or start the local dashboard.

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m ecg.classical_tracking
.\.venv\Scripts\mlflow.exe server --backend-store-uri sqlite:///mlruns/tracking.db --host 127.0.0.1 --port 5000
```

Open [the MLflow dashboard](http://127.0.0.1:5000) and select `ecg-classical-baselines`.

## Week 2 Day 6 calibration hypotheses

1. I expect HistGradientBoosting to have the largest positive gap between mean top-label confidence and accuracy. A positive gap means the model is overconfident on average.
2. I expect class weighting to shift some predicted probability toward rare classes. Isolating its effect would require comparing the same model settings with and without class weighting.

### Fixed-validation calibration check

We used the selected grid settings to fit all three pipelines on 42,269 training beats and measured confidence on 8,739 beats from the four fixed validation records. Top-label expected calibration error (ECE) uses ten equal-width confidence bins and weights each absolute confidence–accuracy gap by the number of beats in that bin. The reliability curves use quantile bins.

| Model | Mean confidence | Accuracy | Confidence minus accuracy | ECE | Log loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 83.40% | 71.83% | +11.58 pp | 0.1158 | 1.1238 |
| Random Forest | 85.81% | 93.60% | −7.79 pp | 0.0779 | 0.2966 |
| HistGradientBoosting | 96.45% | 93.86% | +2.59 pp | 0.0262 | 0.3285 |

Logistic regression had the largest positive confidence gap on validation. HistGradientBoosting had the lowest top-label ECE, and Random Forest had the lowest log loss. The class-weighting hypothesis remains open because all three runs used class weights.

The [validation calibration report](../reports/baseline/validation-calibration.json) contains the bin counts and reliability points. Run `python -m ecg.classical_calibration` with `src` on `PYTHONPATH` after the grid search to regenerate it.

![Validation reliability diagram and confidence histogram](../reports/figures/validation_calibration.png)

### Baseline freeze

The `baseline-frozen` tag records the [frozen baseline configuration](../configs/baseline-frozen.yaml) and the pipeline code for the final DS2 evaluation. The configuration lists all 40 feature columns, the selected settings for each model, the beat archive fingerprint, and the train, validation, and test split names. It fixes the four-class macro-F1 score and separate Q reporting.

Fit each pipeline on the 18 configured training recordings. Score the published DS2 benchmark, then use the same fitted model's predictions to score the patient-disjoint subset with record `202` excluded. The split definitions and patient exception come from [the data configuration](../configs/data.yaml).

### Frozen DS2 evaluation

Each frozen pipeline was fitted on 42,269 training beats. Validation accuracy reproduced the rehearsal results. The full DS2 benchmark contains 49,697 beats from 22 records. Filtering the saved predictions to remove the 2,136 beats from record `202` leaves 47,561 beats from 21 patient-disjoint records.

| Model | DS2 accuracy | DS2 macro-F1 | Patient-disjoint accuracy | Patient-disjoint macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 84.12% | 0.6086 | 84.11% | 0.6130 |
| Random Forest | 89.53% | 0.5647 | 89.19% | 0.5622 |
| HistGradientBoosting | 88.73% | 0.5791 | 88.53% | 0.5789 |

Logistic regression had the highest four-class macro-F1 on both sets and recovered 61.84% of the 1,837 S beats on full DS2. Random Forest had the highest accuracy and recovered 13.55% of S beats. HistGradientBoosting recovered 26.18% of S beats. Removing `202` changed macro-F1 by less than 0.005 for each model.

The [final evaluation report](../reports/baseline/final-ds2.json) contains per-class metrics and counts, separate Q results, and raw and row-normalized confusion matrices. Rows represent actual labels, columns represent predictions, and rows with no actual examples have zero entries in the normalized matrix. The [per-record CSV](../reports/baseline/final-ds2-by-record.csv) lists DS2 accuracy and V recall alongside the beat counts for each recording. V recall is blank when a recording contains zero V beats.

Run `python -m ecg.classical_final` with `src` on `PYTHONPATH` to regenerate the reports. The command reuses the saved `data/processed/baseline_final_predictions.parquet` when the frozen inputs match.

### Frozen DS2 calibration

The calibration diagnostics read the saved DS2 probabilities from the frozen evaluation. Top-label ECE uses ten equal-width confidence bins, and the reliability plots use ten quantile bins. The confidence gap is mean top-label confidence minus accuracy.

| Model | DS2 ECE | DS2 log loss | Patient-disjoint ECE | Patient-disjoint log loss | Patient-disjoint confidence gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 0.0758 | 0.6369 | 0.0768 | 0.6477 | +7.66 pp |
| Random Forest | 0.0404 | 0.2435 | 0.0430 | 0.2466 | −1.93 pp |
| HistGradientBoosting | 0.0694 | 0.3453 | 0.0723 | 0.3522 | +7.18 pp |

Random Forest had the lowest ECE and log loss on both test sets. Logistic regression had the largest positive confidence gap on both sets. The class-weighting hypothesis remains open because the models all used class weights.

The class reliability diagrams use logistic regression, which led the frozen macro-F1 comparison. On the patient-disjoint set, its highest F-probability bin averaged 91.29% predicted probability, and 7.30% of those beats were actually F. The Q curve has just seven positive examples.

The [calibration report](../reports/baseline/final-ds2-calibration.json) contains both DS2 populations, their confidence histograms, and the class-wise reliability points. Run `python -m ecg.classical_test_calibration` with `src` on `PYTHONPATH` to regenerate the report and figures from the cached probabilities.

![Top-label reliability and confidence histogram on patient-disjoint DS2](../reports/figures/ds2_calibration.png)

![Logistic regression class-wise reliability on patient-disjoint DS2](../reports/figures/ds2_class_calibration.png)

### Classical baseline summary

All three models used the `baseline-frozen` recipe and the same 42,269 training beats. On the published DS2 benchmark, logistic regression had the highest four-class macro-F1 (**0.6086**) and Random Forest had the highest accuracy (**89.53%**). Logistic regression also led on the patient-disjoint subset (**0.6130** macro-F1). Excluding record `202` changed each model's macro-F1 by less than 0.005.

| DS2 class | Actual beats | Logistic regression P / R / F1 | Random Forest P / R / F1 | HistGradientBoosting P / R / F1 |
| --- | ---: | ---: | ---: | ---: |
| N | 44,245 | 98.16 / 84.64 / 90.90 | 95.99 / 92.41 / 94.17 | 96.70 / 91.01 / 93.77 |
| S | 1,837 | 46.50 / 61.84 / 53.08 | 47.61 / 13.55 / 21.10 | 45.33 / 26.18 / 33.20 |
| V | 3,220 | 86.78 / 89.07 / 87.91 | 91.95 / 94.35 / 93.13 | 88.92 / 96.74 / 92.67 |
| F | 388 | 6.18 / 91.24 / 11.57 | 9.78 / 82.47 / 17.48 | 6.68 / 60.05 / 12.02 |
| Q | 7 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |

P, R, and F1 are precision, recall, and F1 as percentages. The dominant errors differed by model. Logistic regression caught 354 of the 388 F beats and also labeled 5,126 N beats as F, which drove F precision down to 6.18%. The two tree models often predicted N for an actual S beat: 1,536 times for Random Forest and 1,228 times for HistGradientBoosting. HistGradientBoosting caught the most V beats, with 96.74% recall. All three missed the seven Q beats.

Random Forest had the lowest DS2 ECE (0.0404) and log loss (0.2435). The class-wise calibration plot exposed a different issue for logistic regression: on the patient-disjoint set, its highest F-probability bin averaged 91.29% predicted and 7.30% observed.

For the CNN, the primary classical reference is **0.6130 patient-disjoint macro-F1** on the same four scored classes, with **0.6086** on the published benchmark. The per-class comparison should track the trade-off between detecting S and F beats and producing false positives. Keep the training records, test subsets, and metric definitions fixed for that comparison.

The [MLflow experiment](http://127.0.0.1:5000/#/experiments/1) contains one final run per model with the tag `stage=frozen_ds2`. Each run logs the scores and calibration metrics for both test sets and includes its confusion matrices and reliability points in `ds2-report.json`. Run `python -m ecg.classical_final_tracking` with `src` on `PYTHONPATH` and the local server running to log the saved reports. The command reuses completed runs for the same reports.

## Week 2 reproducibility checks

The clean build used GNU Make 4.4.1, Python 3.13.12, and scikit-learn 1.6.1. The build directory started with the source, configs, and raw MIT-BIH records. Running `make data && make features && make baseline` reproduced the beat archive, beat metadata, and feature table byte for byte. The table held 100,705 beats across 44 columns.

All 15 grid-search candidates and 18 feature-ablation rows matched exactly, as did the validation calibration report and both DS2 classification reports. The 175,308 predicted labels matched exactly. The largest absolute differences were `4.44e-16` in the saved probabilities and `1.11e-16` in the DS2 calibration report. All three calibration plots matched pixel for pixel.

Refitting the tuned models on the five grouped folds reproduced all 18 metric rows in the MLflow export, including the pooled row for each model. The replay used the existing export for comparison and read the tuned settings from the saved grid report.

Ruff 0.17.7 passed lint and format checks on `src` and `tests`. `pip check` passed and pytest passed all 24 tests. In a separate copy, removing record grouping from the rolling RR average made the independence test fail on `rr_local_avg`. The test passed again after restoring the grouping. A regression test covers the clean-build fix that creates the calibration plot's output directory.

## Week 3 CNN protocol

- Reuse the Week 2 training and validation records. Use validation to choose the best epoch and configuration. Keep DS2 sealed until after the Week 4 freeze.
- Compute one global mean and standard deviation from the training beats. Apply those same statistics to both training and validation beats inside the Dataset.
- Train with unweighted cross-entropy across all five classes.
- Use validation macro-F1 over N, S, and V for early stopping. Log validation loss and per-class results separately, including F recall and its support of 30 beats.

## Week 3 Day 2 CNN hypothesis

The morphology-and-wavelet HistGradientBoosting pipeline used the 34 features and winning settings from the Week 2 ablation. Fitting it on the 42,269 training beats and scoring the same 8,739 validation beats planned for the CNN gave 0.363 macro-F1 over N, S, and V. S recall was 1.9% (4/214) and V recall was 61.7% (494/801). V precision was 24.7%. [Week 2 feature ablation](../reports/baseline/feature-ablation.csv)

Before training, the working prediction for the first CNN is about 0.50 validation macro-F1, 5–10% S recall, and 70–80% V recall. The CNN can learn patterns from the waveform, and V has more training examples than S. The expected gain on S is smaller because the input is a single beat window and S accounted for only 1.7% of training beats. Compare recall alongside precision and F1 for both classes.

### One-batch overfit check

Using seed 42, the smoke check sampled one fixed batch of 40 training beats with eight examples per class. AdamW ran for 300 steps at a learning rate of 0.003 with dropout and weight decay set to zero. On that same batch in evaluation mode, cross-entropy fell from 1.6266 to 0.0017 and the correct predictions rose from 8/40 to 40/40. Run `python smoke_overfit_batch.py` with `src` on `PYTHONPATH`. [Smoke check](../smoke_overfit_batch.py)

### Gradient clearing experiment

The prediction was that skipping `optimizer.zero_grad()` would make the loss fall less steadily because gradients from earlier steps would still be present. Both runs used the same batch, seed, model, and optimizer settings and started at loss 1.6266 with 8/40 correct.

| Checkpoint | Clears gradients | Accumulates gradients across updates |
| --- | ---: | ---: |
| Training loss at step 100 | 0.0246 | 1.3183 |
| Training loss at step 200 | 0.0037 | 1.4962 |
| Training loss at step 300 | 0.0016 | 1.3245 |
| Final loss in evaluation mode | 0.0017 | 1.3885 |
| Final correct on the fixed batch | 40/40 | 16/40 |

The mutation failed the one-batch overfit check. The saved smoke script clears gradients before each backward pass.

## Week 3 Day 3 optimizer and seeding

The CNN config uses AdamW with a learning rate of 0.001 and weight decay of 0.0001. Seed 42 initializes the Python and NumPy global random generators, PyTorch, and a dedicated generator for training batch order. The training generator advances across epochs, so a rerun repeats the sequence of shuffles.

Two three-epoch CPU smoke runs used the same 257 training beats and 129 validation beats. Their losses, validation scores, and learning-rate fields matched exactly, and elapsed times varied. Different devices, PyTorch versions, or nondeterministic operations can produce different results with the same seed. [PyTorch reproducibility notes](https://docs.pytorch.org/docs/2.12/notes/randomness.html)

### Checkpoints and early stopping

The default run monitors validation macro-F1 over N, S, and V. Training stops after five epochs without a gain greater than 0.001 from the score that last reset patience. A new peak still updates `best.pt` even if the gain is too small to reset patience. `last.pt` records the most recent completed epoch. The model restores its best weights when training ends.

A three-epoch CPU smoke run on 257 training beats and 129 validation beats recorded macro-F1 scores of 0.0000, 0.3068, and 0.3068. Both checkpoints loaded with the run config, train-only normalization, class order, and Git hash. The best checkpoint was from epoch 2 and the last from epoch 3. A scripted test stopped after epoch 4 and reproduced the epoch 2 logits exactly after loading the best checkpoint.

## Week 3 Day 4 first full CNN run

### Pre-run hypothesis

The working prediction is about **0.50 validation macro-F1** over N, S, and V, compared with **0.363** for the morphology-and-wavelet baseline on the same split. Expect **5–10% S recall** and **70–80% V recall**. S has only 730 training examples and the CNN sees a single beat without RR features. Expect F to struggle because record 208 contributes 372 of its 384 training beats, and the fixed validation split contains only 30 F beats. Q has zero validation examples, so its recall is unavailable.

Expect the last meaningful macro-F1 improvement around epoch **8–12**, with early stopping around epoch **13–17** if the next five epochs fail to improve the score that last reset patience by more than 0.001. The base config uses seed 42 and a 30-epoch cap. The run uses all 42,269 training beats and 8,739 validation beats.

### Observed results

The full CPU run used the base config with four compute threads. Early stopping triggered at epoch **15**, after epoch **10** last reset patience. Epoch **13** raised macro-F1 from 0.41958 to 0.42004. That set a new best by 0.00046, so it updated the checkpoint and used another epoch of patience. Reloading the best checkpoint reproduced the full validation report exactly.

| Validation metric | Hypothesis | CNN at epoch 13 | Morphology and wavelet baseline |
| --- | ---: | ---: | ---: |
| Macro-F1 over N, S, and V | About 0.50 | 0.420 | 0.363 |
| S recall | 5–10% | 0.0% (0/214) | 1.9% (4/214) |
| V recall | 70–80% | 24.7% (198/801) | 61.7% (494/801) |

The CNN improved macro-F1 by 0.057, driven by the increase in N F1 from 0.728 to 0.945. V precision rose from 24.7% to 43.5% and V F1 fell from 0.353 to 0.315. S and F recall were zero throughout the run. Q recall was unavailable because validation contained zero Q beats. Training loss fell from 0.286 to 0.070. Validation loss rose from 0.438 to 0.674 by the end. [Run metrics](../data/runs/cnn_base-x2hp4o_x/metrics.json) · [Epoch history](../data/runs/cnn_base-x2hp4o_x/history.csv) · [Learning curves](../data/runs/cnn_base-x2hp4o_x/learning_curves.png)
