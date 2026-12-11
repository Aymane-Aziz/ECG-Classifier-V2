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
