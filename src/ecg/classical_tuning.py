"""Tune the classical models on the same patient folds as the baseline."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV

from .classical_baseline import build_classical_pipelines
from .classical_cv import load_grouped_training_data, make_grouped_folds
from .data.beat_dataset import PROJECT_ROOT
from .evaluate import TUNING_LABELS, tuning_macro_f1

PARAM_GRIDS = {
    "logistic_regression_features": {
        "model__C": [0.1, 1, 10],
    },
    "random_forest_features": {
        "model__max_depth": [12, None],
        "model__min_samples_leaf": [1, 5],
    },
    "hist_gradient_boosting_features": {
        "model__learning_rate": [0.05, 0.1],
        "model__max_depth": [4, None],
        "model__max_iter": [100, 200],
    },
}


def load_grid_winners(report: Path) -> dict[str, dict[str, str]]:
    """Read the first rank-one candidate for each model from the tuning report."""
    winners = {}
    with report.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["rank"] == "1":
                winners.setdefault(row["model"], row)
    if winners.keys() != PARAM_GRIDS.keys() or any(
        row["score_labels"] != " ".join(TUNING_LABELS) for row in winners.values()
    ):
        raise ValueError(
            "Grid search must contain a winner for each model using the current tuning score."
        )
    return winners


def main() -> None:
    train, patients, _ = load_grouped_training_data()
    X = train.drop(columns=["label", "record_id", "sample_index", "split"])
    y = train["label"]
    folds = make_grouped_folds(X, y, patients)
    scorer = make_scorer(tuning_macro_f1, response_method="predict")
    rows = []

    for name, pipeline in build_classical_pipelines().items():
        print(f"Searching {name}", flush=True)
        search = GridSearchCV(
            pipeline,
            param_grid=PARAM_GRIDS[name],
            cv=folds,
            scoring=scorer,
            refit=False,
            error_score="raise",
            verbose=2,
        )
        search.fit(X, y)
        results = search.cv_results_
        print(
            f"{name}: {search.best_params_}, mean macro-F1={search.best_score_:.4f}",
            flush=True,
        )

        for candidate, params in enumerate(results["params"]):
            fold_scores = {
                f"fold_{fold + 1}_macro_f1": results[f"split{fold}_test_score"][
                    candidate
                ]
                for fold in range(len(folds))
            }
            rows.append(
                {
                    "model": name,
                    "params": json.dumps(params, sort_keys=True),
                    "score_labels": " ".join(TUNING_LABELS),
                    "rank": int(results["rank_test_score"][candidate]),
                    "mean_macro_f1": results["mean_test_score"][candidate],
                    "std_macro_f1": results["std_test_score"][candidate],
                    **fold_scores,
                }
            )

    report = PROJECT_ROOT / "reports" / "baseline" / "grid-search.csv"
    report.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=report.parent) as temporary_dir:
        staged = Path(temporary_dir) / report.name
        with staged.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
        staged.replace(report)
    print(f"Saved {len(rows)} candidates to {report.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
