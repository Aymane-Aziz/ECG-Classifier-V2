"""Train and compare the classical feature-based models on the fixed split."""

import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .baseline_log import BASELINE_LOG, save_validation_metrics
from .data.beat_dataset import PROJECT_ROOT
from .evaluate import evaluate_predictions


def select_ecg_features() -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "ecg_features",
                "passthrough",
                make_column_selector(pattern=r"^(?:rr|morph|wav)_"),
            ),
        ]
    )


def build_logistic_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("select", select_ecg_features()),
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    solver="newton-cg", class_weight="balanced", max_iter=1000
                ),
            ),
        ]
    )


def build_tree_pipeline(model) -> Pipeline:
    return Pipeline(
        [
            ("select", select_ecg_features()),
            ("impute", SimpleImputer(strategy="median")),
            ("model", model),
        ]
    )


def build_classical_pipelines() -> dict[str, Pipeline]:
    return {
        "logistic_regression_features": build_logistic_pipeline(),
        "random_forest_features": build_tree_pipeline(
            RandomForestClassifier(
                n_estimators=100,
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1,
            )
        ),
        "hist_gradient_boosting_features": build_tree_pipeline(
            HistGradientBoostingClassifier(
                max_iter=100,
                class_weight="balanced",
                random_state=42,
                early_stopping=False,
            )
        ),
    }


def main() -> None:
    config_path = PROJECT_ROOT / "configs" / "data.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    labels = tuple(dict.fromkeys(config["symbol_to_aami"].values()))
    table = pd.read_parquet(
        PROJECT_ROOT / "data" / "processed" / "features.parquet",
        engine="pyarrow",
        filters=[("split", "in", ["train", "validation"])],
    )
    train = table.loc[table["split"] == "train"]
    validation = table.loc[table["split"] == "validation"]

    X_train = train.drop(columns="label")
    X_validation = validation.drop(columns="label")
    results = {}
    print(f"Training beats: {len(train):,}")
    for name, pipeline in build_classical_pipelines().items():
        pipeline.fit(X_train, train["label"])
        predictions = pipeline.predict(X_validation)
        metrics = evaluate_predictions(validation["label"], predictions, labels)
        results[name] = metrics
        print(f"\n{name}")
        print(f"Validation predictions: {len(predictions):,} / {len(validation):,}")
        print(f"Accuracy: {metrics['accuracy']:.2%}")
        print(f"Macro-F1: {metrics['macro_f1']:.4f}")

    save_validation_metrics(results)
    print(f"Saved {BASELINE_LOG.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
