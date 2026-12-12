"""Fit and compare two baselines on the raw beat windows."""

import json

import yaml
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data.beat_dataset import PROJECT_ROOT, load_beat_split
from .evaluate import evaluate_predictions


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(solver="newton-cg", max_iter=1000)),
    ])


def main() -> None:
    config_path = PROJECT_ROOT / "configs" / "data.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    labels = tuple(dict.fromkeys(config["symbol_to_aami"].values()))
    train = load_beat_split("train", config_path=config_path)
    validation = load_beat_split("validation", config_path=config_path)

    models = {
        "logistic_regression": build_pipeline(),
        "dummy_most_frequent": DummyClassifier(strategy="most_frequent"),
    }
    results = {}
    print(f"Training beats: {len(train.labels):,}")
    for name, model in models.items():
        model.fit(train.beats, train.labels)
        predictions = model.predict(validation.beats)
        metrics = evaluate_predictions(validation.labels, predictions, labels)
        results[name] = metrics

        print(f"\n{name}")
        print(f"Validation predictions: {len(predictions):,} / {len(validation.labels):,}")
        print(f"Accuracy: {metrics['accuracy']:.2%}")
        print(f"Macro-F1: {metrics['macro_f1']:.4f}")
        print("Class  Precision  Recall      F1  Support")
        for label, scores in metrics["per_class"].items():
            print(
                f"{label:5}  {scores['precision']:9.4f}  {scores['recall']:6.4f}"
                f"  {scores['f1-score']:6.4f}  {int(scores['support']):7,}"
            )

    log = PROJECT_ROOT / "reports" / "baseline-logs.json"
    log.write_text(
        json.dumps({"split": validation.split, "models": results}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved {log.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
