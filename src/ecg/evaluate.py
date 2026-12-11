"""Shared classification metrics for beat predictions."""

from collections.abc import Sequence

from sklearn.metrics import accuracy_score, classification_report


def evaluate_predictions(y_true, y_pred, labels: Sequence[str]) -> dict:
    """Report accuracy, macro-F1 over the specified labels, and class metrics."""
    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": report["macro avg"]["f1-score"],
        "per_class": {label: report[label] for label in labels},
    }
