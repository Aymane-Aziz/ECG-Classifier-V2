"""Shared classification metrics for beat predictions."""

from collections.abc import Sequence

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

TUNING_LABELS = ("N", "S", "V", "F")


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


def tuning_macro_f1(y_true, y_pred) -> float:
    """Average N, S, V and F scores over the full set of predictions."""
    return f1_score(
        y_true, y_pred, labels=TUNING_LABELS, average="macro", zero_division=0
    )


def evaluate_tuning_predictions(y_true, y_pred, labels: Sequence[str]) -> dict:
    """Report the tuning score and a separate breakdown for Q."""
    labels = list(labels)
    metrics = evaluate_predictions(y_true, y_pred, labels)
    metrics["macro_f1"] = tuning_macro_f1(y_true, y_pred)

    q = metrics["per_class"].pop("Q")
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    q_index = labels.index("Q")
    q["actual_count"] = int(q.pop("support"))
    q["predicted_count"] = int(matrix[:, q_index].sum())
    if q["actual_count"] == 0:
        q["recall"] = None
    q["true_q_predicted_as"] = dict(zip(labels, matrix[q_index].tolist()))
    q["predicted_q_from"] = dict(zip(labels, matrix[:, q_index].tolist()))
    metrics["q"] = q
    return metrics
