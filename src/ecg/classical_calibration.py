"""Compare top-label confidence and accuracy on the fixed validation split."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.calibration import calibration_curve
from sklearn.metrics import log_loss

from .classical_baseline import build_classical_pipelines
from .classical_tuning import load_grid_winners
from .data.beat_dataset import PROJECT_ROOT
from .data.split import record_splits

CONFIDENCE_BINS = np.linspace(0, 1, 11)
DISPLAY = {
    "logistic_regression_features": ("Logistic regression", "#a24f17"),
    "random_forest_features": ("Random Forest", "#147481"),
    "hist_gradient_boosting_features": ("HistGradientBoosting", "#67469b"),
}


def top_label_calibration(y_true, probabilities, classes) -> dict:
    """Compute accuracy, confidence, and calibration from class probabilities."""
    if (
        probabilities.ndim != 2
        or probabilities.shape != (len(y_true), len(classes))
        or not len(y_true)
    ):
        raise ValueError(
            "Expected a nonempty probability matrix aligned to labels and classes."
        )

    top = probabilities.argmax(axis=1)
    confidence = probabilities[np.arange(len(top)), top]
    correct = np.asarray(classes)[top] == np.asarray(y_true)
    bins = np.searchsorted(CONFIDENCE_BINS[1:-1], confidence, side="right")
    bin_counts = np.bincount(bins, minlength=10)
    bin_confidence = np.bincount(bins, weights=confidence, minlength=10)
    bin_correct = np.bincount(bins, weights=correct, minlength=10)
    fraction_correct, mean_confidence = calibration_curve(
        correct, confidence, pos_label=True, n_bins=10, strategy="quantile"
    )

    return {
        "accuracy": float(correct.mean()),
        "mean_confidence": float(confidence.mean()),
        "confidence_gap": float(confidence.mean() - correct.mean()),
        "ece": float(np.abs(bin_correct - bin_confidence).sum() / len(correct)),
        "log_loss": float(log_loss(y_true, probabilities, labels=classes)),
        "confidence_bin_counts": bin_counts.tolist(),
        "reliability": {
            "mean_confidence": mean_confidence.tolist(),
            "fraction_correct": fraction_correct.tolist(),
        },
    }


def plot_calibration(
    models: dict, beat_count: int, output: Path, *, population: str = "validation"
) -> None:
    import matplotlib.pyplot as plt

    fig, (reliability, histogram) = plt.subplots(
        2,
        1,
        figsize=(8.5, 6.7),
        height_ratios=(3, 1),
        sharex=True,
        layout="constrained",
    )
    reliability.plot([0, 1], [0, 1], "--", color="#65737c", label="Perfect calibration")
    for name, scores in models.items():
        label, color = DISPLAY[name]
        points = scores["reliability"]
        reliability.plot(
            points["mean_confidence"],
            points["fraction_correct"],
            "o-",
            color=color,
            label=label,
        )
        histogram.stairs(
            scores["confidence_bin_counts"], CONFIDENCE_BINS, color=color, linewidth=2
        )

    reliability.set_title(
        f"Top-label calibration on {beat_count:,} {population} beats", loc="left"
    )
    reliability.set_ylabel("Fraction predicted correctly")
    reliability.set(xlim=(0, 1.015), ylim=(0, 1.03))
    histogram.set_xticks(np.linspace(0, 1, 6))
    reliability.legend(loc="upper left", frameon=False)
    histogram.set_xlabel("Confidence in the predicted class")
    histogram.set_ylabel("Beats")
    for ax in (reliability, histogram):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    report_dir = PROJECT_ROOT / "reports" / "baseline"
    winners = load_grid_winners(report_dir / "grid-search.csv")
    config = yaml.safe_load(
        (PROJECT_ROOT / "configs" / "data.yaml").read_text(encoding="utf-8")
    )
    split_ids = record_splits(config)
    table = pd.read_parquet(
        PROJECT_ROOT / "data" / "processed" / "features.parquet",
        engine="pyarrow",
        filters=[("split", "in", ["train", "validation"])],
    )
    train = table.loc[table["split"] == "train"]
    validation = table.loc[table["split"] == "validation"]
    if set(train["record_id"]) != set(split_ids["train"]) or set(
        validation["record_id"]
    ) != set(split_ids["validation"]):
        raise ValueError(
            "Feature table records differ from the configured training and validation splits."
        )

    metadata = ["split", "label", "record_id", "sample_index"]
    X_train = train.drop(columns=metadata)
    X_validation = validation.drop(columns=metadata)
    models = {}
    for name, pipeline in build_classical_pipelines().items():
        params = json.loads(winners[name]["params"])
        pipeline.set_params(**params).fit(X_train, train["label"])
        probabilities = pipeline.predict_proba(X_validation)
        scores = top_label_calibration(
            validation["label"], probabilities, pipeline.classes_
        )
        models[name] = {"params": params, **scores}
        print(
            f"{name}: ECE={scores['ece']:.4f}, log loss={scores['log_loss']:.4f}, "
            f"confidence minus accuracy={scores['confidence_gap']:+.2%}",
            flush=True,
        )

    report = {
        "split": "validation",
        "training_beats": len(train),
        "validation_beats": len(validation),
        "validation_records": sorted(validation["record_id"].unique()),
        "ece_bin_edges": CONFIDENCE_BINS.tolist(),
        "reliability_strategy": "quantile",
        "models": models,
    }
    (report_dir / "validation-calibration.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    figure = PROJECT_ROOT / "reports" / "figures" / "validation_calibration.png"
    plot_calibration(models, len(validation), figure)
    print(
        f"Saved the validation calibration report and {figure.relative_to(PROJECT_ROOT)}"
    )


if __name__ == "__main__":
    main()
