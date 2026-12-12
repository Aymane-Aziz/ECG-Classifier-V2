"""Diagnose calibration from the saved probabilities for the frozen DS2 evaluation."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve

from .classical_calibration import (
    CONFIDENCE_BINS,
    DISPLAY,
    plot_calibration,
    top_label_calibration,
)
from .classical_final import file_sha256
from .data.beat_dataset import PROJECT_ROOT


def class_reliability(rows: pd.DataFrame, labels: list[str]) -> dict:
    """Compare each class's probability with how often it actually occurs."""
    results = {}
    for label in labels:
        actual = rows["label"].eq(label)
        probability = rows[f"probability_{label}"]
        fraction_positive, mean_probability = calibration_curve(
            actual, probability, pos_label=True, n_bins=10, strategy="quantile"
        )
        results[label] = {
            "support": int(actual.sum()),
            "mean_probability": mean_probability.tolist(),
            "fraction_positive": fraction_positive.tolist(),
        }
    return results


def plot_class_reliability(curves: dict, model: str, output: Path) -> None:
    import matplotlib.pyplot as plt

    title, color = DISPLAY[model]
    fig, axes = plt.subplots(
        2, 3, figsize=(10.2, 6.2), sharex=True, sharey=True, layout="constrained"
    )
    for ax, (label, points) in zip(axes.flat, curves.items()):
        ax.plot([0, 1], [0, 1], "--", color="#65737c")
        ax.plot(
            points["mean_probability"], points["fraction_positive"], "o-", color=color
        )
        ax.set_title(f"{label} · {points['support']:,} actual beats", loc="left")
        ax.set(xlim=(-0.015, 1.015), ylim=(-0.015, 1.015))
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes.flat[-1].set_visible(False)
    fig.suptitle(f"{title} class calibration on patient-disjoint DS2")
    fig.supxlabel("Mean predicted probability for the class")
    fig.supylabel("Fraction of beats in the class")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    root = PROJECT_ROOT
    report_dir = root / "reports" / "baseline"
    final = json.loads((report_dir / "final-ds2.json").read_text(encoding="utf-8"))
    if final["frozen_config_sha256"] != file_sha256(
        root / "configs" / "baseline-frozen.yaml"
    ):
        raise ValueError("The final report differs from the frozen configuration.")

    cache = root / "data" / "processed" / "baseline_final_predictions.parquet"
    labels = final["class_labels"]
    # Match scikit-learn's alphabetical class order for multiclass log loss and ties.
    probability_labels = sorted(labels)
    probability_columns = [f"probability_{label}" for label in probability_labels]
    benchmark = pd.read_parquet(
        cache, engine="pyarrow", filters=[("split", "==", "test")]
    )
    excluded = final["subject_disjoint_excluded_records"]
    subsets = {
        "ds2": benchmark,
        "ds2_subject_disjoint": benchmark.loc[~benchmark["record_id"].isin(excluded)],
    }
    best = max(
        final["models"], key=lambda name: final["models"][name]["ds2"]["macro_f1"]
    )
    results = {}
    for split, rows in subsets.items():
        scores = {}
        for model, previous in final["models"].items():
            model_rows = rows.loc[rows["model"] == model]
            probabilities = model_rows[probability_columns].to_numpy()
            expected = previous[split]
            if len(model_rows) != expected["beats"] or not np.allclose(
                probabilities.sum(axis=1), 1
            ):
                raise ValueError(
                    f"Saved probabilities do not match the final report for {model} on {split}."
                )
            predicted = np.asarray(probability_labels)[probabilities.argmax(axis=1)]
            np.testing.assert_array_equal(predicted, model_rows["prediction"])
            metrics = top_label_calibration(
                model_rows["label"], probabilities, probability_labels
            )
            if not np.isclose(metrics["accuracy"], expected["accuracy"]):
                raise ValueError(
                    f"Accuracy does not match the final report for {model} on {split}."
                )
            scores[model] = metrics
            print(
                f"{split} {model}: ECE={metrics['ece']:.4f}, log loss={metrics['log_loss']:.4f}, "
                f"confidence minus accuracy={metrics['confidence_gap']:+.2%}"
            )
        best_rows = rows.loc[rows["model"] == best]
        results[split] = {
            "beats": len(best_rows),
            "models": scores,
            "class_reliability": class_reliability(best_rows, labels),
        }

    output = report_dir / "final-ds2-calibration.json"
    output.write_text(
        json.dumps(
            {
                "freeze_tag": final["freeze_tag"],
                "frozen_config_sha256": final["frozen_config_sha256"],
                "reliability_strategy": "quantile",
                "ece_bin_edges": CONFIDENCE_BINS.tolist(),
                "subject_disjoint_excluded_records": excluded,
                "class_reliability_model": best,
                **results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    figures = root / "reports" / "figures"
    independent = results["ds2_subject_disjoint"]
    plot_calibration(
        independent["models"],
        independent["beats"],
        figures / "ds2_calibration.png",
        population="patient-disjoint DS2",
    )
    plot_class_reliability(
        independent["class_reliability"], best, figures / "ds2_class_calibration.png"
    )
    print(f"Saved {output.relative_to(root)} and both reliability figures.")


if __name__ == "__main__":
    main()
