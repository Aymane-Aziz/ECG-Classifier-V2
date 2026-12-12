import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from ecg.classical_baseline import build_logistic_pipeline
from ecg.classical_cv import make_grouped_folds, score_pipeline


def test_grouped_folds_hold_out_each_patient_and_row_once():
    groups = pd.Series(np.repeat(["101", "103", "105", "106", "108"], 4))
    y = pd.Series(["N", "S", "N", "S"] * 5)
    X = pd.DataFrame({"rr_pre": np.arange(len(y))})
    folds = make_grouped_folds(X, y, groups)

    assert len(folds) == 5
    for fit_idx, held_idx in folds:
        assert set(groups.iloc[fit_idx]).isdisjoint(groups.iloc[held_idx])
    np.testing.assert_array_equal(
        sorted(np.concatenate([held for _, held in folds])), X.index
    )


def test_grouped_cv_scales_only_imputed_training_rows(monkeypatch):
    values = np.array([0.1, 0.2, np.nan, 0.4, 0.5, 0.6, np.nan, 0.8, 2.0, 3.0])
    X = pd.DataFrame({"rr_pre": values})
    y = pd.Series(["N", "S"] * 5)
    groups = pd.Series(np.repeat(["101", "103", "105", "106", "108"], 2))
    folds = make_grouped_folds(X, y, groups)
    fitted_means = []
    original_fit = StandardScaler.fit

    def record_fit(scaler, *args, **kwargs):
        result = original_fit(scaler, *args, **kwargs)
        fitted_means.append(scaler.mean_[0])
        return result

    monkeypatch.setattr(StandardScaler, "fit", record_fit)
    _, predictions, probabilities = score_pipeline(
        "logistic", build_logistic_pipeline(), X, y, ["N", "S", "Q"], folds
    )

    expected_means = []
    for fit_idx, _ in folds:
        fit_values = values[fit_idx]
        expected_means.append(
            np.where(np.isnan(fit_values), np.nanmedian(fit_values), fit_values).mean()
        )
    np.testing.assert_allclose(fitted_means, expected_means)
    assert len(predictions) == len(y)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    np.testing.assert_array_equal(probabilities["Q"], 0)
