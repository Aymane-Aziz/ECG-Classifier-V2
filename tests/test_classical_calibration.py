import numpy as np

from ecg.classical_calibration import plot_calibration, top_label_calibration


def test_top_label_calibration_uses_correctness_and_counts_certainty_in_last_bin():
    probabilities = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.8, 0.1, 0.1],
            [0.2, 0.6, 0.2],
            [0.0, 1.0, 0.0],
        ]
    )
    scores = top_label_calibration(["N", "V", "S", "N"], probabilities, ["N", "S", "V"])

    assert scores["accuracy"] == 0.5
    np.testing.assert_allclose(scores["mean_confidence"], 0.8)
    np.testing.assert_allclose(scores["confidence_gap"], 0.3)
    np.testing.assert_allclose(scores["ece"], 0.5)
    assert sum(scores["confidence_bin_counts"]) == 4
    assert scores["confidence_bin_counts"][-1] == 1


def test_calibration_plot_creates_its_output_directory(tmp_path):
    probabilities = np.array([[0.8, 0.2], [0.4, 0.6]])
    scores = top_label_calibration(["N", "V"], probabilities, ["N", "V"])
    output = tmp_path / "reports" / "figures" / "calibration.png"

    plot_calibration({"logistic_regression_features": scores}, 2, output)

    assert output.is_file()
