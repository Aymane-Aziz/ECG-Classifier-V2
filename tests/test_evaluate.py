from ecg.evaluate import (
    evaluate_predictions,
    evaluate_tuning_predictions,
    tuning_macro_f1,
)

LABELS = ["N", "S", "V", "F", "Q"]


def test_tuning_score_omits_q_f1_but_counts_q_confusions():
    predictions = ["Q", "S", "V", "F", "N"]
    legacy = evaluate_predictions(LABELS, predictions, LABELS)
    scores = evaluate_tuning_predictions(LABELS, predictions, LABELS)

    assert legacy["macro_f1"] == 0.6
    assert scores["macro_f1"] == tuning_macro_f1(LABELS, predictions) == 0.75
    assert scores["per_class"]["N"]["recall"] == 0
    assert scores["q"]["actual_count"] == scores["q"]["predicted_count"] == 1
    assert scores["q"]["true_q_predicted_as"]["N"] == 1
    assert scores["q"]["predicted_q_from"]["N"] == 1


def test_q_recall_is_unavailable_if_a_fold_has_no_q_beats():
    scores = evaluate_tuning_predictions(["N", "S"], ["Q", "S"], LABELS)
    assert scores["q"]["recall"] is None
    assert scores["q"]["actual_count"] == 0
    assert scores["q"]["predicted_count"] == 1
