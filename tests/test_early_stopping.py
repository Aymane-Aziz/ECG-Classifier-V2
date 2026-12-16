import pytest

from ecg.early_stopping import EarlyStopping


@pytest.mark.parametrize(
    ("mode", "scores"),
    [("max", [0.40, 0.50, 0.505, 0.50]), ("min", [0.60, 0.50, 0.495, 0.50])],
)
def test_early_stopping_tracks_best_epoch_and_waits_for_meaningful_progress(
    mode, scores
):
    stopper = EarlyStopping(monitor="score", mode=mode, patience=2, min_delta=0.01)
    improved = []
    stopped = []

    for epoch, score in enumerate(scores, start=1):
        improved.append(stopper.update(epoch, {"score": score}))
        stopped.append(stopper.should_stop)

    assert improved == [True, True, True, False]
    assert stopped == [False, False, False, True]
    assert stopper.best_epoch == 3
