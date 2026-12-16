"""Track the best epoch and stop when a monitored score stops improving."""

from collections.abc import Mapping
from math import inf, isfinite


class EarlyStopping:
    def __init__(
        self,
        *,
        patience: int,
        monitor: str = "val_macro_f1",
        mode: str = "max",
        min_delta: float = 0.0,
    ) -> None:
        if mode not in ("max", "min"):
            raise ValueError("Early stopping mode must be 'max' or 'min'.")
        if patience < 1 or not isfinite(min_delta) or min_delta < 0:
            raise ValueError(
                "Set positive patience and a finite, nonnegative min_delta."
            )
        self.monitor = monitor
        self.mode = mode
        self.patience = patience
        self.min_delta = min_delta
        self.best_epoch: int | None = None
        self._best_score = -inf
        self._patience_score = -inf
        self._epochs_without_progress = 0

    @property
    def should_stop(self) -> bool:
        return self._epochs_without_progress >= self.patience

    def update(self, epoch: int, metrics: Mapping[str, float]) -> bool:
        """Record the epoch and return whether it sets a new best score."""
        value = metrics[self.monitor]
        if not isfinite(value):
            raise ValueError(f"Expected a finite score for {self.monitor}.")
        score = value if self.mode == "max" else -value

        improved = score > self._best_score
        if improved:
            self._best_score = score
            self.best_epoch = epoch

        if score > self._patience_score + self.min_delta:
            self._patience_score = score
            self._epochs_without_progress = 0
        else:
            self._epochs_without_progress += 1
        return improved
