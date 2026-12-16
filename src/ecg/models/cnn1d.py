"""A 1D convolutional classifier for single-lead ECG beats."""

from collections.abc import Sequence

from torch import Tensor, nn


class CNN1D(nn.Module):
    """Map a batch of shape (batch, 1, samples) to five class logits per beat."""

    def __init__(
        self, channels: Sequence[int], kernel_size: int, dropout: float
    ) -> None:
        super().__init__()
        if not channels:
            raise ValueError("Provide at least one convolution block.")

        layers: list[nn.Module] = []
        in_channels = 1
        for out_channels in channels:
            layers.extend(
                [
                    nn.Conv1d(in_channels, out_channels, kernel_size, padding="same"),
                    nn.BatchNorm1d(out_channels),
                    nn.ReLU(),
                    nn.MaxPool1d(kernel_size=2),
                ]
            )
            in_channels = out_channels

        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(start_dim=1),
            nn.Dropout(p=dropout),
            nn.Linear(in_channels, 5),
        )

    def forward(self, waveforms: Tensor) -> Tensor:
        return self.classifier(self.features(waveforms))
