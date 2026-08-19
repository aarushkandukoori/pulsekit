"""PyTorch mirror of PulseKit's MLX-trained beat classifier.

Layer names match the keys in ``training/artifacts/weights.npz`` exactly
(spec/SPEC.md), so the exported weights load one-to-one via :func:`load_npz`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

CLASS_LABELS = ("N", "S", "V", "F", "Q")
INPUT_NAME = "ecg_window"
OUTPUT_NAME = "beat_logits"
INPUT_SHAPE = (1, 1, 360)

_BN_LAYERS = ("bn1", "bn2", "bn3")
_NPZ_KEYS = frozenset(
    [f"conv{i}.{p}" for i in (1, 2, 3) for p in ("weight", "bias")]
    + [f"bn{i}.{p}" for i in (1, 2, 3) for p in ("weight", "bias", "running_mean", "running_var")]
    + [f"fc{i}.{p}" for i in (1, 2) for p in ("weight", "bias")]
)


class PulseNet(nn.Module):
    """1-D CNN mapping a (1, 1, 360) ECG window to (1, 5) AAMI class logits."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(1, 16, kernel_size=7, padding=3)
        self.bn1 = nn.BatchNorm1d(16)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(32)
        self.conv3 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(64)
        self.pool = nn.MaxPool1d(2)
        self.fc1 = nn.Linear(64, 64)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(64, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(torch.relu(self.bn1(self.conv1(x))))
        x = self.pool(torch.relu(self.bn2(self.conv2(x))))
        x = self.pool(torch.relu(self.bn3(self.conv3(x))))
        x = x.mean(dim=2)
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


def load_npz(path: str | Path) -> dict[str, torch.Tensor]:
    """Read an exported ``weights.npz`` into a :class:`PulseNet` state_dict."""
    with np.load(path) as data:
        keys = set(data.files)
        missing, unexpected = sorted(_NPZ_KEYS - keys), sorted(keys - _NPZ_KEYS)
        if missing or unexpected:
            raise ValueError(
                f"{path} does not match the weight contract "
                f"(missing: {missing or 'none'}, unexpected: {unexpected or 'none'})"
            )
        state = {k: torch.from_numpy(np.asarray(data[k], dtype=np.float32)) for k in data.files}
    for bn in _BN_LAYERS:
        state[f"{bn}.num_batches_tracked"] = torch.tensor(0, dtype=torch.long)
    return state


def build_model(path: str | Path) -> PulseNet:
    """Construct a :class:`PulseNet` in eval mode from an exported ``weights.npz``."""
    model = PulseNet()
    model.load_state_dict(load_npz(path))
    return model.eval()
