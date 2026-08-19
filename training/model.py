"""PulseNet: the frozen 1-D CNN architecture from spec/SPEC.md, in MLX.

MLX convolutions are channels-last (N, L, C); the exporter/importer transpose
conv weights to/from torch's channels-first (out, in, kernel) layout so the
npz on disk always matches the contract.
"""

import mlx.core as mx
import mlx.nn as nn
import numpy as np

NUM_CLASSES = 5


class PulseNet(nn.Module):
    """Conv(1->16,k7) -> Conv(16->32,k5) -> Conv(32->64,k3), each with
    BatchNorm/ReLU/MaxPool(2), then GAP -> Linear(64,64) -> Linear(64,5)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 16, kernel_size=7, stride=1, padding=3)
        self.bn1 = nn.BatchNorm(16)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm(32)
        self.conv3 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm(64)
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.fc1 = nn.Linear(64, 64)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(64, NUM_CLASSES)

    def __call__(self, x):
        """x: (N, 360, 1) channels-last -> logits (N, 5)."""
        x = self.pool(nn.relu(self.bn1(self.conv1(x))))
        x = self.pool(nn.relu(self.bn2(self.conv2(x))))
        x = self.pool(nn.relu(self.bn3(self.conv3(x))))
        x = x.mean(axis=1)  # global average pool over time
        x = self.dropout(nn.relu(self.fc1(x)))
        return self.fc2(x)


# (module name, needs conv-layout transpose) pairs driving export/import.
_KEY_MAP = [
    ("conv1", True), ("bn1", False),
    ("conv2", True), ("bn2", False),
    ("conv3", True), ("bn3", False),
    ("fc1", False), ("fc2", False),
]


def export_weights(model, path):
    """Write model weights to `path` as npz with the torch-layout contract keys.

    Conv weights are transposed from MLX (out, kernel, in) to torch
    (out, in, kernel). BatchNorm is exported in eval form (running stats).
    """
    out = {}
    for name, is_conv in _KEY_MAP:
        module = getattr(model, name)
        weight = np.array(module.weight)
        if is_conv:
            weight = weight.transpose(0, 2, 1)
        out[f"{name}.weight"] = weight
        out[f"{name}.bias"] = np.array(module.bias)
        if name.startswith("bn"):
            out[f"{name}.running_mean"] = np.array(module.running_mean)
            out[f"{name}.running_var"] = np.array(module.running_var)
    np.savez(path, **out)


def load_torch_npz(model, path):
    """Load a contract-format npz (torch layout) back into an MLX PulseNet."""
    data = np.load(path)
    updates = []
    for name, is_conv in _KEY_MAP:
        weight = data[f"{name}.weight"]
        if is_conv:
            weight = weight.transpose(0, 2, 1)
        updates.append((f"{name}.weight", mx.array(weight)))
        updates.append((f"{name}.bias", mx.array(data[f"{name}.bias"])))
        if name.startswith("bn"):
            updates.append((f"{name}.running_mean",
                            mx.array(data[f"{name}.running_mean"])))
            updates.append((f"{name}.running_var",
                            mx.array(data[f"{name}.running_var"])))
    model.load_weights(updates, strict=True)
    return model
