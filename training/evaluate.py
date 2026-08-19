"""Standalone DS2 evaluation: `evaluate.py --weights artifacts/weights.npz`.

Loads the contract-format weight npz into the MLX model and reproduces the
inter-patient test metrics reported in artifacts/metrics.json.
"""

import argparse
import json
import os

import mlx.core as mx
import numpy as np

import data
from model import PulseNet, load_torch_npz


def predict(model, windows, batch_size=1024):
    """Argmax class predictions for float32 windows of shape (n, 360)."""
    preds = []
    for start in range(0, len(windows), batch_size):
        x = mx.array(windows[start:start + batch_size][:, :, None])
        preds.append(np.array(mx.argmax(model(x), axis=1)))
    return np.concatenate(preds)


def compute_metrics(y_true, y_pred):
    """Per-class precision/recall/F1 + macro-F1, accuracy, confusion matrix."""
    k = len(data.CLASSES)
    confusion = np.zeros((k, k), dtype=np.int64)
    np.add.at(confusion, (y_true, y_pred), 1)

    per_class = {}
    f1s = []
    for i, cls in enumerate(data.CLASSES):
        tp = confusion[i, i]
        precision = tp / max(confusion[:, i].sum(), 1)
        recall = tp / max(confusion[i, :].sum(), 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        f1s.append(f1)
        per_class[cls] = {
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1": round(float(f1), 4),
            "n": int(confusion[i, :].sum()),
        }
    return {
        "per_class": per_class,
        "macro_f1": round(float(np.mean(f1s)), 4),
        "accuracy": round(float(np.trace(confusion) / max(len(y_true), 1)), 4),
        "confusion_matrix": confusion.tolist(),
    }


def evaluate_ds2(model, records=None):
    """Metrics dict for the DS2 (or given) records with `model` in eval mode."""
    model.eval()
    windows, labels = data.load_split(records or data.DS2)
    return compute_metrics(labels, predict(model, windows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_weights = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   "artifacts", "weights.npz")
    parser.add_argument("--weights", default=default_weights)
    args = parser.parse_args()

    model = load_torch_npz(PulseNet(), args.weights)
    metrics = evaluate_ds2(model)

    print(f"DS2 ({len(data.DS2)} records, "
          f"{sum(c['n'] for c in metrics['per_class'].values())} beats)")
    print(f"{'class':>5} {'precision':>9} {'recall':>7} {'f1':>7} {'n':>7}")
    for cls, m in metrics["per_class"].items():
        print(f"{cls:>5} {m['precision']:>9.4f} {m['recall']:>7.4f} "
              f"{m['f1']:>7.4f} {m['n']:>7}")
    print(f"macro-F1 {metrics['macro_f1']:.4f}  accuracy {metrics['accuracy']:.4f}")
    print("confusion matrix (rows = true N,S,V,F,Q):")
    print(json.dumps(metrics["confusion_matrix"]))


if __name__ == "__main__":
    main()
