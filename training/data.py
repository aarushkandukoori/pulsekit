"""MIT-BIH data loading: cached npz records -> AAMI-labeled, z-normalized beat windows.

Implements the inter-patient de Chazal DS1/DS2 protocol from spec/SPEC.md.
"""

import os

import numpy as np

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_cache")

DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124,
       201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212,
       213, 214, 219, 221, 222, 228, 231, 232, 233, 234]

CLASSES = ["N", "S", "V", "F", "Q"]

AAMI_MAP = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V",
    "F": "F",
    "/": "Q", "f": "Q", "Q": "Q",
}

WINDOW = 360  # 1.0 s at 360 Hz
HALF = WINDOW // 2
SEED = 20260819


def load_record_windows(rec):
    """Return (windows, labels) for one cached record.

    Windows are float32 (n, 360), centered on annotated R-peaks (reflection
    padding at record edges) and z-normalized per window. Labels are int
    indices into CLASSES; non-beat annotations are dropped.
    """
    path = os.path.join(CACHE_DIR, f"{rec}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not cached — run fetch_data.py first")
    data = np.load(path)
    signal = data["signal"]
    samples = data["ann_sample"]
    symbols = data["ann_symbol"]

    keep = np.array([sym in AAMI_MAP for sym in symbols])
    samples = samples[keep]
    labels = np.array([CLASSES.index(AAMI_MAP[sym]) for sym in symbols[keep]],
                      dtype=np.int64)

    padded = np.pad(signal, HALF, mode="reflect")
    # After padding, the window for R-peak s is padded[s : s + WINDOW].
    windows = np.stack([padded[s:s + WINDOW] for s in samples])

    mean = windows.mean(axis=1, keepdims=True)
    std = windows.std(axis=1, keepdims=True)
    windows = (windows - mean) / (std + 1e-8)
    return windows.astype(np.float32), labels


def load_split(records):
    """Concatenate windows/labels for a list of record ids."""
    xs, ys = zip(*(load_record_windows(rec) for rec in records))
    return np.concatenate(xs), np.concatenate(ys)


def ds1_train_holdout(records=None, seed=SEED, n_hold=None):
    """Split record ids (default DS1) into (train_records, holdout_records).

    Record-level split: `n_hold` records (default 10%, min 1) are held out for
    early stopping so no patient appears in both sets. MIT-BIH records differ
    wildly in class mix, so the seeded draw is redrawn until the holdout
    contains at least one N, S and V beat — otherwise its macro-F1 is a
    useless stopping signal. Deterministic for a given seed and cache contents.
    """
    records = DS1 if records is None else list(records)
    rng = np.random.default_rng(seed)
    if n_hold is None:
        n_hold = max(1, round(0.1 * len(records)))
    if not 1 <= n_hold < len(records):
        raise ValueError(f"n_hold must be in [1, {len(records) - 1}], got {n_hold}")
    for _ in range(100):
        order = rng.permutation(records)
        holdout = order[:n_hold].tolist()
        _, labels = load_split(holdout)
        counts = np.bincount(labels, minlength=len(CLASSES))
        if all(counts[CLASSES.index(c)] > 0 for c in ("N", "S", "V")):
            return sorted(order[n_hold:].tolist()), sorted(holdout)
    raise RuntimeError("no holdout draw with N/S/V coverage in 100 tries")


def class_weights(labels, scheme="sqrt"):
    """Per-class loss weights.

    Schemes: `none` (uniform), `sqrt` (sqrt inverse frequency — mild),
    `inv10` / `inv50` (inverse frequency, max/min ratio capped at 10x / 50x).
    Full inverse-frequency weighting over-predicts minority classes badly on
    unseen patients; milder schemes trade a little minority recall for far
    fewer false alarms.
    """
    counts = np.bincount(labels, minlength=len(CLASSES)).astype(np.float64)
    if scheme == "none":
        weights = np.ones_like(counts)
    else:
        weights = 1.0 / np.maximum(counts, 1.0)
        if scheme == "sqrt":
            weights = np.sqrt(weights)
        elif scheme in ("inv10", "inv50"):
            cap = 10.0 if scheme == "inv10" else 50.0
            weights = np.minimum(weights, cap * weights.min())
        else:
            raise ValueError(f"unknown class-weight scheme {scheme!r}")
    weights /= weights.mean()
    return weights.astype(np.float32)
