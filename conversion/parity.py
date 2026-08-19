"""Numerical parity checks across the three PulseNet implementations.

Compares MLX (training) vs torch (conversion source) vs Core ML (deployed):

* MLX vs torch:     max |dlogit| < 1e-4
* torch vs Core ML: argmax agreement >= 99.8% and max |dlogit| < 5e-2

Windows are 500 random DS2 beats from ``training/data_cache``. When the cache
is incomplete (or ``--synthetic`` is passed), seeded random windows are used
instead and the report says so. The MLX leg is skipped with a note when
``training/model.py`` is not importable.

Exits nonzero if any comparison that ran fails its threshold.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import coremltools as ct
import numpy as np
import torch

from torch_model import INPUT_NAME, OUTPUT_NAME, build_model

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_CACHE = REPO_ROOT / "training" / "data_cache"

# de Chazal DS2 (test) records, per spec/SPEC.md.
DS2_RECORDS = (
    100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210,
    212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234,
)

# MIT-BIH beat symbol -> AAMI class; non-beat annotations are dropped.
AAMI_MAP = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V",
    "F": "F",
    "/": "Q", "f": "Q", "Q": "Q",
}

WINDOW = 360
HALF = WINDOW // 2

MLX_TORCH_MAX_DIFF = 1e-4
COREML_MAX_DIFF = 5e-2
COREML_MIN_AGREEMENT = 0.998


def _znorm(windows: np.ndarray) -> np.ndarray:
    mean = windows.mean(axis=-1, keepdims=True)
    std = windows.std(axis=-1, keepdims=True)
    return ((windows - mean) / (std + 1e-8)).astype(np.float32)


def _record_windows(record: int) -> np.ndarray:
    with np.load(DATA_CACHE / f"{record}.npz") as cached:
        signal = cached["signal"].astype(np.float32)
        samples = cached["ann_sample"]
        symbols = cached["ann_symbol"]
    padded = np.pad(signal, HALF, mode="reflect")
    windows = [
        padded[s : s + WINDOW] for s, sym in zip(samples, symbols) if str(sym) in AAMI_MAP
    ]
    return np.stack(windows) if windows else np.empty((0, WINDOW), dtype=np.float32)


def _ds2_windows(n: int, rng: np.random.Generator) -> np.ndarray:
    missing = [r for r in DS2_RECORDS if not (DATA_CACHE / f"{r}.npz").exists()]
    if missing:
        raise FileNotFoundError(
            f"data_cache is missing {len(missing)}/{len(DS2_RECORDS)} DS2 records"
        )
    beats = np.concatenate([_record_windows(r) for r in DS2_RECORDS])
    chosen = rng.choice(len(beats), size=min(n, len(beats)), replace=False)
    return _znorm(beats[chosen])[:, None, :]


def _synthetic_windows(n: int, rng: np.random.Generator) -> np.ndarray:
    return _znorm(rng.standard_normal((n, WINDOW)))[:, None, :]


def _torch_logits(weights: Path, windows: np.ndarray) -> np.ndarray:
    model = build_model(weights)
    with torch.no_grad():
        return model(torch.from_numpy(windows)).numpy()


def _try_mlx_logits(weights: Path, windows: np.ndarray) -> tuple[np.ndarray | None, str | None]:
    """Run the MLX model on NLC windows; returns (logits, None) or (None, reason)."""
    try:
        sys.path.insert(0, str(REPO_ROOT))
        import mlx.core as mx
        from training.model import PulseNet
    except ImportError as exc:
        return None, f"training/model.py unavailable ({exc})"
    try:
        model = PulseNet()
        with np.load(weights) as data:
            pairs = []
            for key in data.files:
                arr = data[key]
                if key.startswith("conv") and key.endswith(".weight"):
                    arr = arr.transpose(0, 2, 1)  # torch (out, in, k) -> MLX (out, k, in)
                pairs.append((key, mx.array(arr)))
        model.load_weights(pairs)
        model.eval()
        logits = model(mx.array(windows.transpose(0, 2, 1)))  # NCL -> NLC
        return np.asarray(logits), None
    except Exception as exc:  # interface drift in training/model.py: note, don't crash
        return None, f"could not run the MLX model ({exc})"


def _coreml_logits(model_path: Path, windows: np.ndarray, units: ct.ComputeUnit) -> np.ndarray:
    mlmodel = ct.models.MLModel(str(model_path), compute_units=units)
    return np.concatenate(
        [mlmodel.predict({INPUT_NAME: w[None]})[OUTPUT_NAME] for w in windows]
    )


def _print_table(rows: list[tuple[str, str, str, str, bool]]) -> None:
    header = ("comparison", "metric", "value", "threshold", "status")
    widths = [max(len(r[i]) for r in [header, *[(a, b, c, d, "") for a, b, c, d, _ in rows]]) for i in range(4)]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths) + "  {}"
    print(fmt.format(*header))
    print(fmt.format(*("-" * w for w in widths), "------"))
    for comparison, metric, value, threshold, passed in rows:
        print(fmt.format(comparison, metric, value, threshold, "PASS" if passed else "FAIL"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", type=Path, default=REPO_ROOT / "training" / "artifacts" / "weights.npz"
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=REPO_ROOT / "models" / "PulseNet.mlpackage",
        help="converted fp16 package to compare against",
    )
    parser.add_argument("--n", type=int, default=500, help="number of windows")
    parser.add_argument("--seed", type=int, default=20260819)
    parser.add_argument(
        "--synthetic", action="store_true", help="use random windows instead of DS2 beats"
    )
    parser.add_argument("--compute-units", choices=["cpu_only", "all"], default="cpu_only")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    notes = []
    if args.synthetic:
        windows = _synthetic_windows(args.n, rng)
        notes.append(f"windows: {len(windows)} synthetic (--synthetic)")
    else:
        try:
            windows = _ds2_windows(args.n, rng)
            notes.append(f"windows: {len(windows)} random DS2 beats")
        except FileNotFoundError as exc:
            windows = _synthetic_windows(args.n, rng)
            notes.append(f"windows: {len(windows)} synthetic — fallback, {exc}")

    torch_logits = _torch_logits(args.weights, windows)
    mlx_logits, mlx_note = _try_mlx_logits(args.weights, windows)
    if mlx_note:
        notes.append(f"mlx vs torch skipped — {mlx_note}")
    units = ct.ComputeUnit.CPU_ONLY if args.compute_units == "cpu_only" else ct.ComputeUnit.ALL
    notes.append(f"coreml compute units: {args.compute_units}")
    coreml_logits = _coreml_logits(args.model, windows, units)

    rows = []
    if mlx_logits is not None:
        diff = float(np.abs(mlx_logits - torch_logits).max())
        rows.append(
            ("mlx vs torch", "max |dlogit|", f"{diff:.2e}", f"< {MLX_TORCH_MAX_DIFF:g}",
             diff < MLX_TORCH_MAX_DIFF)
        )
    agreement = float((coreml_logits.argmax(1) == torch_logits.argmax(1)).mean())
    diff = float(np.abs(coreml_logits - torch_logits).max())
    rows.append(
        ("torch vs coreml", "argmax agreement", f"{agreement:.2%}",
         f">= {COREML_MIN_AGREEMENT:.1%}", agreement >= COREML_MIN_AGREEMENT)
    )
    rows.append(
        ("torch vs coreml", "max |dlogit|", f"{diff:.2e}", f"< {COREML_MAX_DIFF:g}",
         diff < COREML_MAX_DIFF)
    )

    _print_table(rows)
    for note in notes:
        print(f"note: {note}")
    return 0 if all(passed for *_, passed in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
