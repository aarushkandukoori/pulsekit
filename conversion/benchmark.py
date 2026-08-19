"""Single-window latency benchmark for the converted PulseNet packages.

Times prediction for each package under CPU_ONLY and ALL compute units,
reporting median and p99 over ``--runs`` after ``--warmup`` untimed runs,
and writes the results as JSON.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import coremltools as ct
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

# I/O contract from spec/SPEC.md (kept local so the benchmark never imports torch).
INPUT_NAME = "ecg_window"
INPUT_SHAPE = (1, 1, 360)

PACKAGES = ("PulseNet.mlpackage", "PulseNetPalettized.mlpackage")
COMPUTE_UNITS = (("CPU_ONLY", ct.ComputeUnit.CPU_ONLY), ("ALL", ct.ComputeUnit.ALL))


def _bench(path: Path, units: ct.ComputeUnit, runs: int, warmup: int, window: np.ndarray) -> dict:
    mlmodel = ct.models.MLModel(str(path), compute_units=units)
    inputs = {INPUT_NAME: window}
    for _ in range(warmup):
        mlmodel.predict(inputs)
    times_ms = np.empty(runs)
    for i in range(runs):
        start = time.perf_counter()
        mlmodel.predict(inputs)
        times_ms[i] = (time.perf_counter() - start) * 1e3
    return {
        "median_ms": round(float(np.median(times_ms)), 4),
        "p99_ms": round(float(np.percentile(times_ms, 99)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=REPO_ROOT / "models",
        help="directory containing both .mlpackage bundles",
    )
    parser.add_argument("--runs", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument(
        "--out", type=Path, default=REPO_ROOT / "docs" / "benchmark_results.json"
    )
    args = parser.parse_args()

    rng = np.random.default_rng(20260819)
    window = rng.standard_normal(INPUT_SHAPE)
    window = ((window - window.mean()) / (window.std() + 1e-8)).astype(np.float32)

    results: dict[str, dict[str, dict]] = {}
    print(f"{'package':<28}  {'compute units':<13}  {'median':>9}  {'p99':>9}")
    for package in PACKAGES:
        results[package] = {}
        for name, units in COMPUTE_UNITS:
            stats = _bench(args.models_dir / package, units, args.runs, args.warmup, window)
            results[package][name] = stats
            print(
                f"{package:<28}  {name:<13}  {stats['median_ms']:>6.3f} ms  {stats['p99_ms']:>6.3f} ms"
            )

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "machine": {"platform": platform.platform(), "chip": platform.machine()},
        "runs": args.runs,
        "warmup": args.warmup,
        "latency": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
