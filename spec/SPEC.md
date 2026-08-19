# PulseKit — Engineering Spec (contract for all components)

Real-time, on-device ECG beat classification for Apple platforms. Trained in **MLX**,
deployed with **Core ML**, integrated via a **Swift package** with a SwiftUI demo.
Companion project to BUMP's server-side detection stack: same problem, moved on-device.

## Repo layout

```
pulsekit/
  README.md  LICENSE  .gitignore
  spec/SPEC.md
  training/            # Python + MLX
    data.py  model.py  train.py  sweep.py  evaluate.py  fetch_data.py
    data_cache/        # gitignored wfdb downloads
    artifacts/         # weights.npz, norm_stats.json, metrics.json (weights gitignored, metrics committed)
  conversion/
    torch_model.py  convert.py  parity.py  benchmark.py
  models/              # PulseNet.mlpackage, PulseNetPalettized.mlpackage (committed)
  swift/               # Swift package
    Package.swift
    Sources/PulseKit/      # library
    Sources/pulse-demo/    # SwiftUI macOS demo executable (+ bundled demo ECG csv)
    Sources/pulse-bench/   # CLI latency benchmark executable
    Tests/PulseKitTests/
  docs/                # benchmarks.md, benchmark_results.json, figures
```

## Model contract (FROZEN — all components depend on this)

- **Input**: `ecg_window`, Float32, shape `(1, 1, 360)` — 1.0 s single-lead (MLII)
  window at 360 Hz, centered on the R-peak, z-normalized per window
  (subtract window mean, divide by window std + 1e-8).
- **Output**: `beat_logits`, Float32, shape `(1, 5)` — raw logits over AAMI classes
  in order `["N", "S", "V", "F", "Q"]`.
- **Architecture** (exact, so MLX and Torch versions match weight-for-weight):
  - Conv1d(in=1, out=16, kernel=7, stride=1, padding=3) → BatchNorm → ReLU → MaxPool(2)
  - Conv1d(16, 32, kernel=5, padding=2) → BatchNorm → ReLU → MaxPool(2)
  - Conv1d(32, 64, kernel=3, padding=1) → BatchNorm → ReLU → MaxPool(2)
  - Global average pool over time → Linear(64, 64) → ReLU → Dropout(0.3) → Linear(64, 5)
- **Weight export format** (`training/artifacts/weights.npz`), NCL torch layout
  (MLX uses NLC internally; exporter must transpose conv weights to torch's
  `(out, in, kernel)`):
  `conv1.weight (16,1,7)`, `conv1.bias`, `bn1.weight`, `bn1.bias`, `bn1.running_mean`,
  `bn1.running_var`, `conv2.*`, `bn2.*`, `conv3.*`, `bn3.*`,
  `fc1.weight (64,64)`, `fc1.bias`, `fc2.weight (5,64)`, `fc2.bias`.
- BatchNorm exported in eval form (running stats). Dropout inference no-op.

## Data (MIT-BIH Arrhythmia Database, PhysioNet, ODC-BY licensed)

- Fetch per-record via `wfdb.rdrecord(rec, pn_dir="mitdb")` + `rdann`, cache under
  `training/data_cache/` as npz. Lead: MLII where present (fall back to channel 0).
- Beat labels → AAMI mapping:
  N = {N, L, R, e, j}; S = {A, a, J, S}; V = {V, E}; F = {F}; Q = {/, f, Q}.
  Non-beat annotations dropped.
- **Inter-patient split (de Chazal DS1/DS2)** — the honest protocol:
  - DS1 (train): 101,106,108,109,112,114,115,116,118,119,122,124,201,203,205,207,208,209,215,220,223,230
  - DS2 (test):  100,103,105,111,113,117,121,123,200,202,210,212,213,214,219,221,222,228,231,232,233,234
- Windows extracted around annotated R-peak positions (annotation `sample` index),
  360 samples centered (pad edges by reflection if needed).
- Class imbalance: inverse-frequency class weights in the loss (cap weight ratio at 50x).

## Training (MLX)

- AdamW lr 1e-3, cosine decay, batch 256, up to 40 epochs, seed 20260819 everywhere.
- Early stopping (patience 5) on a 4-record DS1 holdout (record-level, redrawn
  deterministically until it has N/S/V coverage), scored by mean F1 over N, S, V —
  the 5-class macro is dominated by noise from F and Q, which have a handful of
  DS1 beats.
- Recipe knobs, selected by `sweep.py` on the holdout ONLY (DS2 is never seen
  during selection; the winner is retrained once without `--skip-test` for the
  single reported DS2 number): `--class-weights {none,sqrt,inv10,inv50}`,
  `--focal-gamma`, `--augment` (circular time shift ±20 samples + Gaussian noise
  σ=0.03 on z-normalized windows). `train.py` defaults are the sweep winner.
- `train.py` writes: `weights.npz`, `norm_stats.json` (empty ok — normalization is
  per-window), `metrics.json` (config, train curve, holdout metrics + DS2 metrics:
  per-class precision/recall/F1, macro-F1, accuracy, confusion matrix, n per class)
  to `--out-dir` (default `artifacts/`).
- `evaluate.py --weights artifacts/weights.npz` reproduces DS2 metrics standalone.
- Progress prints per epoch. Total runtime target: < 15 min on M-series.

## Conversion (Core ML)

- `torch_model.py`: exact torch equivalent, `load_npz(path)` → state_dict.
- `convert.py`: npz → torch → `ct.convert` (ML Program, `minimum_deployment_target=iOS17`,
  compute_precision FLOAT16) → `models/PulseNet.mlpackage`; then 6-bit palettization via
  `coremltools.optimize.coreml` → `models/PulseNetPalettized.mlpackage`.
  Embed metadata: license, class labels, input description.
- `parity.py`: on 500 random DS2 windows — MLX vs torch max |Δlogit| < 1e-4;
  torch vs Core ML (fp16) argmax agreement ≥ 99.8%, max |Δlogit| < 5e-2;
  prints a table, exits nonzero on failure.
- `benchmark.py`: median + p99 single-window latency over 1000 runs after 100 warmup,
  for `CPU_ONLY` vs `ALL` (ANE-eligible) compute units, both mlpackages; writes
  `docs/benchmark_results.json`.

## Swift package

- swift-tools 5.9, platforms: macOS 14+, iOS 17+.
- `PulseKit` library:
  - `ECGPreprocessor`: z-normalize + window extraction (mirrors Python exactly).
  - `RPeakDetector`: lightweight streaming Pan-Tompkins-style detector
    (bandpass via difference filters, squaring, moving-window integration,
    adaptive threshold). Pure Swift, no dependencies.
  - `BeatClassifier`: wraps `MLModel` loaded at runtime from a `.mlpackage`/compiled
    `.mlmodelc` URL (NO Xcode codegen — use `MLModel(contentsOf:)` +
    `MLMultiArray` in/out, names from the contract above). Async-safe.
  - `RRMonitor`: rolling heart rate from RR intervals; bradycardia alert when
    HR < 50 bpm sustained ≥ 10 s (mirrors BUMP's alert semantics).
  - `AAMIClass` enum with the 5 labels.
- `pulse-demo` (SwiftUI, macOS): replays the bundled CSV strip (record 232
  excerpt, 30 s from sample 509385; columns `sample_index,mv`, millivolts) at
  360 Hz ×N speed, draws the waveform with per-beat class chips, live HR,
  brady banner. Canvas-based drawing.
- `pulse-bench` CLI: loads a model path from argv, times 1000 predictions, prints
  median/p99 — the Swift-side latency numbers for the README.
- Tests: R-peak detector finds ≥ 95% of known beat locations on a synthetic
  strip mirroring the demo rhythm; preprocessor z-normalization matches
  hand-computed values; RRMonitor triggers on a synthetic brady RR sequence
  and stays quiet on normal RR.
- `swift build` and `swift test` must pass from `swift/` with no network.

## Integration checklist

Real training → real conversion → parity → benchmarks → fill README/docs numbers →
bundle demo CSV → swift test with real model → push.

## Honesty rules

Every number in README/docs must come from an actual run in this repo. No synthetic
metrics, no invented latency, no cherry-picked split. Inter-patient results are
lower than intra-patient numbers seen in blogs — that is the point; say so.
