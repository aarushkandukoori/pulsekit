# PulseKit

Real-time, on-device ECG beat classification for Apple platforms — trained in MLX,
deployed with Core ML, integrated as a Swift package with a SwiftUI demo.

**Project site:** [aarushkandukoori.github.io/pulsekit](https://aarushkandukoori.github.io/pulsekit/)

## Why

I co-founded BUMP, a closed-loop wearable for bradycardia
detection. Its detection stack runs server-side: PyTorch models exported to ONNX,
inference in the cloud, alerts pushed back to the device. That architecture works,
but for a medical wearable it is the wrong place for the model to live — every beat
of a patient's ECG leaves the device, alert latency includes a network round trip,
and detection stops when connectivity does.

PulseKit moves that class of model fully on-device. The pipeline is deliberately
end-to-end: train a compact 1D CNN in MLX on MIT-BIH, port the weights to an exact
PyTorch twin, convert with coremltools (fp16 and 6-bit palettized variants), and wrap
inference in a Swift package with streaming R-peak detection and BUMP-style
bradycardia alerting. Privacy by construction, millisecond latency, no connectivity
assumption.

## Architecture

```mermaid
flowchart LR
    A["MIT-BIH<br/>(PhysioNet)"] --> B["MLX training<br/>training/"]
    B --> C["weight port<br/>weights.npz → PyTorch twin"]
    C --> D["coremltools<br/>fp16 + 6-bit palettized"]
    D --> E["Swift package<br/>PulseKit"]
    E --> F["SwiftUI demo<br/>pulse-demo"]
```

The model is a three-block 1D CNN (Conv–BatchNorm–ReLU–MaxPool ×3, global average
pool, two linear layers) over a 1.0 s single-lead window at 360 Hz centered on the
R-peak, z-normalized per window. Output: logits over the five AAMI beat classes
`N, S, V, F, Q`. The Swift side adds a pure-Swift streaming Pan-Tompkins-style
R-peak detector, an `RRMonitor` that mirrors BUMP's bradycardia alert semantics
(HR < 50 bpm sustained ≥ 10 s), and a Canvas-based waveform demo replaying a
bundled MIT-BIH strip.

## Results

Evaluated on DS2 of the de Chazal inter-patient split (22 test records, 49,712
beats; split by record, see the note on the split below).

| Metric | Value |
|---|---|
| Accuracy | **91.6%** |
| Macro-F1 (5-class) | 0.341 |

| Class | Precision | Recall | F1 | n |
|---|---:|---:|---:|---:|
| N (normal) | 0.940 | 0.970 | **0.955** | 44,259 |
| S (supraventricular) | 0.075 | 0.012 | 0.021 | 1,837 |
| V (ventricular) | 0.682 | 0.789 | **0.731** | 3,221 |
| F (fusion) | 0.000 | 0.000 | 0.000 | 388 |
| Q (paced/unknown) | 0.000 | 0.000 | 0.000 | 7 |

![Record 233 excerpt with per-beat predictions](docs/assets/strip_ventricular.png)

**Model selection.** The recipe was chosen by a 7-config sweep
(`training/sweep.py`: class-weight schemes × focal loss × augmentation) scored
only on a 4-record DS1 holdout — DS2 was evaluated exactly once, for the winner.
Early stopping is scored on mean N/S/V F1 because the 5-class macro is dominated
by noise from F and Q, which have 28 and 6 beats in the training split.

**A note on honesty.** These numbers use the de Chazal inter-patient DS1/DS2
protocol: train and test records are disjoint. One caveat: records 201 (train) and
202 (test) come from the same patient, a known quirk of this standard split. That is materially harder than the
intra-patient splits common in blog posts and many papers, where beats from the
same recording land in both train and test and results routinely exceed 99%
accuracy. Inter-patient numbers are lower — and they are the ones that predict how
a model behaves on a patient it has never seen. Every figure in this README comes
from an actual run in this repo.

**Why S is near zero.** Supraventricular ectopic beats mostly look like normal
beats that arrive early: the discriminative signal is prematurity (RR-interval
context), not morphology. A single 1 s window centered on the R-peak carries
almost none of that context, so signal-only models genuinely cannot separate S
from N on unseen patients — this is consistent with the inter-patient literature,
and it is the first thing to fix (de Chazal's original features were morphology
*plus* RR intervals). F fuses N and V morphology and has 388 test beats; Q has 7.

### Latency

Single-window prediction, 1000 runs after 100 warmup (Apple M4):

| Model | Runtime | Median | p99 |
|---|---|---:|---:|
| fp16 (37 KiB) | Core ML via coremltools, CPU only | 0.041 ms | 0.064 ms |
| fp16 | Core ML via coremltools, all units | 0.041 ms | 0.062 ms |
| 6-bit palettized (22 KiB) | Core ML via coremltools, all units | 0.040 ms | 0.103 ms |
| fp16 | Swift, `pulse-bench` | 0.039 ms | 0.115 ms |

CPU-only and all-compute-units are indistinguishable: at ~14k parameters the
model is dispatch-bound, so there is nothing for the Neural Engine to win. For a
wearable that is the right problem to have — ~0.04 ms per beat is ~25,000
beats/s of headroom against a heart producing about one.

Full tables, model sizes, and the parity results in
[docs/benchmarks.md](docs/benchmarks.md).

## Quickstart

Requires macOS 14+, Xcode 15+, and Python 3.10+ with `mlx`, `torch`,
`coremltools`, `wfdb`, and `numpy` (`matplotlib` only to regenerate the
figures with `docs/make_figure.py`).

```sh
# Fetch MIT-BIH into training/data_cache/, then train in MLX
cd training
python fetch_data.py
python sweep.py     # optional: re-run the recipe sweep (DS1 holdout only)
python train.py     # defaults = sweep winner; evaluates DS2 once
python evaluate.py --weights artifacts/weights.npz

# Convert to Core ML, check parity, benchmark
cd ../conversion
python convert.py
python parity.py
python benchmark.py

# Swift package: tests, latency, demo
cd ../swift
swift test
swift run pulse-bench ../models/PulseNet.mlpackage
swift run pulse-demo ../models/PulseNet.mlpackage   # omit the path for detector-only mode
```

## Repo layout

```
training/     MLX data pipeline, model, training, evaluation
conversion/   PyTorch twin, Core ML conversion, parity check, benchmark
models/       committed .mlpackage artifacts (fp16 + 6-bit palettized)
swift/        PulseKit library, pulse-demo (SwiftUI), pulse-bench (CLI)
docs/         benchmark tables
spec/         the frozen engineering contract all components follow
```

## Data license

Training data is the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/)
from PhysioNet, distributed under the
[Open Data Commons Attribution License (ODC-BY) v1.0](https://opendatacommons.org/licenses/by/1-0/).
Records are fetched by `training/fetch_data.py` and cached locally; only a short
demo excerpt (30 s of record 232 — sinus bradycardia with frequent atrial
premature beats) is bundled with the Swift package.

## Limitations

- Single lead (MLII); real devices fuse more signals.
- Beat-level classification only — no rhythm-level analysis (e.g. AF episodes).
- S-class detection is near zero without RR-interval features (see Results);
  the bundled demo strip makes this visible rather than hiding it:

![Demo strip: bradycardia + atrial premature beats](docs/assets/strip_brady_demo.png)

- Not a medical device. Nothing here is cleared for clinical use.
- The demo replays recorded data; it does not acquire live ECG.

## License

[MIT](LICENSE)
