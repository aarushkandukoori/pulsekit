# Benchmarks

All numbers are produced by real runs in this repo — `conversion/benchmark.py`
(Core ML, writes `docs/benchmark_results.json`) and `swift run pulse-bench`
(Swift-side). Nothing here is estimated.

Hardware: Apple M4 · macOS 26.5.2 · coremltools 9.0

## Single-window latency

1000 predictions after 100 warmup runs, input shape `(1, 1, 360)`.

| Model variant | Compute units | Median (ms) | p99 (ms) |
|---|---|---:|---:|
| PulseNet (fp16) | CPU_ONLY | 0.041 | 0.064 |
| PulseNet (fp16) | ALL | 0.041 | 0.062 |
| PulseNetPalettized (6-bit) | CPU_ONLY | 0.040 | 0.075 |
| PulseNetPalettized (6-bit) | ALL | 0.040 | 0.103 |

Swift (`pulse-bench`, compute units ALL):

| Model variant | Median (ms) | p99 (ms) |
|---|---:|---:|
| PulseNet (fp16) | 0.039 | 0.115 |
| PulseNetPalettized (6-bit) | 0.041 | 0.053 |

CPU-only and all-compute-units are indistinguishable here: at ~14k parameters
the model is dispatch-bound, not compute-bound, so there is nothing for the GPU
or Neural Engine to win. That is the honest reading — and the right outcome for
a wearable: one beat classified in ~0.04 ms is ~25,000 beats/s of headroom
against a heart that produces about one beat per second.

## Model size

| Model variant | On-disk size |
|---|---:|
| PulseNet.mlpackage (fp16) | 37 KiB |
| PulseNetPalettized.mlpackage (6-bit) | 22 KiB |

6-bit palettization shrinks the package 1.7x. At this scale the win is
academic — both variants are trivially small — but the pipeline demonstrates
the coremltools palettization path end-to-end, parity-checked against the
fp16 variant.

## Parity

`conversion/parity.py` on 500 random DS2 windows:

| Comparison | Metric | Value | Threshold |
|---|---|---:|---|
| MLX vs PyTorch twin | max abs logit delta | 2.38e-06 | < 1e-4 |
| PyTorch vs Core ML (fp16) | argmax agreement | 100.00% | >= 99.8% |
| PyTorch vs Core ML (fp16) | max abs logit delta | 1.19e-02 | < 5e-2 |
