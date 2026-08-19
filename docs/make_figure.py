"""Regenerate the README figures from cached MIT-BIH data + trained weights.

Two exhibits, chosen by annotation class mix (never by model output, so the
figures cannot cherry-pick predictions):

- assets/strip_ventricular.png — record 233 excerpt with frequent PVCs, where
  the model's V detection is visible working.
- assets/strip_brady_demo.png — the bundled record 232 demo excerpt (sinus
  bradycardia + atrial premature beats). S beats are largely misread as N,
  which is the single-window limitation discussed in the README; the
  RR-driven bradycardia alert fires regardless.

Run from the repo root after training:
    .venv/bin/python docs/make_figure.py
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "training"))

import data  # noqa: E402
from evaluate import predict  # noqa: E402
from model import PulseNet, load_torch_npz  # noqa: E402

FS = 360
SECONDS = 30
BRADY_BPM = 50
DEMO_EXCERPT_START = 509385  # sample offset of the bundled excerpt in record 232
COLORS = {"N": "#2ca02c", "S": "#ff7f0e", "V": "#d62728",
          "F": "#9467bd", "Q": "#7f7f7f"}


def load_excerpt(rec_id, start):
    rec = np.load(os.path.join(ROOT, "training", "data_cache", f"{rec_id}.npz"))
    signal = rec["signal"][start:start + SECONDS * FS]
    in_win = ((rec["ann_sample"] >= start) &
              (rec["ann_sample"] < start + len(signal)) &
              np.isin(rec["ann_symbol"], list(data.AAMI_MAP)))
    beats = rec["ann_sample"][in_win] - start
    true_syms = [data.AAMI_MAP[s] for s in rec["ann_symbol"][in_win]]
    return signal, beats, true_syms


def pick_pvc_window(rec_id=233, min_v=5):
    """First 30 s window with >= min_v V beats and a majority of N beats."""
    rec = np.load(os.path.join(ROOT, "training", "data_cache", f"{rec_id}.npz"))
    keep = np.isin(rec["ann_symbol"], list(data.AAMI_MAP))
    samples = rec["ann_sample"][keep]
    labels = np.array([data.AAMI_MAP[s] for s in rec["ann_symbol"][keep]])
    for start in range(0, len(rec["signal"]) - SECONDS * FS, FS):
        in_win = (samples >= start) & (samples < start + SECONDS * FS)
        n_v = (labels[in_win] == "V").sum()
        n_n = (labels[in_win] == "N").sum()
        if n_v >= min_v and n_n >= 0.5 * in_win.sum():
            return start
    raise RuntimeError(f"no suitable window in record {rec_id}")


def classify(model, signal, beats):
    padded = np.pad(signal, data.HALF, mode="reflect")
    windows = np.stack([padded[s:s + data.WINDOW] for s in beats])
    windows = ((windows - windows.mean(1, keepdims=True)) /
               (windows.std(1, keepdims=True) + 1e-8)).astype(np.float32)
    return [data.CLASSES[i] for i in predict(model, windows)]


def render(path, signal, beats, true_syms, preds, title, show_hr=False):
    t = np.arange(len(signal)) / FS
    if show_hr:
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(12, 5), sharex=True,
            gridspec_kw={"height_ratios": [2.2, 1]}, constrained_layout=True)
    else:
        fig, ax1 = plt.subplots(figsize=(12, 3.4), constrained_layout=True)

    ax1.plot(t, signal, lw=0.7, color="#1f77b4")
    for beat, true_sym, pred in zip(beats, true_syms, preds):
        ax1.annotate(pred, (beat / FS, signal[beat]),
                     xytext=(0, 14), textcoords="offset points",
                     ha="center", fontsize=9, fontweight="bold",
                     color=COLORS[pred])
        if pred != true_sym:
            ax1.annotate(f"(true {true_sym})", (beat / FS, signal[beat]),
                         xytext=(0, 26), textcoords="offset points",
                         ha="center", fontsize=7, color="#888888")
    ax1.set_ylabel("MLII (mV)")
    ax1.set_title(title)

    if show_hr:
        rr = np.diff(beats) / FS
        hr = 60 / rr
        hr_t = beats[1:] / FS
        ax2.step(hr_t, hr, where="post", color="#333333", lw=1.2)
        ax2.axhline(BRADY_BPM, color="#d62728", ls="--", lw=1)
        for k, below in enumerate(hr < BRADY_BPM):
            if below:
                ax2.axvspan(hr_t[k] - rr[k], hr_t[k], color="#d62728", alpha=0.12)
        ax2.set_ylabel("HR (bpm)")
        ax2.set_xlabel("time (s)")
        ax2.set_ylim(0, max(120, hr.max() + 10))
        ax2.text(0.99, 0.05,
                 f"shaded: HR < {BRADY_BPM} bpm (RRMonitor alert region)",
                 transform=ax2.transAxes, ha="right", fontsize=8, color="#d62728")
    else:
        ax1.set_xlabel("time (s)")

    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    agree = sum(p == s for p, s in zip(preds, true_syms))
    print(f"wrote {path} — {agree}/{len(preds)} beats match the reference labels")


def main():
    model = load_torch_npz(
        PulseNet(), os.path.join(ROOT, "training", "artifacts", "weights.npz"))
    model.eval()
    assets = os.path.join(ROOT, "docs", "assets")

    start = pick_pvc_window()
    signal, beats, true_syms = load_excerpt(233, start)
    render(os.path.join(assets, "strip_ventricular.png"),
           signal, beats, true_syms, classify(model, signal, beats),
           "MIT-BIH record 233 excerpt (DS2, unseen patient) — "
           "per-beat predictions; V = ventricular")

    signal, beats, true_syms = load_excerpt(232, DEMO_EXCERPT_START)
    render(os.path.join(assets, "strip_brady_demo.png"),
           signal, beats, true_syms, classify(model, signal, beats),
           "Bundled demo strip: record 232 (DS2) — sinus bradycardia with "
           "atrial premature (S) beats, mostly misread as N (see Limitations)",
           show_hr=True)


if __name__ == "__main__":
    main()
