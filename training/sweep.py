"""Recipe sweep for PulseNet, selected on the DS1 holdout only.

Runs each config as a fresh train.py process with --skip-test, so DS2 is never
seen during model selection. The selection metric is the mean holdout F1 over
N, S and V — F and Q have too few holdout beats to rank configs on. The winner
is then retrained by the caller WITHOUT --skip-test for the single reported
DS2 number.

Usage: python sweep.py
"""

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SWEEP_DIR = os.path.join(HERE, "artifacts", "sweep")

# Every config states all three knobs explicitly so runs are independent of
# train.py's defaults (which are set to the winner and could change).
CONFIGS = {
    "inv50": ["--class-weights", "inv50", "--no-augment"],
    "inv10-aug": ["--class-weights", "inv10", "--augment"],
    "sqrt": ["--class-weights", "sqrt", "--no-augment"],
    "sqrt-aug": ["--class-weights", "sqrt", "--augment"],
    "none-aug": ["--class-weights", "none", "--augment"],
    "focal2-aug": ["--class-weights", "none", "--focal-gamma", "2.0", "--augment"],
    "sqrt-focal2-aug": ["--class-weights", "sqrt", "--focal-gamma", "2.0", "--augment"],
}


def selection_score(holdout):
    return sum(holdout["per_class"][c]["f1"] for c in ("N", "S", "V")) / 3


def flags_to_config(flags):
    """The config dict train.py will record for these flags (default-free)."""
    cfg = {"class_weights": None, "focal_gamma": 0.0, "augment": None}
    i = 0
    while i < len(flags):
        if flags[i] == "--class-weights":
            cfg["class_weights"] = flags[i + 1]
            i += 2
        elif flags[i] == "--focal-gamma":
            cfg["focal_gamma"] = float(flags[i + 1])
            i += 2
        elif flags[i] in ("--augment", "--no-augment"):
            cfg["augment"] = flags[i] == "--augment"
            i += 1
        else:
            i += 1
    return cfg


def main():
    results = {}
    for tag, flags in CONFIGS.items():
        out_dir = os.path.join(SWEEP_DIR, tag)
        metrics_path = os.path.join(out_dir, "metrics.json")
        if os.path.exists(metrics_path):
            # A cached run only counts if it was produced by these exact flags.
            with open(metrics_path) as f:
                cached = json.load(f)["config"]
            want = flags_to_config(flags)
            if any(cached.get(k) != v for k, v in want.items()):
                print(f"=== {tag}: cached run is stale "
                      f"(cached {cached}, want {want}) — rerunning")
                os.remove(metrics_path)
        if not os.path.exists(metrics_path):
            print(f"=== {tag}: {' '.join(flags)}")
            subprocess.run(
                [sys.executable, os.path.join(HERE, "train.py"),
                 "--skip-test", "--out-dir", out_dir, *flags],
                check=True)
        with open(metrics_path) as f:
            metrics = json.load(f)
        results[tag] = {
            "score_nsv_f1": round(selection_score(metrics["holdout"]), 4),
            "holdout_macro_f1": metrics["holdout"]["macro_f1"],
            "holdout_accuracy": metrics["holdout"]["accuracy"],
            "per_class_f1": {c: metrics["holdout"]["per_class"][c]["f1"]
                             for c in ("N", "S", "V", "F", "Q")},
            "best_epoch": metrics["best_epoch"],
        }

    ranked = sorted(results.items(), key=lambda kv: -kv[1]["score_nsv_f1"])
    print(f"\n{'config':>16} {'NSV-F1':>7} {'macroF1':>8} {'acc':>7}  per-class F1 [N S V F Q]")
    for tag, r in ranked:
        pcs = " ".join(f"{r['per_class_f1'][c]:.3f}" for c in "NSVFQ")
        print(f"{tag:>16} {r['score_nsv_f1']:>7.4f} {r['holdout_macro_f1']:>8.4f} "
              f"{r['holdout_accuracy']:>7.4f}  [{pcs}]")

    summary = {"winner": ranked[0][0], "results": results}
    with open(os.path.join(SWEEP_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nwinner: {ranked[0][0]}  (summary -> artifacts/sweep/summary.json)")


if __name__ == "__main__":
    main()
