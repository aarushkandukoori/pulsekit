"""Train PulseNet on MIT-BIH DS1 under the inter-patient protocol in spec/SPEC.md.

AdamW + cosine decay, class-weighted (optionally focal) cross-entropy, optional
time-shift/noise augmentation, early stopping on a record-level DS1 holdout.
Checkpoints every epoch so an interrupted run resumes; on success writes
weights.npz, norm_stats.json and metrics.json to --out-dir and removes the
checkpoints. The recipe defaults are the sweep winner (see sweep.py); every
choice that affects the result is recorded in metrics.json.
"""

import argparse
import json
import os
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

import data
from evaluate import compute_metrics, evaluate_ds2, predict
from model import PulseNet, export_weights

DEFAULT_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
PATIENCE = 5
SHIFT_MAX = 20     # augmentation: circular time shift, samples
NOISE_STD = 0.03   # augmentation: Gaussian noise on z-normalized windows


def ckpt_paths(out_dir):
    return {
        "model": os.path.join(out_dir, "checkpoint.npz"),
        "best": os.path.join(out_dir, "checkpoint_best.npz"),
        "opt": os.path.join(out_dir, "checkpoint_opt.npz"),
        "state": os.path.join(out_dir, "checkpoint_state.json"),
    }


def loss_fn(model, x, y, class_w, focal_gamma):
    logits = model(x)
    ce = nn.losses.cross_entropy(logits, y)
    if focal_gamma > 0:
        p_true = mx.take_along_axis(mx.softmax(logits, axis=-1),
                                    y[:, None], axis=-1).squeeze(-1)
        ce = ce * (1 - p_true) ** focal_gamma
    w = class_w[y]
    return (ce * w).sum() / w.sum()


def augment_batch(x, rng):
    """Random circular time shift (±SHIFT_MAX) + Gaussian noise (NOISE_STD).

    Windows are z-normalized, so amplitude scaling would be a no-op; the useful
    invariances are R-peak centering jitter and sensor noise.
    """
    shifts = rng.integers(-SHIFT_MAX, SHIFT_MAX + 1, size=len(x))
    idx = (np.arange(x.shape[1])[None, :] - shifts[:, None]) % x.shape[1]
    x = np.take_along_axis(x, idx, axis=1)
    return x + NOISE_STD * rng.standard_normal(x.shape, dtype=np.float32)


def save_checkpoint(model, opt, state, ckpt):
    model.save_weights(ckpt["model"])
    mx.savez(ckpt["opt"], **dict(tree_flatten(opt.state)))
    with open(ckpt["state"], "w") as f:
        json.dump(state, f, indent=2)


def load_checkpoint(model, opt, ckpt):
    """Restore model/optimizer/progress from disk; None if no checkpoint."""
    if not os.path.exists(ckpt["state"]):
        return None
    model.load_weights(ckpt["model"])
    opt.state = tree_unflatten(list(mx.load(ckpt["opt"]).items()))
    with open(ckpt["state"]) as f:
        return json.load(f)


def clear_checkpoint(ckpt):
    for path in ckpt.values():
        if os.path.exists(path):
            os.remove(path)


def run_epoch(model, opt, step_fn, x_train, y_train, class_w, epoch, augment):
    """One shuffled pass over the training set; returns mean weighted loss."""
    # Seeds derive from the epoch index so a resumed run replays identically.
    mx.random.seed(data.SEED + epoch)
    rng = np.random.default_rng(data.SEED + epoch)
    order = rng.permutation(len(x_train))
    model.train()
    losses = []
    for start in range(0, len(order) - BATCH_SIZE + 1, BATCH_SIZE):
        batch = x_train[order[start:start + BATCH_SIZE]]
        if augment:
            batch = augment_batch(batch, rng)
        loss = step_fn(mx.array(batch[:, :, None]),
                       mx.array(y_train[order[start:start + BATCH_SIZE]]), class_w)
        mx.eval(loss, model.parameters(), opt.state)
        losses.append(loss.item())
    return float(np.mean(losses))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--class-weights", default="inv50",
                        choices=["none", "sqrt", "inv10", "inv50"])
    parser.add_argument("--focal-gamma", type=float, default=0.0)
    parser.add_argument("--augment", action=argparse.BooleanOptionalAction,
                        default=False)
    parser.add_argument("--holdout-records", type=int, default=4,
                        help="DS1 records held out for early stopping")
    parser.add_argument("--out-dir", default=DEFAULT_OUT)
    parser.add_argument("--skip-test", action="store_true",
                        help="model selection runs: never touch DS2")
    parser.add_argument("--train-records", type=int, nargs="+", default=None,
                        help="override DS1 (sanity runs; recorded in metrics.json)")
    parser.add_argument("--test-records", type=int, nargs="+", default=None,
                        help="override DS2 (sanity runs; recorded in metrics.json)")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt = ckpt_paths(args.out_dir)

    train_recs, holdout_recs = data.ds1_train_holdout(
        args.train_records, n_hold=args.holdout_records)
    test_recs = args.test_records or data.DS2

    x_train, y_train = data.load_split(train_recs)
    x_hold, y_hold = data.load_split(holdout_recs)
    if len(x_train) < BATCH_SIZE:
        raise SystemExit(f"need at least {BATCH_SIZE} training beats for one "
                         f"batch, got {len(x_train)} — pass more records")
    class_w = mx.array(data.class_weights(y_train, args.class_weights))
    print(f"train {len(x_train)} beats from {len(train_recs)} records | "
          f"holdout {len(x_hold)} beats from records {holdout_recs}")
    print(f"class counts {np.bincount(y_train, minlength=5).tolist()} "
          f"weights[{args.class_weights}] "
          f"{[round(float(w), 2) for w in class_w.tolist()]} "
          f"focal_gamma {args.focal_gamma} augment {args.augment}")

    mx.random.seed(data.SEED)
    model = PulseNet()
    steps_per_epoch = len(x_train) // BATCH_SIZE
    schedule = optim.cosine_decay(LEARNING_RATE, steps_per_epoch * args.epochs)
    opt = optim.AdamW(learning_rate=schedule)
    opt.init(model.trainable_parameters())

    state = load_checkpoint(model, opt, ckpt) or {
        "epoch": 0, "best_f1": -1.0, "best_epoch": 0,
        "since_improve": 0, "curve": [],
    }
    if state["epoch"]:
        print(f"resumed at epoch {state['epoch']} "
              f"(best NSV-F1 {state['best_f1']:.4f})")

    loss_and_grad = nn.value_and_grad(
        model, lambda m, x, y, w: loss_fn(m, x, y, w, args.focal_gamma))

    def step_fn(x, y, w):
        loss, grads = loss_and_grad(model, x, y, w)
        opt.update(model, grads)
        return loss

    for epoch in range(state["epoch"], args.epochs):
        if state["since_improve"] >= PATIENCE:
            break
        tic = time.time()
        train_loss = run_epoch(model, opt, step_fn, x_train, y_train,
                               class_w, epoch, args.augment)
        model.eval()
        # Early-stop on mean F1 over N/S/V: the 5-class macro is dominated by
        # noise from F and Q, which have a handful of beats in DS1.
        hold_m = compute_metrics(y_hold, predict(model, x_hold))
        hold_f1 = sum(hold_m["per_class"][c]["f1"] for c in ("N", "S", "V")) / 3

        state["curve"].append({"epoch": epoch + 1, "train_loss": round(train_loss, 4),
                               "holdout_nsv_f1": round(hold_f1, 4)})
        if hold_f1 > state["best_f1"]:
            state.update(best_f1=hold_f1, best_epoch=epoch + 1, since_improve=0)
            model.save_weights(ckpt["best"])
        else:
            state["since_improve"] += 1
        state["epoch"] = epoch + 1
        save_checkpoint(model, opt, state, ckpt)

        print(f"epoch {epoch + 1:2d}/{args.epochs}  loss {train_loss:.4f}  "
              f"holdout NSV-F1 {hold_f1:.4f}  "
              f"lr {opt.learning_rate.item():.2e}  ({time.time() - tic:.1f}s)")
        if state["since_improve"] >= PATIENCE:
            print(f"early stop: no improvement for {PATIENCE} epochs")

    if not os.path.exists(ckpt["best"]):
        raise SystemExit("no best checkpoint written — the training loop never "
                         "completed an epoch (check --epochs)")
    model.load_weights(ckpt["best"])
    model.eval()
    holdout_metrics = compute_metrics(y_hold, predict(model, x_hold))
    print(f"best epoch {state['best_epoch']} "
          f"(holdout NSV-F1 {state['best_f1']:.4f})")

    metrics = {
        "seed": data.SEED,
        "config": {
            "epochs": args.epochs, "class_weights": args.class_weights,
            "focal_gamma": args.focal_gamma, "augment": args.augment,
            "holdout_records": args.holdout_records,
            "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
            "patience": PATIENCE,
        },
        "train_records": train_recs,
        "holdout_records": holdout_recs,
        "class_weight_values": [round(float(w), 4) for w in class_w.tolist()],
        "train_curve": state["curve"],
        "best_epoch": state["best_epoch"],
        "holdout_nsv_f1": round(state["best_f1"], 4),
        "holdout": holdout_metrics,
    }
    if not args.skip_test:
        metrics["test_records"] = test_recs
        metrics["ds2"] = evaluate_ds2(model, test_recs)

    export_weights(model, os.path.join(args.out_dir, "weights.npz"))
    with open(os.path.join(args.out_dir, "norm_stats.json"), "w") as f:
        json.dump({"normalization": "per-window z-score"}, f, indent=2)
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    clear_checkpoint(ckpt)

    if args.skip_test:
        print("selection run: DS2 not evaluated")
    else:
        print(f"test macro-F1 {metrics['ds2']['macro_f1']:.4f}  "
              f"accuracy {metrics['ds2']['accuracy']:.4f}")
    print(f"artifacts written to {args.out_dir}")


if __name__ == "__main__":
    main()
