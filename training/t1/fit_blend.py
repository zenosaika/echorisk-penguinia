"""Fit the Task 1 blend weights on validation predictions.

In each leave-one-exam-out fold, non-negative weights summing to 1 are fitted to
minimise MAE. The final weights are the mean over folds. The leave-one-out MAE
applies each fold's weights to its held-out exam.

Inputs are the val_preds_seed*.npz / val_predictions.npz files written by
train_cons.py and train_seg_aux.py.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from scipy.optimize import minimize


def load(path):
    d = np.load(path, allow_pickle=True)
    pk = next(k for k in ("pred", "lvef_pred_ensemble") if k in d.files)
    tk = next(k for k in ("true", "lvef_true") if k in d.files)
    return [str(k) for k in d["keys"]], np.asarray(d[pk], float), np.asarray(d[tk], float)


def simplex_fit(X, y):
    def loss(raw):
        w = np.clip(raw, 0, None)
        s = w.sum()
        return 1e9 if s <= 0 else float(np.mean(np.abs(X @ (w / s) - y)))

    k = X.shape[1]
    inits = [np.full(k, 1.0 / k)]
    if k > 1:
        inits.append(np.r_[0.5, np.full(k - 1, 0.5 / (k - 1))])
    best = min((minimize(loss, x0, method="Nelder-Mead",
                         options={"xatol": 1e-7, "fatol": 1e-7, "maxiter": 20000})
                for x0 in inits), key=lambda r: r.fun)
    w = np.clip(best.x, 0, None)
    return w / w.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help="NAME=path.npz")
    ap.add_argument("--out", default="blend_weights.json")
    args = ap.parse_args()

    names, preds, ref_keys, y = [], [], None, None
    for spec in args.arm:
        name, path = spec.split("=", 1)
        keys, p, t = load(path)
        if ref_keys is None:
            ref_keys, y = keys, t
        order = {k: i for i, k in enumerate(keys)}
        preds.append(p[[order[k] for k in ref_keys]])
        names.append(name)
    X = np.stack(preds, 1)

    fold_w, loo_err = [], []
    for i in range(len(y)):
        m = np.ones(len(y), bool); m[i] = False
        w = simplex_fit(X[m], y[m])
        fold_w.append(w)
        loo_err.append(abs(X[i] @ w - y[i]))
    fold_w = np.array(fold_w)
    w_final = fold_w.mean(0); w_final /= w_final.sum()
    blend = X @ w_final

    for n, p in zip(names, X.T):
        print(f"  {n:<10} standalone MAE {np.mean(np.abs(p - y)):.4f}")
    print("  weights (LOO mean): " + ", ".join(f"{n} {w:.3f}" for n, w in zip(names, w_final)))
    print(f"  fold-weight SD max {fold_w.std(0).max():.4f}")
    print(f"  blend MAE on validation {np.mean(np.abs(blend - y)):.4f}; LOO MAE {np.mean(loo_err):.4f}")
    json.dump({"weights": dict(zip(names, w_final.round(4).tolist())),
               "val_mae": float(np.mean(np.abs(blend - y))),
               "loo_mae": float(np.mean(loo_err))}, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
