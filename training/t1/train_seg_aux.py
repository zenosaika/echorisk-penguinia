"""Train the Cavity, Hybrid or A2C-Only arm (DualViewMultiTask).

Loss = MSE(LVEF) + lambda_seg * cavity loss [+ lambda_cons * consistency loss]

Cavity loss: Dice + BCE between the decoder output and LV-cavity masks. The ED
mask supervises temporal slot 0 of layer 4 and the ES mask slot 3. A4C targets
are the DeepLabV3 pseudo-labels, replaced by manual masks where we have them;
A2C targets are manual masks only.

Consistency loss (Hybrid, A2C-Only): MSE between the prediction on the clip and
the prediction on the clip rolled by k frames, k uniform in [-max_roll, max_roll],
with no gradient through the rolled pass.

A2C-Only hides the A4C view from the LVEF output (its presence flag is set to 0)
but keeps the A4C cavity loss.

The checkpoint with the lowest validation MAE is saved.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from data import AUG_CFG, EN_MEAN, EN_STD, augment, load_cache, manual_masks_by_exam, per_group_metrics
from models import DualViewMultiTask

ARMS = {
    "cavity": {"batch": 16, "lambda_cons": 0.0},
    "hybrid": {"batch": 8, "lambda_cons": 0.05},
    "a2c_only": {"batch": 8, "lambda_cons": 0.05},
}


def dice_bce_loss(logits, target):
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="mean")
    p = torch.sigmoid(logits)
    inter = (p * target).sum(dim=(1, 2))
    denom = p.sum(dim=(1, 2)) + target.sum(dim=(1, 2))
    dice = 1 - ((2 * inter + 1e-6) / (denom + 1e-6)).mean()
    return bce + dice


def build_seg_targets(keys, auto_labels, manual_masks):
    """Per-exam masks and availability flags for A4C/A2C x ED/ES."""
    n = len(keys)
    auto = np.load(auto_labels, allow_pickle=True)
    assert list(auto["keys"]) == keys, "pseudo-labels must follow the train cache order"
    man = {name: np.zeros((n, 112, 112), np.uint8) for name in ("a4_ed", "a4_es", "a2_ed", "a2_es")}
    has = {name: np.zeros(n, bool) for name in man}
    key_to_idx = {k: i for i, k in enumerate(keys)}
    for key, anns in manual_masks_by_exam(manual_masks).items():
        if key not in key_to_idx:
            continue
        i = key_to_idx[key]
        for view, phase, mask in anns:
            name = ("a4" if view == "A4C" else "a2") + ("_ed" if phase == "ed" else "_es")
            man[name][i] = mask
            has[name][i] = True
    print(f"  manual masks: " + ", ".join(f"{k} {int(v.sum())}" for k, v in has.items()))
    valid = auto["valid"]
    print(f"  pseudo-labels passing the filter: {int(valid.sum())}/{n}")
    masks = {
        "a4_ed": np.where(has["a4_ed"][:, None, None], man["a4_ed"], auto["ed_mask"]),
        "a4_es": np.where(has["a4_es"][:, None, None], man["a4_es"], auto["es_mask"]),
        "a2_ed": man["a2_ed"],
        "a2_es": man["a2_es"],
    }
    flags = {"a4_ed": has["a4_ed"] | valid, "a4_es": has["a4_es"] | valid,
             "a2_ed": has["a2_ed"], "a2_es": has["a2_es"]}
    return masks, flags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list(ARMS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--auto-labels", required=True, help="from data/pseudo_label_deeplab.py")
    ap.add_argument("--manual-masks", required=True, help="from data/rasterize_polygons.py")
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--lr-bb", type=float, default=1e-4)
    ap.add_argument("--lr-new", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup-ep", type=int, default=3)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--n-loops", type=int, default=1)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--loop-dim", type=int, default=64)
    ap.add_argument("--lambda-seg", type=float, default=0.5)
    ap.add_argument("--lambda-cons", type=float)
    ap.add_argument("--max-roll", type=int, default=8)
    ap.add_argument("--no-augment", dest="augment", action="store_false")
    args = ap.parse_args()
    for k, v in ARMS[args.arm].items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    print(vars(args), flush=True)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    a4_va, a2_va, m_va, y_va, keys_va = load_cache("val")
    a4_tr, a2_tr, m_tr, y_tr, keys_tr = load_cache("train")
    print(f"  train N={len(a4_tr)} val N={len(a4_va)}", flush=True)
    seg_masks, seg_flags = build_seg_targets(keys_tr, args.auto_labels, args.manual_masks)

    a4_tr_g = torch.from_numpy(a4_tr).to(device); a2_tr_g = torch.from_numpy(a2_tr).to(device)
    a4_va_g = torch.from_numpy(a4_va).to(device); a2_va_g = torch.from_numpy(a2_va).to(device)
    m_tr_g = torch.from_numpy(m_tr).to(device); m_va_g = torch.from_numpy(m_va).to(device)
    y_tr_g = torch.from_numpy(y_tr).to(device)
    smk = {k: torch.from_numpy(v).to(device) for k, v in seg_masks.items()}
    has = {k: torch.from_numpy(v).to(device) for k, v in seg_flags.items()}
    mean = EN_MEAN.to(device); std = EN_STD.to(device)
    if args.arm == "a2c_only":
        m_tr_g = m_tr_g.clone(); m_tr_g[:, 0] = 0
        m_va_g = m_va_g.clone(); m_va_g[:, 0] = 0

    all_preds, per_seed = [], []
    for seed in [int(s) for s in args.seeds.split(",")]:
        torch.manual_seed(seed); np.random.seed(seed)
        model = DualViewMultiTask(n_loops=args.n_loops, n_heads=args.n_heads,
                                  loop_dim=args.loop_dim, n_frames=32).to(device)
        bb_names = ("stem", "layer1", "layer2", "layer3", "layer4")
        bb, new = [], []
        for name, p in model.named_parameters():
            (bb if name.startswith(bb_names) else new).append(p)
        opt = torch.optim.AdamW([{"params": bb, "lr": args.lr_bb},
                                 {"params": new, "lr": args.lr_new}], weight_decay=args.wd)
        warmup = args.warmup_ep
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda ep: (ep + 1) / warmup if ep < warmup
            else 0.5 * (1 + np.cos(np.pi * (ep - warmup) / max(args.epochs - warmup, 1))))

        n = a4_tr_g.shape[0]
        best = {"mae": 1e9, "ep": -1, "preds": None, "groups": None}
        t0 = time.time()
        for ep in range(args.epochs):
            model.train()
            perm = torch.randperm(n, device=device)
            mse_sum = seg_sum = cons_sum = 0.0
            seen = seg_batches = cons_batches = 0
            for i in range(0, n, args.batch):
                idx = perm[i:i + args.batch]
                xa4 = a4_tr_g[idx].float(); xa2 = a2_tr_g[idx].float()
                if args.augment:
                    xa4 = augment(xa4); xa2 = augment(xa2)
                xa4 = (xa4 - mean) / std; xa2 = (xa2 - mean) / std
                mk = m_tr_g[idx]
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    pred, seg_a4, seg_a2 = model(xa4, xa2, mk, want_seg=True)
                mse = F.mse_loss(pred.float(), y_tr_g[idx])

                seg_loss = torch.zeros((), device=device)
                seg_n = 0
                for name, seg_pred, slot in [("a4_ed", seg_a4, 0), ("a4_es", seg_a4, 3),
                                             ("a2_ed", seg_a2, 0), ("a2_es", seg_a2, 3)]:
                    sel = has[name][idx]
                    if not sel.any():
                        continue
                    seg_loss = seg_loss + dice_bce_loss(seg_pred[:, slot][sel].float(),
                                                        smk[name][idx][sel].float())
                    seg_n += 1
                if seg_n > 0:
                    seg_loss = seg_loss / seg_n
                loss = mse + args.lambda_seg * seg_loss

                if args.lambda_cons > 0:
                    k = int(np.random.randint(-args.max_roll, args.max_roll + 1))
                    if k != 0:
                        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            pred_r = model(torch.roll(xa4, k, dims=2), torch.roll(xa2, k, dims=2), mk)
                        cons_loss = F.mse_loss(pred.float(), pred_r.float().detach())
                        cons_sum += cons_loss.item(); cons_batches += 1
                    else:
                        cons_loss = torch.zeros((), device=device)
                    loss = mse + args.lambda_seg * seg_loss + args.lambda_cons * cons_loss

                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                mse_sum += mse.item() * idx.shape[0]; seen += idx.shape[0]
                if seg_n > 0:
                    seg_sum += seg_loss.item(); seg_batches += 1
            sched.step()

            model.eval()
            preds = []
            with torch.no_grad():
                for i in range(0, a4_va_g.shape[0], args.batch):
                    xa4 = (a4_va_g[i:i + args.batch].float() - mean) / std
                    xa2 = (a2_va_g[i:i + args.batch].float() - mean) / std
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        preds.append(model(xa4, xa2, m_va_g[i:i + args.batch]).float().cpu().numpy())
            preds = np.concatenate(preds, 0)
            mae = float(np.mean(np.abs(preds - y_va)))
            grp = per_group_metrics(y_va, preds)
            if mae < best["mae"]:
                best = {"mae": mae, "ep": ep, "preds": preds.copy(), "groups": grp}
                torch.save(model.state_dict(), out / f"best_seed{seed}.pt")
            print(f"  seed {seed} ep {ep:02d}  mse {mse_sum / seen:7.3f}  "
                  f"seg {seg_sum / max(seg_batches, 1):5.3f}  cons {cons_sum / max(cons_batches, 1):6.3f}  "
                  f"val MAE {mae:.3f}", flush=True)
        all_preds.append(best["preds"])
        per_seed.append({"seed": seed, "best_mae": best["mae"], "best_ep": best["ep"],
                         "groups": best["groups"], "wall_sec": time.time() - t0})
        print(f"  seed {seed}: best val MAE {best['mae']:.3f} at epoch {best['ep']}", flush=True)

    ens = np.mean(all_preds, 0)
    err = ens - y_va
    summary = {"per_seed": per_seed,
               "ensemble": {"mae": float(np.mean(np.abs(err))), "bias": float(np.mean(err)),
                            "pearson": float(np.corrcoef(ens, y_va)[0, 1]), "n_val": len(y_va),
                            "groups": per_group_metrics(y_va, ens)},
               "args": vars(args)}
    (out / "results.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(out / "val_predictions.npz",
                        keys=np.array(keys_va, dtype=object), lvef_true=y_va,
                        lvef_pred_ensemble=ens, lvef_pred_per_seed=np.stack(all_preds, 0))


if __name__ == "__main__":
    main()
