"""Train the Cons arm (SegGatedDual).

Loss = MSE(LVEF) + lambda_seg * BCE(gate, cavity target) + lambda_cons * MSE(f(x), sg[f(roll_k(x))])

The gate logits on layer 4 (4 x 7 x 7) are trained towards A4C cavity masks
average-pooled to 7 x 7, with the ED target on time slots 0-1 and the ES target on
slots 2-3. Targets are the DeepLabV3 pseudo-labels, replaced by manual masks where
we have them. k is uniform in [-max_roll, max_roll], with k = 0 replaced by max_roll.

Runs in fp32 without augmentation. The checkpoint with the lowest validation MAE is
saved as {"model": state_dict, "ep", "val_mae", "seed"}.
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
from data import EN_MEAN_VAL, EN_STD_VAL, manual_masks_by_exam
from models import SegGatedDual
from paths import CACHE_DIR


def down7(mask_112):
    t = torch.from_numpy(mask_112.astype(np.float32))[None, None]
    return F.avg_pool2d(t, kernel_size=16, stride=16).squeeze().numpy()


def build_seg_targets(keys, auto_labels, manual_masks):
    """(N, 2, 7, 7) [ED, ES] targets and a flag for exams that have them."""
    auto = np.load(auto_labels, allow_pickle=True)
    targets = {}
    for i, k in enumerate(auto["keys"]):
        if auto["valid"][i]:
            targets[str(k)] = np.stack([down7(auto["ed_mask"][i]), down7(auto["es_mask"][i])], 0)
    overrides = 0
    for key, anns in manual_masks_by_exam(manual_masks).items():
        if key not in targets:
            continue
        for view, phase, mask in anns:
            if view == "A4C":
                targets[key][0 if phase == "ed" else 1] = down7(mask)
                overrides += 1
    print(f"  seg targets: {len(targets)} exams, {overrides} manual overrides")
    seg = np.zeros((len(keys), 2, 7, 7), dtype=np.float32)
    has = np.zeros(len(keys), dtype=bool)
    for i, k in enumerate(keys):
        if k in targets:
            seg[i] = targets[k]
            has[i] = True
    return seg, has


def normalise(u8):
    return (u8 - EN_MEAN_VAL) / EN_STD_VAL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--auto-labels", required=True, help="from data/pseudo_label_deeplab.py")
    ap.add_argument("--manual-masks", required=True, help="from data/rasterize_polygons.py")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr-bb", type=float, default=1e-4)
    ap.add_argument("--lr-new", type=float, default=5e-4)
    ap.add_argument("--lambda-seg", type=float, default=0.2)
    ap.add_argument("--lambda-cons", type=float, default=0.05)
    ap.add_argument("--max-roll", type=int, default=8)
    args = ap.parse_args()

    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda")
    print(vars(args), flush=True)

    tr = np.load(CACHE_DIR / "train.npz", allow_pickle=True)
    val = np.load(CACHE_DIR / "val.npz", allow_pickle=True)
    tr_seg, tr_has = build_seg_targets([str(k) for k in tr["keys"]], args.auto_labels, args.manual_masks)
    print(f"  {tr_has.sum()}/{len(tr_has)} train exams get the seg loss")

    tr_a4 = torch.from_numpy(tr["a4c"]).to(device)
    tr_a2 = torch.from_numpy(tr["a2c"]).to(device)
    tr_mask = torch.from_numpy(tr["mask"]).to(device)
    tr_lvef = torch.from_numpy(tr["lvef"]).to(device).float()
    tr_seg_t = torch.from_numpy(tr_seg).to(device).float()
    tr_has_t = torch.from_numpy(tr_has).to(device)
    val_a4 = torch.from_numpy(val["a4c"]).to(device)
    val_a2 = torch.from_numpy(val["a2c"]).to(device)
    val_mask = torch.from_numpy(val["mask"]).to(device)
    val_lvef = torch.from_numpy(val["lvef"]).to(device).float()

    model = SegGatedDual().to(device)
    bb = [p for n, p in model.named_parameters() if n.startswith(("stem", "layer"))]
    new = list(model.seg_head.parameters()) + list(model.head.parameters())
    optim = torch.optim.AdamW([{"params": bb, "lr": args.lr_bb},
                               {"params": new, "lr": args.lr_new}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epochs)

    N = len(tr["keys"])
    best_mae, history = 1e9, []
    for ep in range(args.epochs):
        t0 = time.time(); model.train()
        idx = torch.randperm(N, device=device)
        tot_lvef = tot_seg = tot_cons = 0.0; nb = 0
        for i in range(0, N, args.batch):
            j = min(i + args.batch, N); sel = idx[i:j]
            a4 = normalise(tr_a4[sel].float()); a2 = normalise(tr_a2[sel].float())
            mk = tr_mask[sel]; y = tr_lvef[sel]
            seg_t = tr_seg_t[sel]; has = tr_has_t[sel]

            pred1, s4, _ = model(a4, a2, mk, return_seg=True)
            l_lvef = F.mse_loss(pred1, y)
            if has.any():
                l_seg = F.binary_cross_entropy_with_logits(
                    s4[has].squeeze(1), seg_t[has].repeat_interleave(2, dim=1))
            else:
                l_seg = torch.tensor(0.0, device=device)

            roll = int(np.random.randint(-args.max_roll, args.max_roll + 1))
            if roll == 0:
                roll = args.max_roll
            with torch.no_grad():
                pred2 = model(torch.roll(a4, roll, dims=2), torch.roll(a2, roll, dims=2), mk)
            l_cons = F.mse_loss(pred1, pred2.detach())

            loss = l_lvef + args.lambda_seg * l_seg + args.lambda_cons * l_cons
            optim.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            n = j - i
            tot_lvef += l_lvef.item() * n; tot_seg += l_seg.item() * n
            tot_cons += l_cons.item() * n; nb += n
        sched.step()

        model.eval()
        v_preds = torch.zeros(len(val_lvef), device=device)
        with torch.no_grad():
            for i in range(0, len(val_lvef), args.batch):
                j = min(i + args.batch, len(val_lvef))
                v_preds[i:j] = model(normalise(val_a4[i:j].float()),
                                     normalise(val_a2[i:j].float()), val_mask[i:j])
        val_mae = (v_preds - val_lvef).abs().mean().item()
        print(f"  ep {ep:2d}  lvef {tot_lvef / nb:.3f}  seg {tot_seg / nb:.3f}  "
              f"cons {tot_cons / nb:.3f}  val MAE {val_mae:.3f}  {time.time() - t0:.0f}s", flush=True)
        history.append({"ep": ep, "val_mae": val_mae})
        if val_mae < best_mae:
            best_mae = val_mae
            torch.save({"model": model.state_dict(), "ep": ep, "val_mae": val_mae, "seed": args.seed},
                       out_dir / f"best_seed{args.seed}.pt")
            np.savez(out_dir / f"val_preds_seed{args.seed}.npz",
                     pred=v_preds.cpu().numpy(), true=val_lvef.cpu().numpy(), keys=val["keys"])
    (out_dir / f"history_seed{args.seed}.json").write_text(
        json.dumps({"best_mae": best_mae, "history": history, "args": vars(args)}, indent=2))
    print(f"  best val MAE {best_mae:.3f}")


if __name__ == "__main__":
    main()
