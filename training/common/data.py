from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from paths import CACHE_DIR

# EchoNet-Dynamic input normalisation (uint8 pixel scale)
EN_MEAN_VAL, EN_STD_VAL = 32.92863583, 50.41129447
EN_MEAN = torch.tensor([EN_MEAN_VAL] * 3).view(1, 3, 1, 1, 1)
EN_STD = torch.tensor([EN_STD_VAL] * 3).view(1, 3, 1, 1, 1)

AUG_CFG = {"contrast": 0.2, "bright": 0.15, "p_flip": 0.5,
           "max_roll": 6, "max_rot": 12, "max_trans": 0.08}


def load_cache(split):
    """Clip cache written by data/build_clip_cache.py."""
    d = np.load(CACHE_DIR / f"{split}.npz", allow_pickle=True)
    return d["a4c"], d["a2c"], d["mask"].astype(np.float32), d["lvef"].astype(np.float32), list(d["keys"])


def augment(x, cfg=AUG_CFG):
    """Random contrast, brightness, horizontal flip, cyclic temporal roll and a
    rotation + translation shared by all frames. x: (B, 3, T, H, W) float in 0-255."""
    B, C, T, H, W = x.shape
    dev = x.device
    c = 1 + (torch.rand(B, 1, 1, 1, 1, device=dev) * 2 - 1) * cfg["contrast"]
    b = (torch.rand(B, 1, 1, 1, 1, device=dev) * 2 - 1) * cfg["bright"] * 255.0
    x = (x * c + b).clamp(0, 255)
    flip = torch.rand(B, device=dev) < cfg["p_flip"]
    if flip.any():
        x[flip] = x[flip].flip(-1)
    if cfg["max_roll"] > 0:
        shift = int(torch.randint(-cfg["max_roll"], cfg["max_roll"] + 1, (1,)).item())
        if shift != 0:
            x = torch.roll(x, shifts=shift, dims=2)
    ang = (torch.rand(B, device=dev) * 2 - 1) * cfg["max_rot"] * np.pi / 180.0
    tx = (torch.rand(B, device=dev) * 2 - 1) * cfg["max_trans"]
    ty = (torch.rand(B, device=dev) * 2 - 1) * cfg["max_trans"]
    cos, sin = torch.cos(ang), torch.sin(ang)
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0] = cos; theta[:, 0, 1] = -sin; theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin; theta[:, 1, 1] = cos; theta[:, 1, 2] = ty
    xf = x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
    grid = F.affine_grid(theta.repeat_interleave(T, dim=0), [B * T, C, H, W],
                         align_corners=False).to(xf.dtype)
    xf = F.grid_sample(xf, grid, align_corners=False, padding_mode="zeros")
    return xf.reshape(B, T, C, H, W).permute(0, 2, 1, 3, 4)


def manual_masks_by_exam(path):
    """Rasterised polygons (data/rasterize_polygons.py) from the training split, as
    {"<patient>__<timepoint>": [(view, phase, mask), ...]}."""
    md = np.load(path, allow_pickle=True)
    out = {}
    for view in ("A4C", "A2C"):
        v = view.lower()
        if f"mask_{v}" not in md.files:
            continue
        for mask, phase, pid, tp, split in zip(md[f"mask_{v}"], md[f"phase_{v}"], md[f"pid_{v}"],
                                               md[f"tp_{v}"], md[f"split_{v}"]):
            if str(split) == "train":
                out.setdefault(f"{pid}__{tp}", []).append((view, str(phase).lower(), mask))
    return out


def per_group_metrics(y_true, y_pred):
    out = []
    for lab, lo, hi in [("[40,50)", 40, 50), ("[50,60)", 50, 60), ("[60,100)", 60, 100)]:
        m = (y_true >= lo) & (y_true < hi)
        if m.sum() == 0:
            out.append({"group": lab, "n": 0})
            continue
        out.append({"group": lab, "n": int(m.sum()),
                    "mae": float(np.mean(np.abs(y_pred[m] - y_true[m]))),
                    "bias": float(np.mean(y_pred[m] - y_true[m]))})
    return out
