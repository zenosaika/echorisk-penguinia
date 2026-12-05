"""LV-cavity pseudo-labels for the cached A4C clips with EchoNet-Dynamic DeepLabV3.

Each of the 32 frames is segmented; the frame with the largest cavity area is
taken as ED and the smallest as ES. A clip is marked valid if the largest area is
at least --area-min pixels and largest / smallest is at least --motion-ratio.

Writes {out}/{split}.npz with ed_mask, es_mask (N, 112, 112) uint8, ed_idx, es_idx,
area_max, area_min, valid, lvef and keys, in the order of the clip cache.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from data import load_cache
from paths import ECHONET_SEG_WEIGHTS

IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_deeplab(device):
    model = torchvision.models.segmentation.deeplabv3_resnet50(
        weights=None, weights_backbone=None, aux_loss=False)
    model.classifier[-1] = nn.Conv2d(model.classifier[-1].in_channels, 1,
                                     kernel_size=model.classifier[-1].kernel_size)
    ckpt = torch.load(str(ECHONET_SEG_WEIGHTS), map_location="cpu", weights_only=False)
    sd = ckpt.get("state_dict", ckpt)
    sd = {k.removeprefix("module."): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    return model.to(device).eval()


def segment_clip(model, clip_u8, device):
    """(3, T, 112, 112) uint8 clip to (T, 112, 112) bool masks."""
    x = torch.from_numpy(clip_u8.transpose(1, 0, 2, 3)).float().to(device) / 255.0
    x = (x - IMNET_MEAN.to(device)) / IMNET_STD.to(device)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = model(x)["out"]
    return (logits.squeeze(1).float() > 0).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/deeplab_pseudo_labels")
    ap.add_argument("--splits", default="train,val")
    ap.add_argument("--area-min", type=int, default=300)
    ap.add_argument("--motion-ratio", type=float, default=1.2)
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    model = load_deeplab(device)

    for split in args.splits.split(","):
        a4_u8, _, mask_np, lvef_np, keys = load_cache(split)
        N = len(a4_u8)
        ed_mask = np.zeros((N, 112, 112), dtype=np.uint8)
        es_mask = np.zeros((N, 112, 112), dtype=np.uint8)
        ed_idx = np.full(N, -1, dtype=np.int32)
        es_idx = np.full(N, -1, dtype=np.int32)
        area_max = np.zeros(N, dtype=np.int32)
        area_min = np.zeros(N, dtype=np.int32)
        valid = np.zeros(N, dtype=bool)

        t0 = time.time()
        for i in range(N):
            if not mask_np[i, 0]:
                continue
            masks = segment_clip(model, a4_u8[i], device)
            areas = masks.sum(axis=(1, 2))
            am, an = int(areas.max()), int(areas.min())
            ei, si = int(areas.argmax()), int(areas.argmin())
            area_max[i] = am; area_min[i] = an
            ed_idx[i] = ei; es_idx[i] = si
            ed_mask[i] = masks[ei].astype(np.uint8)
            es_mask[i] = masks[si].astype(np.uint8)
            valid[i] = (am >= args.area_min) and (am / max(an, 1) >= args.motion_ratio)
            if (i + 1) % 50 == 0:
                print(f"  {split} {i + 1}/{N}  {time.time() - t0:.0f}s", flush=True)

        path = out / f"{split}.npz"
        np.savez_compressed(path, ed_mask=ed_mask, es_mask=es_mask, ed_idx=ed_idx, es_idx=es_idx,
                            area_max=area_max, area_min=area_min, valid=valid,
                            lvef=lvef_np.astype(np.float32), keys=np.array(keys, dtype=object))
        print(f"  {split}: {int(valid.sum())}/{N} valid, saved {path}")


if __name__ == "__main__":
    main()
