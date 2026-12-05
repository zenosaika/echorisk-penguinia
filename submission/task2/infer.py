"""Task 2 (LV dysfunction) inference.

    p = 0.55 * mean(EN-BA seeds 0-2) + 0.45 * sigmoid(-z(LVEF_T1))

LVEF_T1 is the Task 1 blend (see task1/infer.py) and z its z-score within the
test set. EN-BA is an R(2+1)D-18 classifier on the A4C clip rolled so that it
starts at end-diastole; ED is the first peak of the LV-cavity area found by the
EchoNet-Dynamic DeepLabV3 model.

INPUT_DIR, OUTPUT_DIR and CHECKPOINT_ROOT can be set for local runs.
"""
from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.signal
import torch
import torch.nn as nn
import torchvision

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared.backbone import DualViewMultiTask, SegGatedDual
from shared.constants import EN_MEAN, EN_STD
from shared.pipeline import N_FRAMES, atomic_write_csv, cgroup_aware_cpu_count, decode_all, load_ckpt

INPUT_DIR = Path(os.environ.get("INPUT_DIR", "/input"))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "/output"))
CHECKPOINT_ROOT = Path(os.environ.get("CHECKPOINT_ROOT", "/app/checkpoints"))
WORKERS = int(os.environ.get("WORKERS", "0")) or min(cgroup_aware_cpu_count(), 6)

VIDEOS_DIR = INPUT_DIR / "videos"
MANIFEST_CSV = INPUT_DIR / "manifest.csv"
OUTPUT_CSV = OUTPUT_DIR / "predictions.csv"

T1_WEIGHTS = {"Cons": 0.33, "Cavity": 0.24, "Hybrid": 0.12, "A2C-Only": 0.31}
T1_CKPT_RELATIVE = {
    "Cons": "t1/cons/best_seed0.pt",
    "Cavity": "t1/cavity/best_seed0.pt",
    "Hybrid": "t1/hybrid/best_seed0.pt",
    "A2C-Only": "t1/a2c_only/best_seed0.pt",
}
T2_WEIGHTS = {"EN-BA": 0.55, "s_T1": 0.45}
T2_EN_BA_SEEDS = 3
DEEPLAB_CKPT = "aux/deeplabv3_resnet50_random.pt"
FALLBACK_DYSFUNCTION = 0.15


@torch.no_grad()
def predict_t1_arm(model, a4c, a2c, mask, device, batch=8, a2c_only=False):
    N = a4c.shape[0]
    mean = EN_MEAN.to(device)
    std = EN_STD.to(device)
    out = np.zeros(N, dtype=np.float32)
    for i in range(0, N, batch):
        e = min(i + batch, N)
        x4 = torch.from_numpy(a4c[i:e]).to(device).float()
        x2 = torch.from_numpy(a2c[i:e]).to(device).float()
        x4 = (x4 - mean) / std
        x2 = (x2 - mean) / std
        m = torch.from_numpy(mask[i:e]).to(device)
        if a2c_only:
            m = m.clone()
            m[:, 0] = 0
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            o = model(x4, x2, m)
        out[i:e] = o.float().cpu().numpy().squeeze()
    return out


def _detect_ed(sizes: np.ndarray) -> int:
    """Index of the first cavity-area peak, or of the maximum if there is no clear peak."""
    T = len(sizes)
    sorted_sz = np.sort(sizes)
    trim_min = sorted_sz[max(round(T * 0.05), 0)]
    trim_max = sorted_sz[min(round(T * 0.95), T - 1)]
    trim_range = max(trim_max - trim_min, 1)
    ed_peaks, _ = scipy.signal.find_peaks(sizes, distance=5, prominence=0.30 * trim_range)
    if len(ed_peaks) == 0:
        return int(np.argmax(sizes))
    return int(ed_peaks[0])


@torch.no_grad()
def beat_anchor_a4c(seg, a4c_stack, mask, device, batch=8):
    """Roll each A4C clip so that it starts at the first ED frame."""
    imnet_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    imnet_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    rolled = a4c_stack.copy()
    N = a4c_stack.shape[0]
    for i in range(N):
        if not mask[i, 0]:
            continue
        clip = torch.from_numpy(a4c_stack[i]).to(device).float() / 255.0  # (3, T, H, W)
        clip = clip.permute(1, 0, 2, 3)  # (T, 3, H, W)
        x = (clip - imnet_mean) / imnet_std
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            logits = seg(x)["out"][:, 0]
        sizes = (logits > 0).sum(dim=(1, 2)).cpu().numpy().astype(np.int32)
        ed_first = _detect_ed(sizes)
        rolled[i] = np.roll(a4c_stack[i], -ed_first, axis=1)
    return rolled


@torch.no_grad()
def predict_en_ba(model, a4c, mask_a4, device, batch=16):
    N = a4c.shape[0]
    mean = EN_MEAN.to(device)
    std = EN_STD.to(device)
    out = np.full(N, 0.5, dtype=np.float32)
    for i in range(0, N, batch):
        e = min(i + batch, N)
        ms = mask_a4[i:e].astype(bool)
        if not ms.any():
            continue
        x = torch.from_numpy(a4c[i:e]).to(device).float()
        x = (x - mean) / std
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
            o = model(x).squeeze(-1)
        p = torch.sigmoid(o.float()).cpu().numpy()
        for k, mp in enumerate(ms):
            if mp:
                out[i + k] = p[k]
    return out


def build_deeplab():
    seg = torchvision.models.segmentation.deeplabv3_resnet50(
        weights=None, weights_backbone=None, aux_loss=False
    )
    seg.classifier[-1] = nn.Conv2d(
        seg.classifier[-1].in_channels, 1, kernel_size=seg.classifier[-1].kernel_size
    )
    return seg


def build_en_binary():
    m = torchvision.models.video.r2plus1d_18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 1)
    return m


def write_fallback_predictions(manifest):
    """Write a constant prediction for every row first, so a crash still leaves a complete file."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fallback = pd.DataFrame({
        "patient_id": manifest["patient_id"].values,
        "timepoint": manifest["timepoint"].values,
        "dysfunction_pred": np.full(len(manifest), FALLBACK_DYSFUNCTION, dtype=np.float32),
    })
    fallback.to_csv(OUTPUT_CSV, index=False)


def _run(manifest):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    N = len(manifest)
    print(f"[t2] manifest: {N} rows, device={device}", flush=True)

    print("[t2] === decoding DICOMs ===", flush=True)
    a4c, a2c, mask, keys = decode_all(manifest, VIDEOS_DIR, workers=WORKERS)

    print("[t2] === running T1 4-arm ensemble for s_T1 ===", flush=True)
    t1_preds = {}
    for arm in T1_WEIGHTS:
        print(f"[t2]   T1/{arm}", flush=True)
        model = SegGatedDual() if arm == "Cons" else DualViewMultiTask(
            n_loops=1, n_heads=8, loop_dim=64, n_frames=N_FRAMES
        )
        model = load_ckpt(model, CHECKPOINT_ROOT / T1_CKPT_RELATIVE[arm], device)
        t1_preds[arm] = predict_t1_arm(
            model, a4c, a2c, mask, device, a2c_only=(arm == "A2C-Only")
        )
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    p_t1 = sum(T1_WEIGHTS[a] * t1_preds[a] for a in T1_WEIGHTS)
    p_t1 = np.clip(np.nan_to_num(p_t1, nan=60.0), 5.0, 90.0)
    z = (p_t1 - p_t1.mean()) / (p_t1.std() + 1e-8)
    s_t1 = 1.0 / (1.0 + np.exp(z))  # sigmoid(-z)

    print("[t2] === beat-anchoring A4C with DeepLab ===", flush=True)
    seg = load_ckpt(build_deeplab(), CHECKPOINT_ROOT / DEEPLAB_CKPT, device)
    a4c_ba = beat_anchor_a4c(seg, a4c, mask, device)
    del seg
    if device == "cuda":
        torch.cuda.empty_cache()

    print("[t2] === running 3-seed EN-BA on beat-anchored A4C ===", flush=True)
    en_ba_seeds = np.zeros((T2_EN_BA_SEEDS, N), dtype=np.float32)
    for s in range(T2_EN_BA_SEEDS):
        print(f"[t2]   EN-BA seed{s}", flush=True)
        m = load_ckpt(
            build_en_binary(),
            CHECKPOINT_ROOT / f"t2/echonet_ba/best_seed{s}.pt",
            device,
        )
        en_ba_seeds[s] = predict_en_ba(m, a4c_ba, mask[:, 0], device)
        del m
        if device == "cuda":
            torch.cuda.empty_cache()
    en_ba_3 = en_ba_seeds.mean(axis=0)

    p_t2 = T2_WEIGHTS["EN-BA"] * en_ba_3 + T2_WEIGHTS["s_T1"] * s_t1
    p_t2 = np.where(np.isnan(p_t2), FALLBACK_DYSFUNCTION, p_t2)
    p_t2 = np.clip(p_t2, 0.0, 1.0)

    out = pd.DataFrame(
        {
            "patient_id": [k[0] for k in keys],
            "timepoint": [k[1] for k in keys],
            "dysfunction_pred": p_t2,
        }
    )
    assert len(out) == N, f"row-count mismatch: {len(out)} != {N}"
    atomic_write_csv(out, OUTPUT_CSV)
    print(f"[t2] wrote {OUTPUT_CSV} ({len(out)} rows)", flush=True)


def _write_headeronly_predictions():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_CSV.write_text("patient_id,timepoint,dysfunction_pred\n")


def main():
    manifest = None
    try:
        if not MANIFEST_CSV.exists():
            raise FileNotFoundError(f"missing {MANIFEST_CSV}")
        if not VIDEOS_DIR.exists():
            raise FileNotFoundError(f"missing {VIDEOS_DIR}")
        manifest = pd.read_csv(MANIFEST_CSV)
        for col in ("patient_id", "timepoint", "video_a4c", "video_a2c"):
            if col not in manifest.columns:
                raise ValueError(f"manifest missing required column: {col}")
        write_fallback_predictions(manifest)
    except Exception:
        print("[t2] FATAL: could not load manifest / write fallback:", flush=True)
        traceback.print_exc()
        _write_headeronly_predictions()
        return
    try:
        _run(manifest)
    except Exception:
        print("[t2] FATAL inference error, keeping the fallback predictions:", flush=True)
        traceback.print_exc()


if __name__ == "__main__":
    main()
    os._exit(0)
