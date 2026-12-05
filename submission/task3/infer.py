"""Task 3 (CTRCD) inference.

The unmodified EchoNet-Dynamic LVEF model is run on each view at five temporal
rolls. Two features, the mean over rolls on A4C and the minimum over rolls on A2C,
go through the standard scaler and logistic regression stored in lr.pkl.

INPUT_DIR, OUTPUT_DIR and CHECKPOINT_ROOT can be set for local runs.
"""
from __future__ import annotations

import os
import pickle
import sys
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shared.pipeline import atomic_write_csv, cgroup_aware_cpu_count, decode_all

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

INPUT_DIR = Path(os.environ.get("INPUT_DIR", "/input"))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "/output"))
CHECKPOINT_ROOT = Path(os.environ.get("CHECKPOINT_ROOT", "/app/checkpoints"))
WORKERS = int(os.environ.get("WORKERS", "0")) or min(cgroup_aware_cpu_count(), 6)

VIDEOS_DIR = INPUT_DIR / "videos"
MANIFEST_CSV = INPUT_DIR / "manifest.csv"
OUTPUT_CSV = OUTPUT_DIR / "predictions.csv"

ECHONET_CKPT = "t3/echonet_pretrained.pt"
LR_PKL = "t3/lr.pkl"
ZS_MEAN_VEC = (0.12745675, 0.13180381, 0.13286924)
ZS_STD_VEC = (0.19142085, 0.19143908, 0.19167349)
ROLLS = (-8, -4, 0, 4, 8)
FALLBACK_CTRCD = 0.5


def load_echonet(path, device):
    m = torchvision.models.video.r2plus1d_18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 1)
    sd = torch.load(str(path), map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd)
    sd = {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in sd.items()}
    m.load_state_dict(sd, strict=True)
    return m.eval().to(device)


@torch.no_grad()
def zs_multi(model, clips, mask_view, device, batch=4):
    """(N, len(ROLLS)) LVEF predictions, NaN where the view is missing."""
    N = clips.shape[0]
    zs_mean = torch.tensor(ZS_MEAN_VEC, device=device).view(1, 3, 1, 1, 1)
    zs_std = torch.tensor(ZS_STD_VEC, device=device).view(1, 3, 1, 1, 1)
    out = np.full((N, len(ROLLS)), np.nan, dtype=np.float32)
    for i in range(0, N, batch):
        e = min(i + batch, N)
        ms = mask_view[i:e].astype(bool)
        if not ms.any():
            continue
        idx = np.where(ms)[0]
        x = torch.from_numpy(clips[i:e][idx]).to(device).float() / 255.0
        x = (x - zs_mean) / zs_std
        for r_idx, r in enumerate(ROLLS):
            xr = torch.roll(x, r, dims=2) if r != 0 else x
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
                pred = model(xr).float().squeeze(-1).cpu().numpy()
            for k, ii in enumerate(idx):
                out[i + ii, r_idx] = float(pred[k])
    return out


def write_fallback_predictions(manifest):
    """Write a constant prediction for every row first, so a crash still leaves a complete file."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fallback = pd.DataFrame({
        "patient_id": manifest["patient_id"].values,
        "timepoint": manifest["timepoint"].values,
        "cardiotoxicity_pred": np.full(len(manifest), FALLBACK_CTRCD, dtype=np.float64),
    })
    fallback.to_csv(OUTPUT_CSV, index=False)


def _run(manifest):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    N = len(manifest)
    print(f"[t3] manifest: {N} rows, device={device}", flush=True)

    print("[t3] === decoding DICOMs ===", flush=True)
    a4c, a2c, mask, keys = decode_all(manifest, VIDEOS_DIR, workers=WORKERS)

    print("[t3] === loading EchoNet-Dynamic and running zero-shot ===", flush=True)
    model = load_echonet(CHECKPOINT_ROOT / ECHONET_CKPT, device)
    print("[t3] ZS on A4C (5 rolls)", flush=True)
    a4_vals = zs_multi(model, a4c, mask[:, 0], device)
    print("[t3] ZS on A2C (5 rolls)", flush=True)
    a2_vals = zs_multi(model, a2c, mask[:, 1], device)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    with np.errstate(all="ignore"):
        f_mean = np.nanmean(a4_vals, axis=1)
        f_min = np.nanmin(a2_vals, axis=1)
    X = np.stack([f_mean, f_min], axis=1)

    with open(CHECKPOINT_ROOT / LR_PKL, "rb") as f:
        lr_obj = pickle.load(f)
    # lr.pkl was saved with scikit-learn 1.9, which no longer stores this attribute.
    if not hasattr(lr_obj["clf"], "multi_class"):
        lr_obj["clf"].multi_class = "auto"

    X = np.nan_to_num(X, nan=lr_obj["nan_fill"])
    probs = lr_obj["clf"].predict_proba(lr_obj["scaler"].transform(X))[:, 1]
    probs = np.where(np.isnan(probs), FALLBACK_CTRCD, probs)
    probs = np.clip(probs, 0.0, 1.0)

    out = pd.DataFrame(
        {
            "patient_id": [k[0] for k in keys],
            "timepoint": [k[1] for k in keys],
            "cardiotoxicity_pred": probs.astype(np.float64),
        }
    )
    assert len(out) == N, f"row-count mismatch: {len(out)} != {N}"
    atomic_write_csv(out, OUTPUT_CSV)
    print(f"[t3] wrote {OUTPUT_CSV} ({len(out)} rows)", flush=True)


def _write_headeronly_predictions():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_CSV.write_text("patient_id,timepoint,cardiotoxicity_pred\n")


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
        print("[t3] FATAL: could not load manifest / write fallback:", flush=True)
        traceback.print_exc()
        _write_headeronly_predictions()
        return
    try:
        _run(manifest)
    except Exception:
        print("[t3] FATAL inference error, keeping the fallback predictions:", flush=True)
        traceback.print_exc()


if __name__ == "__main__":
    main()
    os._exit(0)
