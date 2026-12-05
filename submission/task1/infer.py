"""Task 1 (LVEF) inference.

Reads /input/manifest.csv and the DICOMs it lists, runs the four models and writes
/output/predictions.csv with

    lvef = 0.33 Cons + 0.24 Cavity + 0.12 Hybrid + 0.31 A2C-Only, clipped to [5, 90].

INPUT_DIR, OUTPUT_DIR and CHECKPOINT_ROOT can be set for local runs.
"""
from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch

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

WEIGHTS = {"Cons": 0.33, "Cavity": 0.24, "Hybrid": 0.12, "A2C-Only": 0.31}
CKPT_RELATIVE = {
    "Cons": "t1/cons/best_seed0.pt",
    "Cavity": "t1/cavity/best_seed0.pt",
    "Hybrid": "t1/hybrid/best_seed0.pt",
    "A2C-Only": "t1/a2c_only/best_seed0.pt",
}
FALLBACK_LVEF = 60.0


@torch.no_grad()
def predict_arm(model, a4c, a2c, mask, device, batch=8, a2c_only=False):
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


def write_fallback_predictions(manifest):
    """Write a constant prediction for every row first, so a crash still leaves a complete file."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fallback = pd.DataFrame({
        "patient_id": manifest["patient_id"].values,
        "timepoint": manifest["timepoint"].values,
        "lvef_pred": np.full(len(manifest), FALLBACK_LVEF, dtype=np.float32),
    })
    fallback.to_csv(OUTPUT_CSV, index=False)


def _run(manifest):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    N = len(manifest)
    print(f"[t1] manifest: {N} rows, device={device}", flush=True)

    print("[t1] === decoding DICOMs ===", flush=True)
    a4c, a2c, mask, keys = decode_all(manifest, VIDEOS_DIR, workers=WORKERS)

    print("[t1] === running 4 arms ===", flush=True)
    preds = {}
    for arm in WEIGHTS:
        print(f"[t1]   {arm}", flush=True)
        model = SegGatedDual() if arm == "Cons" else DualViewMultiTask(
            n_loops=1, n_heads=8, loop_dim=64, n_frames=N_FRAMES
        )
        model = load_ckpt(model, CHECKPOINT_ROOT / CKPT_RELATIVE[arm], device)
        preds[arm] = predict_arm(
            model, a4c, a2c, mask, device, a2c_only=(arm == "A2C-Only")
        )
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    blend = sum(WEIGHTS[arm] * preds[arm] for arm in WEIGHTS)
    blend = np.where(np.isnan(blend), FALLBACK_LVEF, blend)
    blend = np.clip(blend, 5.0, 90.0)

    out = pd.DataFrame({
        "patient_id": [k[0] for k in keys],
        "timepoint": [k[1] for k in keys],
        "lvef_pred": blend,
    })
    assert len(out) == N, f"row-count mismatch: {len(out)} != {N}"
    atomic_write_csv(out, OUTPUT_CSV)
    print(f"[t1] wrote {OUTPUT_CSV} ({len(out)} rows)", flush=True)


def _write_headeronly_predictions():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_CSV.write_text("patient_id,timepoint,lvef_pred\n")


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
        print("[t1] FATAL: could not load manifest / write fallback:", flush=True)
        traceback.print_exc()
        _write_headeronly_predictions()
        return
    try:
        _run(manifest)
    except Exception:
        print("[t1] FATAL inference error, keeping the fallback predictions:", flush=True)
        traceback.print_exc()


if __name__ == "__main__":
    main()
    os._exit(0)
