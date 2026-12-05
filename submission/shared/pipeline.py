"""DICOM decoding, checkpoint loading and CSV writing shared by the three tasks."""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom
import torch

from shared.preprocess import crop_and_scale, mask_outside_ultrasound

N_FRAMES = 32
STRIDE = 2
SIZE = 112


def cgroup_aware_cpu_count():
    """CPU limit of the container (cgroup v2, then v1), else os.cpu_count()."""
    try:
        with open("/sys/fs/cgroup/cpu.max") as f:
            quota_str, period_str = f.read().split()
        if quota_str != "max":
            quota = int(quota_str)
            period = int(period_str)
            if quota > 0 and period > 0:
                q = max(1, quota // period)
                return min(q, os.cpu_count() or q)
    except Exception:
        pass
    try:
        with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") as f:
            quota = int(f.read())
        with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us") as f:
            period = int(f.read())
        if quota > 0 and period > 0:
            q = max(1, quota // period)
            return min(q, os.cpu_count() or q)
    except Exception:
        pass
    return os.cpu_count() or 4


def resolve_view(rel_path, videos_dir):
    """Path of a manifest entry under /input/videos, or None if the cell is empty."""
    if rel_path is None or (isinstance(rel_path, float) and pd.isna(rel_path)):
        return None
    rel = str(rel_path).strip()
    return None if rel == "" else videos_dir / rel


def _decode_center_clip(path_str):
    if not path_str:
        return None
    for var in ("OMP_NUM_THREADS", "OPENCV_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    cv2.setNumThreads(1)
    try:
        path = Path(path_str)
        if not path.exists():
            return None
        ds = pydicom.dcmread(str(path))
        pixels = ds.pixel_array
        photometric = str(ds.get("PhotometricInterpretation", "")).strip().upper()
        if pixels.ndim == 3:
            pixels = np.stack([pixels, pixels, pixels], axis=-1)
        if photometric in ("YBR_FULL", "YBR_FULL_422"):
            bgr = mask_outside_ultrasound(pixels)
        elif photometric == "RGB":
            bgr = pixels[..., ::-1].copy().astype(np.uint8)
        else:
            bgr = pixels.astype(np.uint8)
        T = bgr.shape[0]
        clip_len = N_FRAMES * STRIDE
        if T <= clip_len:
            idx = np.linspace(0, T - 1, N_FRAMES).round().astype(int)
        else:
            s = (T - clip_len) // 2
            idx = np.arange(s, s + clip_len, STRIDE)
        out = np.zeros((N_FRAMES, SIZE, SIZE, 3), dtype=np.uint8)
        for t, i in enumerate(idx):
            frame = crop_and_scale(bgr[int(i)], (SIZE, SIZE), zoom=0.1)
            out[t] = np.stack([cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)] * 3, axis=-1)
        return out.transpose(3, 0, 1, 2)
    except Exception:
        return None


def _worker(args):
    job_id, a4c_path, a2c_path = args
    ZERO = np.zeros((3, N_FRAMES, SIZE, SIZE), dtype=np.uint8)
    a4c = _decode_center_clip(a4c_path)
    a2c = _decode_center_clip(a2c_path)
    return (
        job_id,
        a4c if a4c is not None else ZERO,
        a2c if a2c is not None else ZERO,
        int(a4c is not None),
        int(a2c is not None),
    )


def decode_all(manifest_df, videos_dir, workers=8):
    """Decode the A4C and A2C clip of every manifest row. Returns (a4c, a2c, mask, keys)."""
    N = len(manifest_df)
    a4c_stack = np.zeros((N, 3, N_FRAMES, SIZE, SIZE), dtype=np.uint8)
    a2c_stack = np.zeros((N, 3, N_FRAMES, SIZE, SIZE), dtype=np.uint8)
    mask_stack = np.zeros((N, 2), dtype=np.float32)
    keys = [(r["patient_id"], r["timepoint"]) for _, r in manifest_df.iterrows()]

    jobs = []
    for i, r in enumerate(manifest_df.itertuples(index=False)):
        a4p = resolve_view(r.video_a4c, videos_dir)
        a2p = resolve_view(r.video_a2c, videos_dir)
        jobs.append((i, str(a4p) if a4p else "", str(a2p) if a2p else ""))

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_worker, j) for j in jobs]
        done_count = 0
        for f in as_completed(futs):
            i, a4c, a2c, m4, m2 = f.result()
            a4c_stack[i] = a4c
            a2c_stack[i] = a2c
            mask_stack[i, 0] = m4
            mask_stack[i, 1] = m2
            done_count += 1
            if done_count % 20 == 0 or done_count == N:
                print(f"  decoded {done_count}/{N}", flush=True)
    print(
        f"  decode done in {time.time()-t0:.1f}s "
        f"(A4C present {int(mask_stack[:, 0].sum())}, "
        f"A2C present {int(mask_stack[:, 1].sum())})",
        flush=True,
    )
    return a4c_stack, a2c_stack, mask_stack, keys


def load_ckpt(model, path, device):
    sd = torch.load(path, map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd.get("model", sd))
    sd = {
        k.replace("module.", "", 1) if k.startswith("module.") else k: v
        for k, v in sd.items()
    }

    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


def atomic_write_csv(df, out_path):
    """Write to a temporary file and rename it, so the fallback file is never half overwritten."""
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, out_path)
