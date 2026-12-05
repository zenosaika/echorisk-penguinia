"""Decode the Task 1 A4C and A2C DICOMs into 32-frame clips.

One clip per view: 32 frames at stride 2 from the centre of the cine (all frames
resampled to 32 if the cine is shorter), sector-masked, cropped and scaled to
112 x 112, grayscale copied to 3 channels.

Writes $ECHORISK_CACHE_DIR/{split}.npz with
    a4c, a2c  (N, 3, 32, 112, 112) uint8, zeros if the view is missing
    mask      (N, 2) view present flags
    lvef      (N,)
    keys      (N,) "<patient>__<timepoint>"
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from paths import CACHE_DIR, DATA_ROOT
from preprocess import crop_and_scale, mask_outside_ultrasound


def find_dicom(pid, tp, view):
    cs = list((DATA_ROOT / "Task1" / "public" / "dicom").rglob(f"{pid}_{tp}_{view}.dcm"))
    return cs[0] if cs else None


def decode_center(path, n_frames=32, stride=2, size=112):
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
    clip_len = n_frames * stride
    if T <= clip_len:
        idx = np.linspace(0, T - 1, n_frames).round().astype(int)
    else:
        s = (T - clip_len) // 2
        idx = np.arange(s, s + clip_len, stride)
    out = np.zeros((n_frames, size, size, 3), dtype=np.uint8)
    for t, i in enumerate(idx):
        frame = crop_and_scale(bgr[int(i)], (size, size), zoom=0.1)
        out[t] = np.stack([cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)] * 3, axis=-1)
    return out.transpose(3, 0, 1, 2)


def _worker(args):
    job_id, a4c_path, a2c_path = args
    for var in ("OMP_NUM_THREADS", "OPENCV_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    cv2.setNumThreads(1)
    zero = np.zeros((3, 32, 112, 112), dtype=np.uint8)
    a4c, a2c, m4, m2 = zero, zero, 0, 0
    try:
        if a4c_path:
            a4c = decode_center(Path(a4c_path)); m4 = 1
    except Exception:
        pass
    try:
        if a2c_path:
            a2c = decode_center(Path(a2c_path)); m2 = 1
    except Exception:
        pass
    return job_id, a4c, a2c, m4, m2


def build_jobs(split):
    df = pd.read_csv(DATA_ROOT / f"Task1/public/labels/task1_{split}.csv")
    jobs = []
    for _, r in df.iterrows():
        if pd.isna(r["lvef"]):
            continue
        a4 = find_dicom(r["patient_id"], r["timepoint"], "A4C") if isinstance(r.get("video_a4c"), str) else None
        a2 = find_dicom(r["patient_id"], r["timepoint"], "A2C") if isinstance(r.get("video_a2c"), str) else None
        if a4 is None and a2 is None:
            continue
        jobs.append({"a4c": str(a4) if a4 else "", "a2c": str(a2) if a2 else "",
                     "lvef": float(r["lvef"]), "key": f"{r['patient_id']}__{r['timepoint']}"})
    return jobs


def decode_all(jobs, workers):
    """Decode in a process pool. If the pool dies (e.g. out of memory), retry the
    remaining jobs with fewer workers, then in a single process."""
    results = {}
    pending = list(range(len(jobs)))
    attempt = 0
    while pending and attempt < 6:
        attempt += 1
        w = max(workers // attempt, 4)
        print(f"  attempt {attempt}: {len(pending)} pending, {w} workers")
        try:
            with ProcessPoolExecutor(max_workers=w) as ex:
                futs = [ex.submit(_worker, (i, jobs[i]["a4c"], jobs[i]["a2c"])) for i in pending]
                for fut in as_completed(futs):
                    jid, a4c, a2c, m4, m2 = fut.result()
                    results[jid] = (a4c, a2c, m4, m2)
        except Exception as e:
            print(f"  process pool failed ({type(e).__name__}), retrying")
        pending = [i for i in pending if i not in results]
    for i in pending:
        jid, a4c, a2c, m4, m2 = _worker((i, jobs[i]["a4c"], jobs[i]["a2c"]))
        results[jid] = (a4c, a2c, m4, m2)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["train", "val"])
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"{args.split}.npz"
    if cache.exists():
        print(f"{cache} exists, skipping")
        return
    jobs = build_jobs(args.split)
    print(f"{args.split}: {len(jobs)} exams")
    t0 = time.time()
    res = decode_all(jobs, args.workers)
    ok = sorted(res)
    a4c = np.stack([res[i][0] for i in ok], 0)
    a2c = np.stack([res[i][1] for i in ok], 0)
    mask = np.array([[res[i][2], res[i][3]] for i in ok], dtype=np.float32)
    lvef = np.array([jobs[i]["lvef"] for i in ok], dtype=np.float32)
    keys = [jobs[i]["key"] for i in ok]
    print(f"  decoded {len(ok)} in {time.time() - t0:.0f}s; "
          f"A4C present {int(mask[:, 0].sum())}, A2C present {int(mask[:, 1].sum())}")
    np.savez_compressed(cache, a4c=a4c, a2c=a2c, mask=mask, lvef=lvef, keys=np.array(keys, dtype=object))
    print(f"  saved {cache}")


if __name__ == "__main__":
    main()
