"""Rasterise the LV-cavity polygons into 112 x 112 masks aligned with the clip cache.

Each polygon is filled at the original frame size and then cropped and scaled the
same way as the video frames (nearest neighbour). No DICOM is needed.

Output .npz: mask_{a4c,a2c}, phase_*, pid_*, tp_*, split_*.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from preprocess import crop_and_scale


def rasterise(rec, size=112, zoom=0.1):
    pts = np.array([[int(round(x)), int(round(y))] for x, y in rec["polygon"]], dtype=np.int32)
    mask = np.zeros((rec["image_height"], rec["image_width"]), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 1)
    m112 = crop_and_scale(mask, (size, size), interpolation=cv2.INTER_NEAREST, zoom=zoom)
    return (m112 > 0).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--polygons", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    recs = [json.loads(line) for line in open(args.polygons)]
    data = {"A4C": [], "A2C": []}
    for r in recs:
        data[r["view"]].append(r)

    arrays = {}
    for view, rs in data.items():
        v = view.lower()
        arrays[f"mask_{v}"] = np.stack([rasterise(r) for r in rs]) if rs else np.zeros((0, 112, 112), np.uint8)
        arrays[f"phase_{v}"] = np.array([r["phase"] for r in rs], dtype=object)
        arrays[f"pid_{v}"] = np.array([r["patient_id"] for r in rs], dtype=object)
        arrays[f"tp_{v}"] = np.array([r["timepoint"] for r in rs], dtype=object)
        arrays[f"split_{v}"] = np.array([r["split"] for r in rs], dtype=object)
        print(f"  {view}: {len(rs)} masks")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **arrays)
    print(f"  wrote {args.out}")


if __name__ == "__main__":
    main()
