"""Frame preprocessing: ultrasound sector masking and crop-and-scale.

Reimplementation of the preprocessing used by EchoNet-Dynamic and EchoPrime. The
outputs are identical to the version our models were trained with.
"""
from __future__ import annotations

import cv2
import numpy as np


def crop_and_scale(img, res=(112, 112), interpolation=cv2.INTER_CUBIC, zoom=0.1):
    """Centre-crop img to the aspect ratio of res, trim a fraction zoom from every
    edge, then resize to res (width, height)."""
    h, w = img.shape[:2]
    target = res[0] / res[1]
    if w / h > target:
        cut = int(round((w - h * target) / 2))
        if cut > 0:
            img = img[:, cut:w - cut]
    elif w / h < target:
        cut = int(round((h - w / target) / 2))
        if cut > 0:
            img = img[cut:h - cut]
    if zoom:
        h, w = img.shape[:2]
        dy, dx = int(h * zoom), int(w * zoom)
        if dy > 0 and dx > 0:
            img = img[dy:h - dy, dx:w - dx]
    return cv2.resize(img, res, interpolation=interpolation)


def _gray(frame_ybr):
    rgb = cv2.cvtColor(frame_ybr, cv2.COLOR_YUV2RGB)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def _fill_outside(mask):
    """1 inside the region enclosed by mask, 0 in the background connected to the
    top-left corner."""
    filled = mask.copy()
    cv2.floodFill(filled, None, (0, 0), 100)
    return filled != 100


def sector_mask(video_ybr):
    """Boolean (H, W) mask of the ultrasound sector of a (T, H, W, 3) YBR video.

    Pixels that are non-zero in some frame and change between the first and last
    frame are kept, which drops static overlays such as text and the ECG trace. The
    result is cleaned with erosion and dilation and closed with convex hulls.
    """
    kernel = np.ones((3, 3), np.uint8)

    # How often each pixel is non-zero: once for the first frame converted in float,
    # then once per frame in uint8. Stored as uint8 (so modulo 256), as in the
    # preprocessing the released models were trained with.
    count = (_gray(video_ybr[0].astype(np.float32)) > 0).astype(np.int64)
    for frame in video_ybr:
        count += _gray(frame.astype(np.uint8)) > 0
    ever_on = cv2.erode((count % 256).astype(np.uint8), kernel, iterations=10) > 0

    changed = _gray(video_ybr[0].astype(np.uint8)) != _gray(video_ybr[-1].astype(np.uint8))
    changed[:20, :20] = False

    region = cv2.dilate((ever_on & changed).astype(np.uint8), kernel, iterations=10)
    region = np.where(_fill_outside(region), 255, 0).astype(np.uint8)

    contours, _ = cv2.findContours(region, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        cv2.drawContours(region, [cv2.convexHull(c)], -1, 255, 3)
    return _fill_outside((region > 0).astype(np.uint8))


def mask_outside_ultrasound(video_ybr):
    """Convert a (T, H, W, 3) YBR uint8 video to BGR and set everything outside the
    ultrasound sector to 0. Returns the input unchanged if masking fails."""
    try:
        mask = sector_mask(video_ybr)
        T, H, W, _ = video_ybr.shape
        bgr = cv2.cvtColor(video_ybr.astype(np.uint8).reshape(T * H, W, 3), cv2.COLOR_YUV2BGR)
        bgr = bgr.reshape(T, H, W, 3)
        bgr[:, ~mask] = 0
        return bgr
    except Exception as e:
        print("mask_outside_ultrasound failed, returning the unmasked video:", e)
        return video_ybr
