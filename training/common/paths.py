"""Paths used by the training scripts. Each can be set with an environment variable;
the defaults are relative to the repository root."""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _p(env, default):
    return Path(os.environ.get(env, str(REPO_ROOT / default)))


DATA_ROOT = _p("ECHORISK_DATA_ROOT", "data")  # challenge data, contains Task1/public/...
CACHE_DIR = _p("ECHORISK_CACHE_DIR", "outputs/clip_cache")
ECHONET_WEIGHTS = str(_p("ECHONET_WEIGHTS", "weights/echonet/r2plus1d_18_32_2_pretrained.pt"))
ECHONET_SEG_WEIGHTS = _p("ECHONET_SEG_WEIGHTS", "weights/echonet/deeplabv3_resnet50_random.pt")
