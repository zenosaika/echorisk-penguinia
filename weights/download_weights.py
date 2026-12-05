"""Download the weights for the submission containers into submission/task*/checkpoints/.

Our checkpoints come from Hugging Face and the EchoNet-Dynamic weights from their
official GitHub release. Every file is checked against its SHA-256.

    python weights/download_weights.py                 # tasks 1, 2 and 3
    python weights/download_weights.py --task 1
    python weights/download_weights.py --echonet-only --dest weights/echonet   # for training
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HF_REPO = os.environ.get("ECHORISK_HF_REPO", "Phuree/echorisk-penguinia-weights")
HF_URL = "https://huggingface.co/{repo}/resolve/main/{path}"
ECHONET_URL = "https://github.com/douyang/EchoNetDynamic/releases/download/v1.0.0/{name}"

OURS = {
    "task1/cons/best_seed0.pt": "43d1d59a427292782504f6c86b4edc163a9b8953e522edf1d1789710b1c1e51e",
    "task1/cavity/best_seed0.pt": "e0291794f24d2e4e28b45f00966d2155380ba2f6874da06cb75739425f244222",
    "task1/hybrid/best_seed0.pt": "f318258393790eb88d60080f14bb88bd2ca04d9ee3bb48540942ab57fa23c2f1",
    "task1/a2c_only/best_seed0.pt": "2a1f27b9aea91c8401b2ed59a74ea8de4540682c97fc8d4d27ec8de5fef1aa9f",
    "task2/echonet_ba/best_seed0.pt": "b298e7a0a4a1b1d32afe41c8daa992d86d18d5aab22b5416ce7182afe6f47860",
    "task2/echonet_ba/best_seed1.pt": "789c0090093485a992d54f7cfa8a486b3fe4c08f1d4e201c4c4a6c345f938133",
    "task2/echonet_ba/best_seed2.pt": "212fd7da6b707cdd798834d7f7a914bc97d8c295c97248f01e42384fa7a3dd85",
    "task3/lr.pkl": "4376d7eb4a1ca1c5be0fc5168c6030f5b40f272a541b0c6ddf8c7a3a32e3bcf4",
}
ECHONET = {
    "r2plus1d_18_32_2_pretrained.pt": "dd8f8ef7b5d10b4e7994006eb49fd0344f06e1e2d86671b610c9d8343bd0339f",
    "deeplabv3_resnet50_random.pt": "b32ea45b8200e11298ff4021166ff8d187204fb0c27a937bcdb4c518ffcbe1ed",
}

T1_ARMS = ["cons", "cavity", "hybrid", "a2c_only"]


def layout(task):
    """(source, file, destination under submission/task{task}/checkpoints) for each file."""
    t1 = [("ours", f"task1/{a}/best_seed0.pt", f"t1/{a}/best_seed0.pt") for a in T1_ARMS]
    if task == 1:
        return t1
    if task == 2:
        return t1 + [("ours", f"task2/echonet_ba/best_seed{s}.pt", f"t2/echonet_ba/best_seed{s}.pt")
                     for s in range(3)] + [
            ("echonet", "deeplabv3_resnet50_random.pt", "aux/deeplabv3_resnet50_random.pt")]
    if task == 3:
        return [("echonet", "r2plus1d_18_32_2_pretrained.pt", "t3/echonet_pretrained.pt"),
                ("ours", "task3/lr.pkl", "t3/lr.pkl")]
    raise ValueError(task)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, dest, expected, cache):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and sha256(dest) == expected:
        print(f"  ok      {dest.relative_to(ROOT)}")
        return
    if expected in cache:
        shutil.copyfile(cache[expected], dest)
    else:
        print(f"  fetch   {url}")
        tmp = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        tmp.replace(dest)
    got = sha256(dest)
    if got != expected:
        sys.exit(f"SHA-256 mismatch for {dest}: {got} != {expected}")
    cache[expected] = dest
    print(f"  ok      {dest.relative_to(ROOT)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--echonet-only", action="store_true",
                    help="only download the two EchoNet-Dynamic files (for training)")
    ap.add_argument("--dest", default="weights/echonet", help="destination for --echonet-only")
    args = ap.parse_args()

    cache = {}
    if args.echonet_only:
        for name, h in ECHONET.items():
            fetch(ECHONET_URL.format(name=name), ROOT / args.dest / name, h, cache)
        return
    for task in args.task:
        print(f"task {task}:")
        base = ROOT / "submission" / f"task{task}" / "checkpoints"
        for src, name, rel in layout(task):
            if src == "ours":
                fetch(HF_URL.format(repo=HF_REPO, path=name), base / rel, OURS[name], cache)
            else:
                fetch(ECHONET_URL.format(name=name), base / rel, ECHONET[name], cache)


if __name__ == "__main__":
    main()
