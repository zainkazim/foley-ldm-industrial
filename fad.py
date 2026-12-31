#!/usr/bin/env python3
"""Fréchet Audio Distance with VGGish, class by class. Lower is better.

    python fad.py --real DatasetIndus/train_data --synthetic model_logs/results/generations

For each class it writes the distance from 100 real clips to
  fad           the synthetic clips
  real_vs_real  other real clips, as many frames as the synthetic ones: the best value to hope for
and the real class that the synthetic clips are closest to. The value depends on the number of clips,
so only compare runs with the same number.
"""
import argparse
import csv
import random

import numpy as np
import soundfile as sf
import torch
from scipy.linalg import sqrtm

from evaluate import find


def load_vggish():
    model = torch.hub.load("harritaylor/torchvggish", "vggish", postprocess=False, preprocess=False, trust_repo=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.device = device
    return model.to(device).eval()


def embed(model, files):
    """One row of 128 values per 0.96 s of sound, from the first 10 s of each file."""
    from torchvggish import vggish_input
    frames = []
    for f in files:
        x, sr = sf.read(f)
        x = x.mean(axis=1) if x.ndim > 1 else x
        frames.append(vggish_input.waveform_to_examples(x[:sr * 10], sr, return_tensor=False))
    x = torch.tensor(np.concatenate(frames), dtype=torch.float32).reshape(-1, 1, 96, 64)
    with torch.no_grad():
        return np.concatenate([model(b.to(model.device)).cpu().numpy().reshape(-1, 128) for b in x.split(128)])


def distance(a, b):
    ca, cb = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    root = sqrtm(ca @ cb)
    if not np.isfinite(root).all():
        eye = np.eye(len(ca)) * 1e-6
        root = sqrtm((ca + eye) @ (cb + eye))
    return float(((a.mean(0) - b.mean(0)) ** 2).sum() + np.trace(ca + cb - 2 * root.real))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--real", required=True)
    ap.add_argument("--synthetic", required=True)
    ap.add_argument("--per_class", type=int, help="use only the first clips of each class")
    ap.add_argument("--out", default="fad.csv")
    args = ap.parse_args()

    real, synthetic, model = find(args.real), find(args.synthetic), load_vggish()
    rng = random.Random(0)
    sets = {}
    for name, files in real.items():
        files = rng.sample(files, min(200, len(files)))
        sets[name] = embed(model, files[:len(files) // 2]), embed(model, files[len(files) // 2:])
    rows = []
    for name, files in synthetic.items():
        files = files[:args.per_class]
        s = embed(model, files)
        to = {other: distance(ref, s) for other, (ref, _) in sets.items()}
        rows.append([name, len(files), round(to[name], 2), round(distance(sets[name][0], sets[name][1][:len(s)]), 2), min(to, key=to.get)])
        print(*rows[-1], flush=True)
    with open(args.out, "w", newline="") as f:
        csv.writer(f).writerows([["class", "clips", "fad", "real_vs_real", "closest_real_class"], *rows])


if __name__ == "__main__":
    main()
