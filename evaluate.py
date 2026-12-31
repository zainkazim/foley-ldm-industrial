#!/usr/bin/env python3
"""Compares synthetic with real machine sounds, class by class.

    python evaluate.py --real DatasetIndus/test_data --train DatasetIndus/train_data --synthetic model_logs/results/generations

Folders hold one sub-folder per class. The flat output of generate.py (00012_fan.wav) works too.
Writes results.csv, pca.png and, with --train, the accuracy of a small ResNet trained on real clips alone
and on real plus synthetic clips. The Fréchet distance here uses log-mel statistics, so it can't be compared
with FAD values that use a pretrained audio model.
"""
import argparse
import csv
import re
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.linalg import sqrtm
from scipy.signal import resample_poly, stft
from torch import nn

SR, SECONDS, N_FFT, HOP, MELS, FRAMES = 22050, 4, 1024, 256, 80, 344  # as in configs/dcase7_finetune.yaml


def key(name):
    """toy_car, ToyCar and Toycar are the same class."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def find(folder):
    """Returns {class: [files]}."""
    found = {}
    for p in sorted(Path(folder).rglob("*.wav")):
        name = p.parent.name if p.parent != Path(folder) else re.sub(r"^\d+_|_r\d+$", "", p.stem)
        found.setdefault(key(name), []).append(p)
    if not found:
        raise SystemExit(f"No .wav files under {folder}")
    return found


def filterbank():
    to_mel, to_hz = lambda f: 2595 * np.log10(1 + f / 700), lambda m: 700 * (10 ** (m / 2595) - 1)
    edges = to_hz(np.linspace(0, to_mel(SR / 2), MELS + 2))
    f = np.fft.rfftfreq(N_FFT, 1 / SR)
    up = (f - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    down = (edges[2:, None] - f) / (edges[2:] - edges[1:-1])[:, None]
    return np.clip(np.minimum(up, down), 0, None)


BANK = filterbank()


def log_mel(path):
    x, sr = sf.read(path, always_2d=True)
    x = x.mean(1)
    if sr != SR:
        k = np.gcd(sr, SR)
        x = resample_poly(x, SR // k, sr // k)
    x = np.pad(x[:SR * SECONDS], (0, max(0, SR * SECONDS - len(x))))
    x = x / max(np.abs(x).max(), 1e-8)  # generate.py saves every clip at full level
    m = np.log(np.maximum(BANK @ np.abs(stft(x, SR, nperseg=N_FFT, noverlap=N_FFT - HOP)[2]), 1e-5))
    return np.pad(m, ((0, 0), (0, max(0, FRAMES - m.shape[1]))), mode="edge")[:, :FRAMES].astype(np.float32)


def features(mels):
    return np.concatenate([mels.mean(2), mels.std(2)], 1)


def frechet(a, b):
    """Fréchet distance between two sets of features. A little is added to the diagonal because classes can be small."""
    ca, cb = (np.cov(z, rowvar=False) + 1e-6 * np.eye(z.shape[1]) for z in (a, b))
    root = np.real(sqrtm(ca @ cb))
    return float(((a.mean(0) - b.mean(0)) ** 2).sum() + np.trace(ca + cb - 2 * root))


class Block(nn.Module):
    def __init__(self, i, o, stride):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(i, o, 3, stride, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
                                  nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o))
        self.skip = nn.Identity() if stride == 1 and i == o else nn.Sequential(nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))

    def forward(self, x):
        return torch.relu(self.body(x) + self.skip(x))


def predict(train_x, train_y, test_x, classes, epochs, seed=0):
    torch.manual_seed(seed)
    mean, std = train_x.mean(), train_x.std() + 1e-6
    tx, vx = (torch.tensor((x - mean) / std)[:, None] for x in (train_x, test_x))
    ty = torch.tensor(train_y).long()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = nn.Sequential(nn.Conv2d(1, 16, 5, 2, 2), nn.ReLU(), Block(16, 16, 2), Block(16, 32, 2), Block(32, 64, 2),
                        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, classes)).to(device)
    opt = torch.optim.AdamW(net.parameters(), 2e-3)
    for _ in range(epochs):
        net.train()
        for i in torch.randperm(len(tx)).split(32):
            if len(i) > 1:
                opt.zero_grad()
                nn.functional.cross_entropy(net(tx[i].to(device)), ty[i].to(device)).backward()
                opt.step()
    net.eval()
    with torch.no_grad():
        return torch.cat([net(b.to(device)).argmax(1).cpu() for b in vx.split(64)]).numpy()


def accuracy(train_x, train_y, test_x, test_y, classes, epochs):
    return float((predict(train_x, train_y, test_x, classes, epochs) == test_y).mean())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--real", required=True, help="held-out real clips")
    ap.add_argument("--synthetic", required=True)
    ap.add_argument("--train", help="real training clips; needed for the classifier test")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--out", default="evaluation")
    a = ap.parse_args(argv)
    real, fake = find(a.real), find(a.synthetic)
    names = sorted(set(real) & set(fake))
    if not names:
        raise SystemExit(f"No class in common. Real: {sorted(real)}. Synthetic: {sorted(fake)}")
    if set(real) ^ set(fake):
        print("Skipped, not in both folders:", ", ".join(sorted(set(real) ^ set(fake))))
    R, S = ({c: np.stack([log_mel(p) for p in d[c]]) for c in names} for d in (real, fake))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for c in names:
        few = min(len(R[c]), len(S[c])) < 2
        rows.append({"class": c, "real": len(R[c]), "synthetic": len(S[c]),
                     "frechet_logmel": "" if few else round(frechet(features(R[c]), features(S[c])), 3),
                     "mse_mean_spectrogram": round(float(((R[c].mean((0, 2)) - S[c].mean((0, 2))) ** 2).mean()), 4)})
        print(rows[-1])
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    base = np.concatenate([features(R[c]) for c in names])
    mean, std = base.mean(0), base.std(0) + 1e-6
    axes = np.linalg.svd((base - mean) / std, full_matrices=False)[2][:2].T  # axes from real clips only
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, c in enumerate(names):
        for data, mark in ((R, "o"), (S, "x")):
            p = (features(data[c]) - mean) / std @ axes
            ax.scatter(*p.T, marker=mark, color=f"C{i}", s=18, alpha=0.7, label=c if mark == "o" else None)
    ax.set(xlabel="Component 1", ylabel="Component 2", title="Circles: real. Crosses: synthetic.")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "pca.png", dpi=130)
    plt.close(fig)

    result = {}
    if a.train:
        train = find(a.train)
        missing = [c for c in names if c not in train]
        if missing:
            raise SystemExit("No training clips for: " + ", ".join(missing))
        T = {c: np.stack([log_mel(p) for p in train[c]]) for c in names}
        stack = lambda *sets: (np.concatenate([d[c] for d in sets for c in names]),
                               np.concatenate([np.full(len(d[c]), i) for d in sets for i, c in enumerate(names)]))
        test = stack(R)
        result = {"real": accuracy(*stack(T), *test, len(names), a.epochs),
                  "real+synthetic": accuracy(*stack(T, S), *test, len(names), a.epochs)}
        # Does a classifier that knows only real clips hear the right machine in the synthetic ones?
        x, y = stack(S)
        right = np.mean([predict(*stack(T), x, len(names), a.epochs, seed) == y for seed in range(3)], 0)
        lines = [f"trained on {k}, tested on real: {v:.1%}" for k, v in result.items()]
        lines += [f"trained on real, tested on synthetic: {right.mean():.1%}"]
        lines += [f"  {c}: {right[y == i].mean():.0%}" for i, c in enumerate(names)]
        result["synthetic recognised"] = float(right.mean())
        (out / "classifier.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))
    return rows, result


if __name__ == "__main__":
    main()
