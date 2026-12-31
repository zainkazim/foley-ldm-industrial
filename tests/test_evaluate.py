"""python -m unittest discover tests"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import evaluate


def clip(kind, rng, shift=1.0):
    t = np.arange(evaluate.SR * 4) / evaluate.SR
    tone = {"fan": 120, "toy_car": 900, "valve": 3000}[kind] * shift * rng.uniform(0.95, 1.05)
    return 0.3 * np.sin(2 * np.pi * tone * t) + 0.02 * rng.normal(size=len(t))


class Test(unittest.TestCase):
    def test_frechet(self):
        a = np.random.default_rng(0).normal(size=(500, 4))
        self.assertAlmostEqual(evaluate.frechet(a, a), 0, places=4)
        self.assertAlmostEqual(evaluate.frechet(a, a + 2), 16, places=3)  # four features, each moved by 2
        self.assertAlmostEqual(evaluate.frechet(a, a.mean(0) + 3 * (a - a.mean(0))), 4 * np.trace(np.cov(a.T)), places=2)

    def test_whole_run(self):
        rng = np.random.default_rng(1)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for part, n in (("train", 10), ("real", 6)):
                for kind in ("fan", "toy_car", "valve"):
                    (d / part / kind).mkdir(parents=True)
                    for i in range(n):
                        sf.write(d / part / kind / f"{i}.wav", clip(kind, rng), evaluate.SR)
            (d / "fake").mkdir()
            for i in range(6):  # named like the output of generate.py; the valve is wrong on purpose
                for k, (kind, shift) in enumerate((("fan", 1), ("toy_car", 1), ("valve", 2))):
                    end = f"_r{i}" if i else ""
                    sf.write(d / "fake" / f"{i * 3 + k:05d}_{kind.replace('_', '')}{end}.wav", clip(kind, rng, shift), evaluate.SR)
            rows, result = evaluate.main(["--real", str(d / "real"), "--train", str(d / "train"), "--synthetic", str(d / "fake"),
                                          "--out", str(d / "out"), "--epochs", "12"])
            score = {r["class"]: r for r in rows}
            self.assertEqual(sorted(score), ["fan", "toycar", "valve"])
            for m in ("frechet_logmel", "mse_mean_spectrogram"):
                self.assertGreater(score["valve"][m], 3 * max(score["fan"][m], score["toycar"][m]))
            self.assertGreater(result["real"], 0.9)
            self.assertTrue((d / "out" / "pca.png").exists())


if __name__ == "__main__":
    unittest.main()
