import os
import sys
import tempfile
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "src")]
from checkpoints import load_autoencoder


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.first_stage_model = torch.nn.ModuleDict({"encoder": torch.nn.Linear(2, 2), "decoder": torch.nn.Linear(2, 2)})


class LoadAutoencoder(unittest.TestCase):
    def save(self, state):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = os.path.join(folder.name, "last.ckpt")
        torch.save({"state_dict": state}, path)
        return {"ckpt_path": path}

    def test_trained_weights_reach_the_model(self):
        trained, model = Model().first_stage_model, Model()
        load_autoencoder(model, self.save({"ae." + k: v for k, v in trained.state_dict().items()}))
        for name, value in trained.state_dict().items():
            self.assertTrue(torch.equal(value, model.first_stage_model.state_dict()[name]))

    def test_wrong_or_missing_file_stops_the_run(self):
        with self.assertRaises(RuntimeError):
            load_autoencoder(Model(), self.save({"something.else": torch.zeros(1)}))
        with self.assertRaises(FileNotFoundError):
            load_autoencoder(Model(), {"ckpt_path": "missing.ckpt"})

    def test_text_encoder_is_found_inside_the_released_file(self):
        with open(os.path.join(ROOT, "src", "clap", "open_clip", "factory.py"), encoding="utf8") as f:
            source = f.read()
        # Only this function: importing the whole package needs the downloaded RoBERTa files.
        start = source.index("def load_clap(")
        scope = {"torch": torch}
        exec(source[start:source.index("def create_model(")], scope)

        def clap():
            return torch.nn.ModuleDict({"text_branch": torch.nn.Linear(2, 2), "audio_branch": torch.nn.Linear(2, 2)})

        trained, model = clap(), clap()
        path = self.save({"cond_stage_model.model." + k: v for k, v in trained.state_dict().items()})["ckpt_path"]
        scope["load_clap"](model, path)
        self.assertTrue(torch.equal(trained["text_branch"].weight, model["text_branch"].weight))
        with self.assertRaises(RuntimeError):
            scope["load_clap"](clap(), self.save({"logvar": torch.zeros(1)})["ckpt_path"])


if __name__ == "__main__":
    unittest.main()
