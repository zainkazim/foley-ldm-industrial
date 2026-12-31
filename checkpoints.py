"""Loading checkpoints so that a file that does not fit stops the run instead of being skipped."""
import os

import torch


def weights(path, prefix):
    """The weights in a Lightning checkpoint, without the name of the wrapper class ("ae." or "ldm.")."""
    ckpt = torch.load(path, map_location="cpu")
    sd = ckpt.get("state_dict", ckpt)
    return {k[len(prefix):] if k.startswith(prefix) else k: v for k, v in sd.items()}


def load_autoencoder(model, first_stage_config):
    """Puts the autoencoder from train_ae.py into the diffusion model. Without it, the model learns from noise."""
    path = first_stage_config.get("ckpt_path")
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"Trained autoencoder not found: {path}. Run train_ae.py first.")
    # The vocoder was never trained here, so it may be missing.
    missing = [k for k in model.first_stage_model.load_state_dict(weights(path, "ae."), strict=False).missing_keys
               if k.startswith(("encoder", "decoder", "quant_conv", "post_quant_conv"))]
    if missing:
        raise RuntimeError(f"{path} does not fit this autoencoder; missing {missing[:3]}")
    print(f"[load] autoencoder: {path}")
