"""
Load an SSMNet checkpoint without hand-copying its hyperparameters.

Every config constant duplicated into a script is a chance for that script to
drift out of sync with the .pth file it loads. The shapes in a state_dict fully
determine the architecture, so we read them back instead of trusting constants.
"""

import re

import torch

from models.network import SSMNet


def infer_config(state_dict):
    """Recover the SSMNet constructor arguments from a state_dict's shapes."""
    required = ("embedding.weight", "layers.0.1.A_log", "layers.0.1.conv1d.weight")
    missing = [k for k in required if k not in state_dict]
    if missing:
        raise ValueError(
            f"Not an SSMNet state_dict - missing keys: {missing}. "
            f"Got {len(state_dict)} keys starting with: {list(state_dict)[:5]}"
        )

    vocab_size, d_model = state_dict["embedding.weight"].shape
    d_inner, d_state = state_dict["layers.0.1.A_log"].shape
    d_conv = state_dict["layers.0.1.conv1d.weight"].shape[-1]

    layer_ids = {
        int(m.group(1))
        for m in (re.match(r"layers\.(\d+)\.", k) for k in state_dict)
        if m
    }
    n_layers = max(layer_ids) + 1

    if d_inner % d_model != 0:
        raise ValueError(
            f"d_inner ({d_inner}) is not a multiple of d_model ({d_model}); "
            "cannot recover the expand factor."
        )

    return {
        "vocab_size": vocab_size,
        "d_model": d_model,
        "n_layers": n_layers,
        "d_state": d_state,
        "d_conv": d_conv,
        "expand": d_inner // d_model,
    }


def extract_state_dict(obj):
    """Accept either a bare state_dict or a full training-state checkpoint."""
    if isinstance(obj, dict) and "model" in obj and isinstance(obj["model"], dict):
        return obj["model"]
    return obj


def load_ssmnet(path, device="cpu"):
    """Build an SSMNet matching `path` and load the weights strictly.

    Returns (model, config). Raises on a bad path or a shape mismatch - never
    silently falls back to random weights.
    """
    state_dict = extract_state_dict(torch.load(path, map_location=device))
    config = infer_config(state_dict)

    model = SSMNet(**config).to(device)
    model.load_state_dict(state_dict)  # strict=True: fail loudly on mismatch
    return model, config
