"""The RAFT-large optical-flow model (torchvision), stored where ComfyUI keeps optical-flow models."""

import os
from pathlib import Path

import torch
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

from . import config

WEIGHTS = Raft_Large_Weights.DEFAULT  # C_T_SKHT_V2: trained on FlyingChairs, Things, Sintel, KITTI, HD1K


def weights_path(weights_dir: str | os.PathLike | None = None) -> Path:
    """Return where the RAFT-large weights file lives (``raft_large_C_T_SKHT_V2-ff5fadd5.pth``)."""
    return Path(weights_dir or config.raft_dir()) / Path(WEIGHTS.url).name


def load_raft(device: str | torch.device = "cuda", weights_dir: str | os.PathLike | None = None) -> torch.nn.Module:
    """Load RAFT-large in eval mode on ``device``, downloading the weights on first use.

    The file name ends in the first eight hexadecimal digits of the file's SHA-256 (``ff5fadd5``), which the
    download checks.

    Raises:
        RuntimeError: if the downloaded file's SHA-256 does not start with them (a wrong or cut-off download); no
            weights file is left behind.

    """
    path = weights_path(weights_dir)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(WEIGHTS.url, str(path), hash_prefix=path.stem.rsplit("-", 1)[1])
    model = raft_large(weights=None)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(device).eval()
