"""Test the real RAFT model on the GPU (skipped without CUDA or without the weights)."""

from pathlib import Path

import pytest
import torch
from conftest import found, needs_ffmpeg

from comfyui_video_denoise.raft import weights_path

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
    pytest.mark.skipif(not found(weights_path), reason="needs the RAFT weights in the model folder"),
]


def test_raft_finds_a_known_shift() -> None:
    """Check that RAFT finds a known 3-pixel shift between two frames."""
    from comfyui_video_denoise.raft import load_raft
    from comfyui_video_denoise.stabilize import FlowCache

    g = torch.Generator().manual_seed(0)
    base = torch.nn.functional.avg_pool2d(torch.rand(1, 3, 132, 164, generator=g), 3, 1)  # smooth texture
    frames = {0: base[..., :128, 4 : 164 - 4], 1: base[..., :128, 1 : 161 - 4]}  # frame 1 = frame 0 moved 3 px right
    raft = load_raft("cuda")
    flows = FlowCache(raft, lambda i: frames[i].cuda(), 128, 156)
    f = flows(0, 1).float()[0, :, 16:-16, 16:-16]
    assert abs(f[0].median().item() - 3.0) < 0.3  # content of frame 0 is found 3 px to the right in frame 1
    assert abs(f[1].median().item()) < 0.3


@needs_ffmpeg
def test_stabilize_command_on_a_short_clip(tmp_path: Path, two_versions: dict[str, Path]) -> None:
    """Check the stabilize command end to end: real RAFT, NVENC segments, and the joined output."""
    from comfyui_video_denoise.cli import main
    from comfyui_video_denoise.video import probe

    src, out = two_versions["base"], tmp_path / "out.mp4"
    main(["stabilize", str(src), str(src), str(out), "--segment", "4"])
    info = probe(out)
    assert (info.width, info.height, info.frames) == (256, 192, 6)
    assert not (tmp_path / "out.segments").exists()  # the segments are removed once joined
