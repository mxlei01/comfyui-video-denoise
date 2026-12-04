"""Check the stabilizer's per-pixel weights on synthetic CPU inputs."""

import math

import pytest
import torch
from conftest import ZeroFlowRaft

from comfyui_video_denoise.stabilize import stabilize


@pytest.mark.parametrize("fb_tol", [1.0, 3.0])
def test_flow_consistency_uses_the_return_trip_at_each_pixel(fb_tol: float) -> None:
    """Check that a neighbour contributes where its motion takes a pixel back to its starting point."""
    height, width = 16, 32
    source = torch.tensor([0.25, 0.75]).view(2, 1, 1, 1).expand(2, height, width, 3)
    reference = torch.full_like(source, 0.5)

    def paired_flow(a: torch.Tensor, b: torch.Tensor, *, num_flow_updates: int) -> list[torch.Tensor]:
        """Swap adjacent pixels in the left half and move them right in both directions in the right half."""
        flow = a.new_zeros(a.shape[0], 2, *a.shape[-2:])
        flow[:, 0] = 1
        flow[:, 0, :, 1 : width // 2 : 2] = -1
        return [flow]

    out = stabilize(source, reference, paired_flow, radius=1, flow_scale=1.0, fb_tol=fb_tol, device="cpu")
    # A round trip moves a pixel zero places on the left and two places on the right.
    expected = torch.full_like(source, 0.5)
    if fb_tol == 1.0:
        expected[:, :, width // 2 :] = source[:, :, width // 2 :]
    torch.testing.assert_close(out, expected)


def test_mismatch_weights_use_reference_luma_in_eight_bit_levels(zero_raft: ZeroFlowRaft) -> None:
    """Check the weighted mean when the reference changes by a known amount and the source changes more."""
    source = torch.tensor([0.0, 1.0]).view(2, 1, 1, 1).expand(2, 16, 24, 3)
    # Both greys are exactly representable when the frame window stores them in float16.
    reference = torch.tensor([0.5, 0.5 + 1 / 32]).view(2, 1, 1, 1).expand_as(source)
    sigma = 6.0
    weight = math.exp(-0.5 * (255 / 32 / sigma) ** 2)
    expected = torch.tensor([weight, 1.0]).view(2, 1, 1, 1).expand_as(source) / (1 + weight)
    out = stabilize(source, reference, zero_raft, radius=1, sigma=sigma, device="cpu")
    torch.testing.assert_close(out, expected)


def test_fractional_masks_blend_each_frame_independently(zero_raft: ZeroFlowRaft) -> None:
    """Check mask strength and frame indexing against a known two-frame average."""
    source = torch.tensor([0.0, 1.0]).view(2, 1, 1, 1).expand(2, 16, 24, 3)
    reference = torch.full_like(source, 0.5)
    ramp = torch.linspace(0, 1, 24).expand(16, 24)
    mask = torch.stack([ramp, ramp.flip(-1)])
    out = stabilize(source, reference, zero_raft, radius=1, mask=mask, device="cpu")
    expected = torch.stack([0.5 * mask[0], 1.0 - 0.5 * mask[1]])
    torch.testing.assert_close(out, expected.unsqueeze(-1).expand_as(source))
