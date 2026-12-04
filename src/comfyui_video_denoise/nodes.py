"""ComfyUI nodes. ComfyUI loads them through the small loader that ``comfyui-video-denoise install-node`` writes.

ComfyUI's own modules (``comfy.*``) are imported inside the node functions, so this module also imports cleanly
outside ComfyUI (for tests and documentation).
"""

import inspect
from collections.abc import Callable
from typing import Any

import torch

from .stabilize import FlowModel, stabilize


class _ComfyRaft:
    """Call ComfyUI's own RAFT, which ComfyUI 0.46.0 and later give the node, as torchvision's RAFT is called.

    ComfyUI's model (``comfy.ldm.raft.model.RAFT``) takes one pair of (1, 3, H, W) images in -1..1, in its own dtype,
    and a dict of buffers, which it fills on its first call for that H and W. Every call writes the buffers that
    depend on the images before it reads them (the others depend on H and W alone), so the flow of a pair does not
    depend on the pairs the dict served before, nor on their order. The model runs a fixed 12 refinement iterations
    and returns the float32 flow alone, (1, 2, H, W).

    The stabilizer asks for flows in batches, as torchvision's model takes them. This wrapper runs them one pair at a
    time, with one dict for the run and a fresh one whenever the frame size changes, and returns them as torchvision's
    model returns its estimates: ``[flows]``, (B, 2, H, W). The model stays where ComfyUI's model management put it;
    its layers bring the weights to the images' device and dtype.

    With dynamic VRAM on a CUDA device, ComfyUI may capture the model's update loop as a CUDA graph on the buffers of
    one dict, and it replays that graph on later calls, whatever dict they bring, until
    ``comfy.model_prefetch.cleanup_prefetch_queues()`` drops it. So the wrapper calls ``cleanup`` before it starts
    each dict, the first one included, as ComfyUI's own caller does before it starts its dict (``RaftOpticalFlow`` in
    ``comfy_extras/void_noise_warp.py``). Without ``cleanup``, a fresh dict after the first one is right only where
    ComfyUI captures no graphs; the node keeps one frame size for the whole run.

    Args:
        model: ComfyUI's RAFT, as ``Load Optical Flow Model`` puts it in its model patcher.
        cleanup: ``comfy.model_prefetch.cleanup_prefetch_queues``, or None in a ComfyUI that lacks it.

    """

    ITERATIONS = 12  # what the model's forward runs (ITERATIONS in comfy/ldm/raft/model.py)

    def __init__(self, model: Any, cleanup: Callable[[], object] | None) -> None:
        self.model = model
        self.cleanup = cleanup
        self.size: tuple[int, int] | None = None
        self.state: dict[str, Any] = {}

    def __call__(self, image1: torch.Tensor, image2: torch.Tensor, /, *, num_flow_updates: int) -> list[torch.Tensor]:
        """Return ``[flows]``: the flow from each image of ``image1`` to the same one of ``image2``, (B, 2, H, W).

        Args:
            image1: (B, 3, H, W) images in -1..1, with H and W multiples of 8.
            image2: the images the motion is measured to, the same shape.
            num_flow_updates: refinement iterations; ComfyUI's RAFT runs 12 and takes no other number.

        Raises:
            ValueError: if ``num_flow_updates`` is not 12.

        """
        if num_flow_updates != self.ITERATIONS:
            raise ValueError(
                f"ComfyUI's RAFT runs {self.ITERATIONS} refinement iterations, got num_flow_updates={num_flow_updates}"
            )
        size = (image1.shape[-2], image1.shape[-1])
        if size != self.size:  # the model sizes a dict's buffers on its first call with that dict
            if self.cleanup is not None:  # drop the graphs captured on the buffers of another dict
                self.cleanup()
            self.size, self.state = size, {}
        dtype = self.model.dtype
        pairs = zip(image1, image2, strict=True)
        return [torch.cat([self.model(a[None].to(dtype), b[None].to(dtype), self.state) for a, b in pairs])]


def _takes(model: Any, name: str) -> bool:
    """Return whether calling ``model`` takes an argument called ``name`` (for a torch module, its ``forward``)."""
    try:
        return name in inspect.signature(getattr(model, "forward", model)).parameters
    except (TypeError, ValueError):  # not callable, or no signature to read
        return False


class RestoreTemporalStabilize:
    """Motion-compensated temporal averaging of video frames (RAFT optical flow), weighted against ghosting.

    At the default sigma, moving and occluded parts fall back to the frame itself and do not ghost; a much looser
    sigma averages more of them in and can smear them.

    Its settings start at the stabilizer's defaults (``stabilize.stabilize_iter``), as the command line's do.

    """

    CATEGORY = "image/video"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "run"
    DESCRIPTION = (
        "Motion-compensated temporal averaging: every frame is averaged with its motion-aligned "
        "neighbours (RAFT optical flow), weighted so that moving or occluded parts fall back to the "
        "frame itself, which keeps them from ghosting at the default sigma (a much looser sigma averages more "
        "and can smear them). Removes frame-to-frame shimmer and crawl. Connect "
        "'Load Optical Flow Model' (RAFT-large in models/optical_flow), which gives ComfyUI's own RAFT in "
        "ComfyUI 0.46.0 and later and torchvision's in earlier releases; the node runs either."
    )

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, dict[str, tuple[str, dict[str, Any]]]]:
        """Return the inputs shown on the node."""
        return {
            "required": {
                "images": (
                    "IMAGE",
                    {"tooltip": "The video frames to stabilize, e.g. the output of a restoration or denoising model."},
                ),
                "optical_flow": (
                    "OPTICAL_FLOW",
                    {
                        "tooltip": "From 'Load Optical Flow Model' (RAFT-large): ComfyUI's own RAFT in ComfyUI "
                        "0.46.0 and later, torchvision's in earlier releases."
                    },
                ),
                "radius": (
                    "INT",
                    {
                        "default": 6,
                        "min": 1,
                        "max": 16,
                        "tooltip": "Neighbours on each side (6 = average up to 13 frames).",
                    },
                ),
                "sigma": (
                    "FLOAT",
                    {
                        "default": 3.0,
                        "min": 0.5,
                        "max": 30.0,
                        "step": 0.1,
                        "tooltip": "Mismatch tolerance in 8-bit levels of the blurred reference. "
                        "Lower = stricter (less ghosting risk, less smoothing).",
                    },
                ),
                "fb_tolerance": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.1,
                        "max": 10.0,
                        "step": 0.1,
                        "tooltip": "Forward-backward flow consistency limit in pixels (plus 5% of the motion).",
                    },
                ),
                "flow_scale": (
                    "FLOAT",
                    {
                        "default": 0.5,
                        "min": 0.25,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Resolution at which RAFT runs (0.5 = half size, then upsampled).",
                    },
                ),
            },
            "optional": {
                "reference": (
                    "IMAGE",
                    {
                        "tooltip": "Frames used for motion and mismatch, same size and length as "
                        "images. Use the original render when stabilizing an "
                        "AI-restored version. Default: images."
                    },
                ),
                "mask": (
                    "MASK",
                    {
                        "tooltip": "Where to apply (1) or keep the input (0), e.g. a background mask. "
                        "Default: everywhere."
                    },
                ),
            },
        }

    def run(
        self,
        images: torch.Tensor,
        optical_flow: Any,
        radius: int,
        sigma: float,
        fb_tolerance: float,
        flow_scale: float,
        reference: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor]:
        """Stabilize ``images`` (N, H, W, 3).

        ``optical_flow`` is the model patcher from ComfyUI's ``Load Optical Flow Model`` node, which ComfyUI's model
        management loads. In ComfyUI 0.46.0 and later it holds ComfyUI's own RAFT, which the node runs as ComfyUI's
        own caller of that model does: it runs the model one frame pair at a time (``_ComfyRaft``), after
        ``comfy.model_prefetch.cleanup_prefetch_queues()`` (where ComfyUI has it), and leaves it where model management
        put it. In earlier releases it holds torchvision's RAFT-large, which the node moves to ComfyUI's device and
        sets to eval mode.

        Raises:
            ValueError: if ``reference`` differs from ``images`` in frames or size, or if ``mask`` has neither one
                frame nor as many as ``images`` (naming both counts); before the model is loaded.
            TypeError: if the model in ``optical_flow`` takes neither ComfyUI's RAFT's ``state`` nor torchvision's
                ``num_flow_updates``; before the model is loaded.

        """
        import comfy.model_management  # ty: ignore[import-not-found] - only exists inside ComfyUI
        import comfy.utils  # ty: ignore[import-not-found]

        if reference is None:
            reference = images
        if reference.shape != images.shape:
            raise ValueError(
                f"reference {tuple(reference.shape)} must have the same frames and size as images {tuple(images.shape)}"
            )
        if mask is not None:
            if mask.dim() == 2:
                mask = mask.unsqueeze(0)
            if mask.shape[0] == 1 and images.shape[0] > 1:
                mask = mask.expand(images.shape[0], -1, -1)
            if mask.shape[0] != images.shape[0]:
                raise ValueError(
                    f"mask has {mask.shape[0]} frames and images {images.shape[0]}: give one mask, which is used for "
                    "every frame, or one per frame"
                )
            if mask.shape[1:] != images.shape[1:3]:
                mask = torch.nn.functional.interpolate(
                    mask.unsqueeze(1).float(), size=images.shape[1:3], mode="bilinear"
                ).squeeze(1)
        model = optical_flow.model
        comfy_raft = _takes(model, "state")
        if not comfy_raft and not _takes(model, "num_flow_updates"):
            raise TypeError(
                "optical_flow must hold RAFT-large from 'Load Optical Flow Model': ComfyUI's own RAFT (ComfyUI 0.46.0 "
                f"and later) or torchvision's (earlier releases), got {type(model).__name__}"
            )
        comfy.model_management.load_model_gpu(optical_flow)
        device = comfy.model_management.get_torch_device()
        if comfy_raft:  # run as ComfyUI's own caller runs it (RaftOpticalFlow in comfy_extras/void_noise_warp.py)
            # The cleanup, which _ComfyRaft runs before each dict of buffers, drops what earlier model runs left in
            # ComfyUI's weight prefetching: CUDA graphs captured on other buffers, pinned and cast weights. ComfyUI's
            # executor also runs it after every node whenever dynamic VRAM is on, the only case with such graphs, so
            # in a ComfyUI that lacks it the node goes on.
            try:
                from comfy.model_prefetch import cleanup_prefetch_queues  # ty: ignore[import-not-found] - in ComfyUI
            except ImportError:
                cleanup_prefetch_queues = None
            raft: FlowModel = _ComfyRaft(model, cleanup_prefetch_queues)
        else:
            raft = optical_flow.model.to(device).eval()
        pbar = comfy.utils.ProgressBar(images.shape[0])
        out = stabilize(
            images,
            reference,
            raft,
            radius=radius,
            sigma=sigma,
            fb_tol=fb_tolerance,
            flow_scale=flow_scale,
            mask=mask,
            device=device,
            progress=pbar.update_absolute,
        )
        return (out,)


NODE_CLASS_MAPPINGS = {"RestoreTemporalStabilize": RestoreTemporalStabilize}
NODE_DISPLAY_NAME_MAPPINGS = {"RestoreTemporalStabilize": "Temporal Stabilize (RAFT, motion-compensated)"}
