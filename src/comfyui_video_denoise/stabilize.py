"""Motion-compensated temporal stabilizer: the algorithm shared by the command line and the ComfyUI node.

For every frame t and each neighbour t+k (0 < |k| <= radius):

1. RAFT optical flow t -> t+k and back is computed on the REFERENCE frames at reduced resolution. The reference
   is normally the original render the input was made from; it can be the input itself.
2. The SOURCE frame t+k is warped onto frame t.
3. Per-pixel weight = exp(-d^2 / 2 sigma^2), where d is the blurred-luma mismatch of the warped REFERENCE in
   8-bit levels, times a forward-backward flow consistency test. Occlusions and flow errors therefore fall back
   to frame t itself instead of ghosting.
4. Output = weighted mean, with weight 1 for frame t. An optional mask blends the result back into the source
   (1 = stabilized, 0 = untouched).

Frames stream through a sliding window, so clip length is limited by system RAM, not VRAM.
"""

from collections.abc import Callable, Iterator, Sequence
from typing import Any, Protocol

import torch
import torch.nn.functional as F


class FlowModel(Protocol):
    """What the stabilizer needs from RAFT: ``model(a, b, num_flow_updates=n)[-1]`` is the flow from a to b.

    torchvision's RAFT models fit, and so does any stand-in with the same call.

    """

    def __call__(self, image1: torch.Tensor, image2: torch.Tensor, /, *, num_flow_updates: int) -> Sequence[Any]:
        """Return the flow estimates from ``image1`` to ``image2``, (B, 2, H, W) each, the last one the best."""
        ...


class Frames(Protocol):
    """Video frames by number: ``frames[i]`` is an (H, W, 3) float tensor in 0..1; ``shape`` is (N, H, W, 3).

    A tensor fits, and so does a streaming reader such as :class:`comfyui_video_denoise.video.StreamFrames`.

    """

    @property
    def shape(self) -> Sequence[int]:
        """Return (N, H, W, 3)."""
        ...

    def __getitem__(self, i: int, /) -> torch.Tensor:
        """Return frame ``i`` as an (H, W, 3) float tensor in 0..1."""
        ...


def luma(x: torch.Tensor) -> torch.Tensor:
    """Return the Rec.709 luma of (B, 3, H, W) RGB, as (B, 1, H, W)."""
    return 0.2126 * x[:, 0:1] + 0.7152 * x[:, 1:2] + 0.0722 * x[:, 2:3]


def blur(x: torch.Tensor, s: float) -> torch.Tensor:
    """Blur with a separable Gaussian of standard deviation ``s`` pixels (edges replicated)."""
    r = int(3 * s + 0.5)
    k = torch.exp(-(torch.arange(-r, r + 1, device=x.device, dtype=torch.float32) ** 2) / (2 * s * s))
    k = (k / k.sum()).to(x.dtype)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))


def warp(img: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Sample ``img`` at x + flow(x). img (1, C, H, W), flow (1, 2, H, W) in pixels."""
    _, _, h, w = img.shape
    yy, xx = torch.meshgrid(torch.arange(h, device=img.device), torch.arange(w, device=img.device), indexing="ij")
    gx = (xx + flow[0, 0]) / (w - 1) * 2 - 1
    gy = (yy + flow[0, 1]) / (h - 1) * 2 - 1
    grid = torch.stack([gx, gy], -1).unsqueeze(0).to(img.dtype)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=True)


class FlowCache:
    """RAFT flow between reference frames at reduced resolution, upsampled to full resolution and cached.

    Args:
        raft: a torchvision RAFT model (called as ``raft(a, b, num_flow_updates=iters)``).
        get_ref_small: frame index -> (1, 3, h, w) reference frame at flow resolution, 0..1.
        height: full frame height.
        width: full frame width.
        iters: RAFT refinement iterations.

    """

    def __init__(
        self, raft: FlowModel, get_ref_small: Callable[[int], torch.Tensor], height: int, width: int, iters: int = 12
    ) -> None:
        """Create an empty cache."""
        self.raft, self.get_ref_small, self.H, self.W, self.iters = raft, get_ref_small, height, width, iters
        self.cache: dict[tuple[int, int], torch.Tensor] = {}

    @torch.no_grad()
    def prefetch(self, pairs: list[tuple[int, int]], batch: int = 12) -> None:
        """Compute all missing (a, b) flows in batched RAFT calls (same numbers, much faster)."""
        todo = [pr for pr in dict.fromkeys(pairs) if pr not in self.cache]
        for i in range(0, len(todo), batch):
            chunk = todo[i : i + batch]
            sa = torch.cat([self.get_ref_small(a) for a, _ in chunk])
            sb = torch.cat([self.get_ref_small(b) for _, b in chunk])
            h, w = sa.shape[-2:]
            # RAFT needs sides that are multiples of 8 and at least 128 pixels (small clips, low flow_scale)
            ph, pw = max((-h) % 8, 128 - h), max((-w) % 8, 128 - w)
            pa = F.pad(sa * 2 - 1, (0, pw, 0, ph), mode="replicate")
            pb = F.pad(sb * 2 - 1, (0, pw, 0, ph), mode="replicate")
            f = self.raft(pa, pb, num_flow_updates=self.iters)[-1][..., :h, :w]
            f = F.interpolate(f, size=(self.H, self.W), mode="bilinear", align_corners=False)
            f = torch.cat([f[:, 0:1] * (self.W / w), f[:, 1:2] * (self.H / h)], 1)  # flow in full-size pixels
            for j, pr in enumerate(chunk):
                self.cache[pr] = f[j : j + 1].half()

    def __call__(self, a: int, b: int) -> torch.Tensor:
        """Return the flow from frame ``a`` to frame ``b``, (1, 2, H, W) half precision, in pixels."""
        if (a, b) not in self.cache:
            self.prefetch([(a, b)])
        return self.cache[(a, b)]

    def drop_before(self, t: int) -> None:
        """Forget flows that involve a frame before ``t``."""
        for key in [key for key in self.cache if min(key) < t]:
            del self.cache[key]


class FrameWindow:
    """Moves frames of an (N, H, W, 3) source to the device on demand, as (1, 3, H, W), and forgets old ones."""

    def __init__(self, frames: Frames, device: str | torch.device, dtype: torch.dtype = torch.float16) -> None:
        """Wrap ``frames`` (anything indexable by frame number)."""
        self.frames, self.device, self.dtype = frames, device, dtype
        self.cache: dict[int, torch.Tensor] = {}

    def __call__(self, i: int) -> torch.Tensor:
        """Return frame ``i`` on the device."""
        if i not in self.cache:
            self.cache[i] = self.frames[i].to(self.device).permute(2, 0, 1).unsqueeze(0).to(self.dtype)
        return self.cache[i]

    def drop_before(self, t: int) -> None:
        """Forget frames before ``t``."""
        for i in [i for i in self.cache if i < t]:
            del self.cache[i]


def check_flow_scale(flow_scale: float) -> None:
    """Check that ``flow_scale`` is more than 0 and at most 1: RAFT runs at that fraction of the frame size.

    Raises:
        ValueError: for 0, a negative value, a value above 1 or NaN.

    """
    if not 0 < flow_scale <= 1:
        raise ValueError(f"flow_scale must be more than 0 and at most 1, got {flow_scale}")


@torch.no_grad()
def stabilize_iter(
    source: Frames,
    reference: Frames,
    raft: FlowModel,
    *,
    radius: int = 6,
    sigma: float = 3.0,
    fb_tol: float = 1.0,
    flow_scale: float = 0.5,
    mask: torch.Tensor | None = None,
    device: str | torch.device = "cuda",
) -> Iterator[tuple[int, torch.Tensor]]:
    """Stabilize frame by frame, yielding ``(t, frame)`` in order; each frame is (H, W, 3) float32 on the CPU.

    Args:
        source: the frames to stabilize. Anything indexable by frame number that returns (H, W, 3) float tensors
            in 0..1 and has ``.shape == (N, H, W, 3)``. Frames are requested in increasing order, each exactly
            once, so a streaming reader such as :class:`comfyui_video_denoise.video.StreamFrames` works.
        reference: frames the motion and mismatch are measured on (same shape); pass ``source`` to use itself.
        raft: a torchvision RAFT model on ``device``.
        radius: neighbours on each side (6 averages up to 13 frames).
        sigma: mismatch tolerance in 8-bit levels of the blurred reference luma.
        fb_tol: forward-backward flow consistency limit in pixels (plus 5% of the motion).
        flow_scale: resolution at which RAFT runs, relative to the frames: more than 0, at most 1.
        mask: optional (N, H, W) weights: 1 = stabilize, 0 = keep the source.
        device: where the maths runs.

    Yields:
        ``(t, frame)`` for t = 0 .. N-1.

    Raises:
        ValueError: if ``reference`` and ``source`` differ in shape, or ``flow_scale`` is out of range (when the
            first frame is asked for).

    """
    n, h_full, w_full, _ = source.shape
    if tuple(reference.shape) != tuple(source.shape):
        raise ValueError(f"reference {tuple(reference.shape)} must match source {tuple(source.shape)}")
    check_flow_scale(flow_scale)
    src = FrameWindow(source, device)
    ref = src if reference is source else FrameWindow(reference, device)
    h, w = max(8, round(h_full * flow_scale)), max(8, round(w_full * flow_scale))
    small_cache: dict[int, torch.Tensor] = {}
    yb_cache: dict[int, torch.Tensor] = {}

    def ref_small(i: int) -> torch.Tensor:
        """Return reference frame ``i`` at flow resolution."""
        if i not in small_cache:
            small_cache[i] = F.interpolate(ref(i).float(), size=(h, w), mode="area")
        return small_cache[i]

    def ref_luma(i: int) -> torch.Tensor:
        """Return the blurred luma of reference frame ``i`` in 8-bit units."""
        if i not in yb_cache:
            yb_cache[i] = blur(luma(ref(i).float()), 1.5) * 255.0
        return yb_cache[i]

    flows = FlowCache(raft, ref_small, h_full, w_full)
    for t in range(n):
        nb = [s for s in range(t - radius, t + radius + 1) if s != t and 0 <= s < n]
        flows.prefetch([(t, s) for s in nb] + [(s, t) for s in nb])
        acc = src(t).float().clone()
        wsum = torch.ones_like(acc[:, :1])
        yt = ref_luma(t)
        for k in range(-radius, radius + 1):
            s = t + k
            if k == 0 or s < 0 or s >= n:
                continue
            f = flows(t, s).float()
            back = warp(flows(s, t).float(), f)
            fb = torch.hypot(f[:, 0:1] + back[:, 0:1], f[:, 1:2] + back[:, 1:2])
            d = yt - warp(ref_luma(s), f)
            consistent = (fb < fb_tol + 0.05 * torch.hypot(f[:, 0:1], f[:, 1:2])).float()
            wk = torch.exp(-(d * d) / (2 * sigma * sigma)) * consistent
            acc += wk * warp(src(s).float(), f)
            wsum += wk
        res = acc / wsum
        if mask is not None:
            m = mask[t].to(device).float().view(1, 1, h_full, w_full)
            res = m * res + (1 - m) * src(t).float()
        frame = res[0].permute(1, 2, 0).clamp(0, 1).cpu()
        lo = t + 1 - radius
        flows.drop_before(lo)
        src.drop_before(lo)
        ref.drop_before(lo)
        for cache in (small_cache, yb_cache):
            for i in [i for i in cache if i < lo]:
                del cache[i]
        yield t, frame


def stabilize(
    source: Frames,
    reference: Frames,
    raft: FlowModel,
    *,
    progress: Callable[[int, int], Any] | None = None,
    **kw: Any,
) -> torch.Tensor:
    """Stabilize a whole batch with :func:`stabilize_iter`; return (N, H, W, 3) float32 on the CPU.

    Args:
        source: the frames to stabilize, (N, H, W, 3) in 0..1.
        reference: frames the motion and mismatch are measured on.
        raft: a torchvision RAFT model.
        progress: optional callback ``(frames_done, total)``.
        **kw: passed to :func:`stabilize_iter`.

    """
    n, h, w, _ = source.shape
    out = torch.empty((n, h, w, 3), dtype=torch.float32)
    for t, frame in stabilize_iter(source, reference, raft, **kw):
        out[t] = frame
        if progress:
            progress(t + 1, n)
    return out
