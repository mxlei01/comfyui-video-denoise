"""Test the ComfyUI node, with stand-ins for ComfyUI's own modules so that it runs outside ComfyUI."""

import inspect
import re
import sys
import types
from collections.abc import Callable
from typing import Any, Self

import pytest
import torch
from conftest import ZeroFlowRaft, noisy_static
from torchvision.models.optical_flow import raft_large

from comfyui_video_denoise import nodes
from comfyui_video_denoise.cli import build_parser
from comfyui_video_denoise.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS, RestoreTemporalStabilize
from comfyui_video_denoise.stabilize import stabilize_iter
from comfyui_video_denoise.stabilize_video import stabilize_video


class MovableZeroFlowRaft(ZeroFlowRaft):
    """The zero-motion RAFT stand-in with the ``to``/``eval`` calls the node makes on a real model.

    It also keeps every image it is given, in ``images``.

    """

    training: bool = True  # as a torch.nn.Module starts out

    def __init__(self) -> None:
        super().__init__()
        self.images: list[torch.Tensor] = []

    def __call__(self, a: torch.Tensor, b: torch.Tensor, num_flow_updates: int = 12) -> list[torch.Tensor]:
        """Keep both images, then answer like the zero-motion stand-in."""
        self.images.extend([a, b])
        return super().__call__(a, b, num_flow_updates)

    def to(self, device: str | torch.device) -> Self:
        """Return the model itself (it has no weights to move)."""
        return self

    def eval(self) -> Self:
        """Switch to inference mode, as ``torch.nn.Module.eval`` does; return the model itself."""
        self.training = False
        return self


class FakeOpticalFlow:
    """Stands in for the model patcher that ComfyUI's ``Load Optical Flow Model`` node outputs."""

    def __init__(self) -> None:
        self.model = MovableZeroFlowRaft()


class ComfyRaftStandIn(torch.nn.Module):
    """Stands in for ComfyUI's own RAFT (ComfyUI 0.46.0 and later): one pair at a time, with a dict of buffers.

    As the real model does, it fills the dict on its first call, fails on a call of another frame size with that
    dict, and returns the float32 flow alone. It answers zero motion, and keeps each call's images and dict in
    ``calls``.

    """

    def __init__(self, dtype: torch.dtype = torch.float16) -> None:
        super().__init__()
        self.dtype = dtype
        self.calls: list[tuple[torch.Tensor, torch.Tensor, dict[str, Any]]] = []

    def forward(self, image1: torch.Tensor, image2: torch.Tensor, state: dict[str, Any]) -> torch.Tensor:
        """Record the call, fill ``state`` on the first one, and return zero flow, (1, 2, H, W).

        Raises:
            RuntimeError: if ``state`` holds buffers for another frame size.

        """
        size = tuple(image1.shape[-2:])
        state.setdefault("size", size)
        if state["size"] != size:
            raise RuntimeError(f"the buffers are for {state['size']}, the images {size}")
        self.calls.append((image1, image2, state))
        return torch.zeros(1, 2, *size)


class FakeComfyOpticalFlow:
    """Stands in for the model patcher of ``Load Optical Flow Model`` in ComfyUI 0.46.0 and later."""

    def __init__(self, model: Any) -> None:
        self.model = model


def _module(name: str, **attrs: object) -> types.ModuleType:
    """Return a module object called ``name`` with the given attributes."""
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    return mod


@pytest.fixture
def progress(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int | None]]:
    """Install stand-ins for ``comfy.model_management`` and ``comfy.utils``; return the progress bar updates."""
    updates: list[tuple[int, int | None]] = []

    class ProgressBar:
        """Records the updates ComfyUI's progress bar would show."""

        def __init__(self, total: int) -> None:
            self.total = total

        def update_absolute(self, value: int, total: int | None = None) -> None:
            """Record an update."""
            updates.append((value, total))

    def load_model_gpu(patcher: object) -> None:
        """Do nothing: the stand-in model needs no loading."""

    model_management = _module(
        "comfy.model_management", load_model_gpu=load_model_gpu, get_torch_device=lambda: torch.device("cpu")
    )
    utils = _module("comfy.utils", ProgressBar=ProgressBar)
    monkeypatch.setitem(sys.modules, "comfy", _module("comfy", model_management=model_management, utils=utils))
    monkeypatch.setitem(sys.modules, "comfy.model_management", model_management)
    monkeypatch.setitem(sys.modules, "comfy.utils", utils)
    return updates


def _run(images: torch.Tensor, **kw: torch.Tensor) -> torch.Tensor:
    """Run the node with radius 2 and a loose mismatch tolerance; return its output frames."""
    (out,) = RestoreTemporalStabilize().run(
        images, FakeOpticalFlow(), radius=2, sigma=10.0, fb_tolerance=1.0, flow_scale=0.5, **kw
    )
    return out


def test_node_definition() -> None:
    """Check the node's registration and its inputs."""
    assert NODE_CLASS_MAPPINGS["RestoreTemporalStabilize"] is RestoreTemporalStabilize
    assert "RestoreTemporalStabilize" in NODE_DISPLAY_NAME_MAPPINGS
    inputs = RestoreTemporalStabilize.INPUT_TYPES()
    assert set(inputs["required"]) == {"images", "optical_flow", "radius", "sigma", "fb_tolerance", "flow_scale"}
    assert set(inputs["optional"]) == {"reference", "mask"}


def test_node_defaults_match_the_stabilizer() -> None:
    """Check that the node starts from the stabilizer's defaults, as the command line does, within its own ranges."""
    required = RestoreTemporalStabilize.INPUT_TYPES()["required"]
    library = inspect.signature(stabilize_iter).parameters
    param_of = {"radius": "radius", "sigma": "sigma", "fb_tolerance": "fb_tol", "flow_scale": "flow_scale"}
    for name, param in param_of.items():
        spec = required[name][1]
        assert spec["default"] == library[param].default, name
        assert spec["min"] <= spec["default"] <= spec["max"], name
    whole_file = inspect.signature(stabilize_video).parameters
    command = build_parser().parse_args(["stabilize", "src.mov", "ref.mov", "out.mp4"])
    for name in ("radius", "sigma", "flow_scale"):  # the settings stabilize_video and the command line expose
        assert whole_file[name].default == getattr(command, name) == required[name][1]["default"], name


def test_node_stabilizes_and_reports_progress(progress: list[tuple[int, int | None]]) -> None:
    """Check that the node averages away static noise and moves ComfyUI's progress bar once per frame."""
    clean, noisy = noisy_static(n=5, sigma=0.02)
    out = _run(noisy)
    assert out.shape == noisy.shape
    assert (out - clean).std() < 0.7 * (noisy - clean).std()
    assert progress == [(t, 5) for t in range(1, 6)]


def test_node_reads_motion_and_mismatch_from_the_reference(progress: list[tuple[int, int | None]]) -> None:
    """Check that motion and mismatch come from the reference: RAFT sees only it; a still one makes every weight 1."""
    _, noisy = noisy_static(n=5, sigma=0.05)
    reference = torch.full_like(noisy, 0.25)  # a still, flat grey: no motion and no mismatch anywhere
    flow = FakeOpticalFlow()
    (out,) = RestoreTemporalStabilize().run(  # sigma 0.5 is strict: the noise itself would drop most neighbours
        noisy, flow, radius=2, sigma=0.5, fb_tolerance=1.0, flow_scale=0.5, reference=reference
    )
    images = torch.cat(flow.model.images)
    # the reference's 0.25 grey in RAFT's -1..1, exactly: it stays 0.25 through half precision, resizing and padding
    assert (images.min().item(), images.max().item()) == pytest.approx((-0.5, -0.5), abs=1e-3)
    for t in range(5):
        # radius 2; the frames pass through float16 on the way, which rounds 0..1 values by at most 2.5e-4
        assert torch.allclose(out[t], noisy[max(0, t - 2) : t + 3].mean(0), atol=1e-3), t


def test_node_passes_its_settings_to_stabilize(
    progress: list[tuple[int, int | None]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that the node hands its images, reference and settings to the stabilizer, with RAFT in eval mode."""
    calls: list[dict[str, Any]] = []

    def record(source: torch.Tensor, reference: torch.Tensor, raft: MovableZeroFlowRaft, **kw: Any) -> torch.Tensor:
        """Record the arguments by name; return the source unchanged."""
        calls.append({"source": source, "reference": reference, "raft": raft, **kw})
        return source

    monkeypatch.setattr(nodes, "stabilize", record)
    _, noisy = noisy_static(n=3)
    reference = noisy.flip(0)
    RestoreTemporalStabilize().run(
        noisy, FakeOpticalFlow(), radius=3, sigma=4.5, fb_tolerance=2.0, flow_scale=0.75, reference=reference
    )
    [call] = calls
    assert torch.equal(call["source"], noisy)
    assert torch.equal(call["reference"], reference)
    assert not call["raft"].training  # RAFT's batch norm must use its trained statistics, not the batch's
    settings = {name: call[name] for name in ("radius", "sigma", "fb_tol", "flow_scale")}
    assert settings == {"radius": 3, "sigma": 4.5, "fb_tol": 2.0, "flow_scale": 0.75}


def test_node_broadcasts_and_resizes_the_mask(progress: list[tuple[int, int | None]]) -> None:
    """Check that one half-size mask is used for every frame: zero keeps the input."""
    _, noisy = noisy_static(n=4)
    out = _run(noisy, mask=torch.zeros(noisy.shape[1] // 2, noisy.shape[2] // 2))
    assert torch.allclose(out, noisy, atol=1e-3)


def test_node_resizes_the_mask_without_transposing_it(progress: list[tuple[int, int | None]]) -> None:
    """Check that a half-size mask lands where it was drawn: stabilized on the left, untouched on the right."""
    _, noisy = noisy_static(n=4)
    h, w = noisy.shape[1:3]
    mask = torch.zeros(h // 2, w // 2)
    mask[:, : w // 4] = 1.0  # the left half of the picture
    out = _run(noisy, mask=mask)
    # the 2x bilinear upsampling blends the edge into columns 31 and 32: stay two columns clear of it
    left, right = slice(None, w // 2 - 2), slice(w // 2 + 2, None)
    assert torch.allclose(out[:, :, right], noisy[:, :, right], atol=1e-3)  # only float16 rounding, <= 2.5e-4
    # averaging 3-4 frames moves each pixel by about 0.03 (noise sigma 0.05)
    assert (out[:, :, left] - noisy[:, :, left]).abs().mean() > 0.01


def test_node_refuses_a_mask_with_another_number_of_frames(progress: list[tuple[int, int | None]]) -> None:
    """Check that a mask of neither one frame nor one per image is refused, naming both counts, before RAFT runs.

    One mask frame, with or without its frame axis, is used for every image.

    """
    _, noisy = noisy_static(n=4)
    h, w = noisy.shape[1:3]
    for frames in (3, 5):
        flow = FakeOpticalFlow()
        with pytest.raises(ValueError, match=re.escape(f"mask has {frames} frames and images 4: give one mask")):
            RestoreTemporalStabilize().run(
                noisy, flow, radius=2, sigma=10.0, fb_tolerance=1.0, flow_scale=0.5, mask=torch.ones(frames, h, w)
            )
        assert flow.model.images == []
    assert torch.allclose(_run(noisy, mask=torch.zeros(1, h, w)), noisy, atol=1e-3)  # zero keeps every input frame


def test_node_refuses_a_reference_of_another_size(progress: list[tuple[int, int | None]]) -> None:
    """Check that the reference must have the frames and size of the images."""
    _, noisy = noisy_static(n=4)
    with pytest.raises(ValueError, match="same frames and size"):
        _run(noisy, reference=noisy[:3])


def _run_comfy(images: torch.Tensor, model: Any, **kw: torch.Tensor) -> torch.Tensor:
    """Run the node with ``model`` in a stand-in model patcher and ``_run``'s settings; return its output frames."""
    (out,) = RestoreTemporalStabilize().run(
        images, FakeComfyOpticalFlow(model), radius=2, sigma=10.0, fb_tolerance=1.0, flow_scale=0.5, **kw
    )
    return out


def test_node_runs_comfyuis_own_raft_one_pair_at_a_time(
    progress: list[tuple[int, int | None]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that the node runs ComfyUI's own RAFT as ComfyUI does, and its frames come out as with torchvision's.

    The model is loaded, ``comfy.model_prefetch.cleanup_prefetch_queues`` runs once, and only then does the model
    see a frame pair: each pair alone, cast to the model's dtype, all with one dict of buffers. torchvision's model
    sees the same pairs, in batches. Without the adapter, the node calls ComfyUI's model as torchvision's and stops
    with "TypeError: ...forward() got an unexpected keyword argument 'num_flow_updates'".

    """
    raft = ComfyRaftStandIn()
    events: list[str] = []

    def load(patcher: FakeComfyOpticalFlow) -> None:
        """Record the load."""
        events.append("load")

    def cleanup() -> None:
        """Record the cleanup, with the number of pairs the model has seen."""
        events.append(f"cleanup after {len(raft.calls)} pairs")

    monkeypatch.setattr(sys.modules["comfy.model_management"], "load_model_gpu", load)
    prefetch = _module("comfy.model_prefetch", cleanup_prefetch_queues=cleanup)
    monkeypatch.setitem(sys.modules, "comfy.model_prefetch", prefetch)
    _, noisy = noisy_static(n=5, sigma=0.02)
    out = _run_comfy(noisy, raft)
    assert events == ["load", "cleanup after 0 pairs"]
    assert progress == [(t, 5) for t in range(1, 6)]
    torchvision = FakeOpticalFlow()
    (expected,) = RestoreTemporalStabilize().run(
        noisy, torchvision, radius=2, sigma=10.0, fb_tolerance=1.0, flow_scale=0.5
    )
    assert torch.equal(out, expected)  # both models see no motion
    batches = torchvision.model.images  # image1 and image2 of each batch, in turn
    assert all(a.shape == b.shape == (1, *batches[0].shape[1:]) for a, b, _ in raft.calls)
    assert {(a.dtype, b.dtype) for a, b, _ in raft.calls} == {(torch.float16, torch.float16)}
    assert torch.equal(torch.cat([a for a, _, _ in raft.calls]), torch.cat(batches[0::2]).half())
    assert torch.equal(torch.cat([b for _, b, _ in raft.calls]), torch.cat(batches[1::2]).half())
    state = raft.calls[0][2]
    assert all(s is state for _, _, s in raft.calls)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32], ids=["float16", "float32"])
def test_comfyuis_raft_gets_a_fresh_dict_of_buffers_for_each_frame_size(dtype: torch.dtype) -> None:
    """Check that ComfyUI's RAFT gets one dict of buffers while the frame size stays, and a fresh one when it changes.

    The model sizes the buffers on its first call with a dict, so a dict cannot serve another frame size. Each dict,
    the first one included, comes after ``cleanup_prefetch_queues``: ComfyUI may capture the model's update loop as
    a CUDA graph on the buffers of one dict and replay it on later calls whatever dict they bring, until that cleanup
    drops it. The images reach the model in its dtype, and the flows come back as torchvision's model returns them:
    the batch as one float32 tensor, in a list.

    """
    raft = ComfyRaftStandIn(dtype)
    cleanups: list[int] = []

    def cleanup() -> None:
        """Record the cleanup, with the number of pairs the model has seen."""
        cleanups.append(len(raft.calls))

    adapter = nodes._ComfyRaft(raft, cleanup)
    for h, w in ((128, 128), (128, 128), (128, 136), (128, 128)):
        a = torch.zeros(2, 3, h, w, dtype=torch.float64)
        result = adapter(a, a, num_flow_updates=12)
        assert type(result) is list
        [flows] = result
        assert (flows.shape, flows.dtype) == ((2, 2, h, w), torch.float32)
    assert cleanups == [0, 4, 6]
    assert {(a.dtype, b.dtype) for a, b, _ in raft.calls} == {(dtype, dtype)}
    states = [state for _, _, state in raft.calls]  # two pairs per call
    assert all(s is states[0] for s in states[:4])
    assert states[5] is states[4]
    assert states[4] is not states[0]
    assert states[7] is states[6]
    assert all(states[6] is not s for s in states[:6])


def test_comfyuis_raft_refuses_another_number_of_iterations() -> None:
    """Check that ComfyUI's RAFT, which always runs 12 refinement iterations, is not asked for another number."""
    raft = ComfyRaftStandIn(torch.float32)
    a = torch.zeros(1, 3, 128, 128)
    for n in (1, 11, 13, 32):
        with pytest.raises(ValueError, match=re.escape(f"runs 12 refinement iterations, got num_flow_updates={n}")):
            nodes._ComfyRaft(raft, None)(a, a, num_flow_updates=n)
    assert raft.calls == []


@pytest.mark.parametrize("prefetch", [None, _module("comfy.model_prefetch")], ids=["no module", "no function"])
def test_node_runs_comfyuis_own_raft_without_the_prefetch_cleanup(
    progress: list[tuple[int, int | None]], monkeypatch: pytest.MonkeyPatch, prefetch: types.ModuleType | None
) -> None:
    """Check that the node runs ComfyUI's own RAFT in a ComfyUI without ``comfy.model_prefetch``'s cleanup.

    The cleanup drops what earlier model runs left in ComfyUI's weight prefetching (CUDA graphs captured on other
    buffers, pinned and cast weights), and ComfyUI's executor also runs it after every node whenever dynamic VRAM is
    on, the only case with such graphs; so the node goes on without it. ComfyUI's RAFT imports
    ``comfy.model_prefetch`` itself, so only the function can be missing where that model exists: the case without
    the module is kept as a defensive one.

    """
    if prefetch is None:
        monkeypatch.delitem(sys.modules, "comfy.model_prefetch", raising=False)
    else:
        monkeypatch.setitem(sys.modules, "comfy.model_prefetch", prefetch)
    _, noisy = noisy_static(n=4)
    raft = ComfyRaftStandIn()
    assert torch.equal(_run_comfy(noisy, raft), _run(noisy))
    assert raft.calls


def test_node_refuses_a_model_it_cannot_call(
    progress: list[tuple[int, int | None]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that a model called neither as ComfyUI's RAFT nor as torchvision's is refused before it is loaded.

    The error names both models. The check of the reference comes first.

    """
    loads: list[object] = []
    monkeypatch.setattr(sys.modules["comfy.model_management"], "load_model_gpu", loads.append)
    _, noisy = noisy_static(n=4)
    for model, name in ((torch.nn.Identity(), "Identity"), (object(), "object")):
        with pytest.raises(TypeError, match=re.escape(f"got {name}")) as raised:
            _run_comfy(noisy, model)
        assert "ComfyUI's own RAFT (ComfyUI 0.46.0 and later) or torchvision's (earlier releases)" in str(raised.value)
        with pytest.raises(ValueError, match="same frames and size"):
            _run_comfy(noisy, model, reference=noisy[:3])
    assert loads == []


def test_node_hands_torchvisions_raft_to_the_stabilizer_itself(
    progress: list[tuple[int, int | None]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that torchvision's RAFT reaches the stabilizer itself, on ComfyUI's device and in eval mode.

    ComfyUI's own RAFT reaches it through the adapter. torchvision's model is built without weights: only its
    interface matters here. ComfyUI's model stays as ComfyUI's loader and model management have it: neither moved
    nor cast (``to``, ``float``, ``half``, ``cuda`` and the like all go through ``torch.nn.Module._apply``), nor
    switched to eval mode.

    """
    rafts: list[Any] = []
    devices: list[torch.device] = []
    moves: list[Callable[[torch.Tensor], torch.Tensor]] = []

    def record(source: torch.Tensor, reference: torch.Tensor, raft: Any, **kw: Any) -> torch.Tensor:
        """Record the model; return the source unchanged."""
        rafts.append(raft)
        return source

    def record_device(device: torch.device) -> torch.nn.Module:
        """Record the device torchvision's model is moved to, and leave the model where it is."""
        devices.append(device)
        return torchvision

    def record_move(fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> torch.nn.Module:
        """Record a move or cast of ComfyUI's model, and leave the model as it is."""
        moves.append(fn)
        return comfys_raft

    monkeypatch.setattr(nodes, "stabilize", record)
    _, noisy = noisy_static(n=3)
    torchvision = raft_large(weights=None)  # in training mode, as a torch module starts out
    monkeypatch.setattr(torchvision, "to", record_device)
    comfys_raft = ComfyRaftStandIn()
    monkeypatch.setattr(comfys_raft, "_apply", record_move)
    for model in (torchvision, comfys_raft):
        _run_comfy(noisy, model)
    assert rafts[0] is torchvision
    assert devices == [torch.device("cpu")]  # the device the stand-in for comfy.model_management gives
    assert not torchvision.training
    assert isinstance(rafts[1], nodes._ComfyRaft)
    assert rafts[1].model is comfys_raft
    assert moves == []
    assert comfys_raft.training  # as the stand-in starts out: not switched to eval mode
