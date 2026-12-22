"""Test the stabilizer algorithm on synthetic frames, on the CPU, with stand-ins for RAFT.

The tests at the end check which files a whole-file run keeps, deletes and refuses next to its output.
"""

import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from conftest import ShiftRaft, ZeroFlowRaft, ffprobe_streams, needs_ffmpeg, noisy_static, tone_starts, two_recordings

import comfyui_video_denoise.stabilize_video as stabilize_video_module
from comfyui_video_denoise.stabilize import FlowCache, blur, luma, stabilize, stabilize_iter, warp
from comfyui_video_denoise.stabilize_video import segment_chain, stabilize_video
from comfyui_video_denoise.video import (
    X265_MAIN10,
    SegmentWriter,
    VideoInfo,
    count_frames,
    probe,
    read_frames,
    write_prores,
)


def test_static_noise_is_averaged_away(zero_raft: ZeroFlowRaft) -> None:
    """Check that averaging aligned neighbours removes most of the noise of a static scene."""
    clean, noisy = noisy_static(n=9, sigma=0.01)
    out = stabilize(noisy, noisy, zero_raft, radius=4, sigma=10.0, device="cpu")
    err_in = (noisy - clean).std()
    err_out = (out - clean).std()
    # 9 frames, each averaged with up to 8 neighbours: the noise must drop well below half
    assert err_out < 0.5 * err_in


def test_each_frame_is_the_mean_of_the_source_frames_within_the_radius(zero_raft: ZeroFlowRaft) -> None:
    """Check that where the reference matches, each frame becomes the plain mean of the source frames in its window."""
    n, h, w = 6, 48, 64
    levels = torch.tensor([0.20, 0.35, 0.30, 0.55, 0.40, 0.60])
    source = levels.view(n, 1, 1, 1).repeat(1, h, w, 3)  # a restored version that flickers
    reference = torch.full((n, h, w, 3), 0.5)  # a steady original: every neighbour matches, so every weight is 1
    out = stabilize(source, reference, zero_raft, radius=2, device="cpu")
    expected = torch.stack([levels[max(0, t - 2) : t + 3].mean() for t in range(n)])  # frames t-2 .. t+2
    # the frames pass through half precision, which moves these levels by 2.5e-4 at most
    assert torch.allclose(out, expected.view(n, 1, 1, 1).expand_as(out), atol=1e-3)


def test_a_pan_is_aligned_before_averaging() -> None:
    """Check that the neighbours of a pan are moved into place before they are averaged, so its noise drops too."""
    # 7 frames of a pan, 4 pixels to the right per frame; RAFT runs at half size, 128x160, which needs no padding
    n, h, w, v = 7, 256, 320, 4
    g = torch.Generator().manual_seed(0)
    coarse = torch.rand(1, 3, h // 8, (w + v * (n - 1)) // 8, generator=g)
    pic = 0.2 + 0.6 * F.interpolate(coarse, scale_factor=8.0, mode="bilinear")[0].permute(1, 2, 0)  # smooth, wide
    clean = torch.stack([pic[:, v * (n - 1 - t) : v * (n - 1 - t) + w] for t in range(n)])
    noisy = clean + 0.03 * torch.randn(clean.shape, generator=g)
    out = stabilize(noisy, clean, ShiftRaft(), radius=2, sigma=3.0, device="cpu")
    inner = (slice(None), slice(16, -16), slice(16, -16))  # far enough from the edges that every neighbour covers it
    # Averaging 3 to 5 aligned frames takes the noise to 0.50 of the input's; it stays at 1 if the neighbours are left
    # out, as they are when they are not moved into place (they do not match the frame).
    assert (out - clean)[inner].std() < 0.6 * (noisy - clean)[inner].std()


def test_motion_is_read_from_the_reference() -> None:
    """Check that RAFT is given the reference's frames (a flat 0.25 grey, -0.5 in RAFT's -1..1), not the source's."""
    _, noisy = noisy_static(n=3)
    raft = ZeroFlowRaft()
    seen: list[torch.Tensor] = []

    def recording_raft(a: torch.Tensor, b: torch.Tensor, num_flow_updates: int = 12) -> list[torch.Tensor]:
        """Record both images, then answer like the zero-motion stand-in."""
        seen.extend([a, b])
        return raft(a, b, num_flow_updates)

    stabilize(noisy, torch.full_like(noisy, 0.25), recording_raft, radius=1, device="cpu")
    images = torch.cat(seen)
    # a flat 0.25 stays exactly 0.25 through half precision, resizing and padding; the source's pixels vary
    assert (images.min().item(), images.max().item()) == pytest.approx((-0.5, -0.5), abs=1e-3)


def test_mismatch_falls_back_to_the_frame_itself(zero_raft: ZeroFlowRaft) -> None:
    """Check that content the neighbours do not match is kept from the frame itself, without ghosting."""
    # A bright square that jumps to a new place every frame: with zero flow the neighbours do not match there,
    # so the square must not be smeared into the other frames (no ghosting).
    n, h, w = 5, 48, 64
    frames = torch.full((n, h, w, 3), 0.2)
    for t in range(n):
        frames[t, 10:20, 5 + 10 * t : 15 + 10 * t] = 0.9
    out = stabilize(frames, frames, zero_raft, radius=2, sigma=3.0, device="cpu")
    assert torch.allclose(out, frames, atol=2e-3)


def test_mask_zero_keeps_the_source(zero_raft: ZeroFlowRaft) -> None:
    """Check that a zero mask passes the source through."""
    _, noisy = noisy_static(n=5)
    mask = torch.zeros(5, noisy.shape[1], noisy.shape[2])
    out = stabilize(noisy, noisy, zero_raft, radius=2, sigma=10.0, mask=mask, device="cpu")
    assert torch.allclose(out, noisy, atol=1e-3)  # frames pass through half precision on the way


@pytest.mark.parametrize("shared", [False, True], ids=["two-streams", "one-stream"])
def test_frames_are_requested_in_order_once(zero_raft: ZeroFlowRaft, shared: bool) -> None:
    """Check that each decoder is read once in order, also when the source is its own reference."""
    _, noisy = noisy_static(n=7)

    class Stream:
        """Frames that record which ones were read."""

        shape = noisy.shape

        def __init__(self) -> None:
            self.seen: list[int] = []

        def __getitem__(self, i: int) -> torch.Tensor:
            self.seen.append(i)
            return noisy[i]

    s = Stream()
    r = s if shared else Stream()
    list(stabilize_iter(s, r, zero_raft, radius=3, device="cpu"))
    assert s.seen == list(range(7))
    assert r.seen == list(range(7))


def test_reference_must_match_source(zero_raft: ZeroFlowRaft) -> None:
    """Check that a reference of another length is refused."""
    _, noisy = noisy_static(n=4)
    with pytest.raises(ValueError, match="must match"):
        list(stabilize_iter(noisy, noisy[:3], zero_raft, device="cpu"))


@pytest.mark.parametrize("flow_scale", [0.0, -0.5, 1.01, float("nan")])
def test_a_flow_scale_out_of_range_is_refused(zero_raft: ZeroFlowRaft, flow_scale: float) -> None:
    """Check that RAFT does not run at no size, a negative size, above the frame size or at NaN."""
    _, noisy = noisy_static(n=3)
    with pytest.raises(ValueError, match="flow_scale must be more than 0 and at most 1"):
        stabilize(noisy, noisy, zero_raft, flow_scale=flow_scale, device="cpu")
    assert zero_raft.calls == 0


def test_warp_with_zero_flow_is_identity() -> None:
    """Check that warping with zero flow returns the image."""
    img = torch.rand(1, 3, 16, 24)
    assert torch.allclose(warp(img, torch.zeros(1, 2, 16, 24)), img, atol=1e-5)


def test_warp_shifts_by_whole_pixels() -> None:
    """Check that a flow of two pixels samples two pixels to the right, and the edge pixel beyond the frame."""
    img = torch.rand(1, 1, 16, 24, generator=torch.Generator().manual_seed(0))
    flow = torch.zeros(1, 2, 16, 24)
    flow[0, 0] = 2.0  # sample two pixels to the right
    out = warp(img, flow)
    assert torch.allclose(out[..., :, :-2], img[..., :, 2:], atol=1e-5)
    # the last two columns sample beyond the frame: they repeat its edge instead of reading black
    assert torch.allclose(out[..., -2:], img[..., -1:].expand(-1, -1, -1, 2), atol=1e-5)


def test_blur_keeps_a_flat_image_and_luma_weights_sum_to_one() -> None:
    """Check that the blur keeps a flat image flat and that luma maps white to one."""
    flat = torch.full((1, 1, 20, 20), 0.4)
    assert torch.allclose(blur(flat, 1.5), flat, atol=1e-6)
    assert torch.allclose(luma(torch.ones(1, 3, 2, 2)), torch.ones(1, 1, 2, 2), atol=1e-6)


def test_blur_spreads_a_point_with_the_given_standard_deviation() -> None:
    """Check that blurring a point keeps its total and spreads it with the given standard deviation along each axis."""
    point = torch.zeros(1, 1, 41, 41, dtype=torch.float64)
    point[..., 20, 20] = 1.0
    out = blur(point, 2.0)[0, 0]
    x = torch.arange(41, dtype=torch.float64) - 20  # distance from the point
    assert out.sum().item() == pytest.approx(1.0)
    # the variance along each axis is s^2 = 4, a little less (3.95) because the kernel stops at 3 s
    assert (out.sum(0) * x**2).sum().item() == pytest.approx(4.0, rel=0.05)
    assert (out.sum(1) * x**2).sum().item() == pytest.approx(4.0, rel=0.05)


def test_luma_weights_red_green_and_blue_as_rec709() -> None:
    """Check that pure red, green and blue get the Rec.709 luma weights."""
    primaries = torch.eye(3).view(3, 3, 1, 1)  # a batch of one red, one green and one blue pixel
    assert torch.allclose(luma(primaries).flatten(), torch.tensor([0.2126, 0.7152, 0.0722]))


def test_small_frames_are_padded_to_the_size_raft_needs() -> None:
    """Check that RAFT gets at least 128 pixels per side, in -1..1, and that the flow comes back at the frame size."""
    raft = ZeroFlowRaft()
    shapes: list[tuple[int, ...]] = []
    ranges: list[tuple[tuple[float, float], ...]] = []

    def recording_raft(a: torch.Tensor, b: torch.Tensor, num_flow_updates: int = 12) -> list[torch.Tensor]:
        """Record the input size and each image's value range, then answer like the zero-motion stand-in."""
        shapes.append(tuple(a.shape))
        ranges.append(tuple((x.min().item(), x.max().item()) for x in (a, b)))
        return raft(a, b, num_flow_updates)

    half = torch.zeros(1, 3, 40, 100)
    half[..., 50:] = 1.0  # black on the left, white on the right
    frames = {0: half, 1: half.flip(-1)}  # and the other way round
    flows = FlowCache(recording_raft, lambda i: frames[i], 80, 200)
    assert flows(0, 1).shape == (1, 2, 80, 200)
    assert shapes == [(1, 3, 128, 128)]
    assert ranges == [((-1.0, 1.0), (-1.0, 1.0))]  # black and white in both, as torchvision's RAFT expects them


@needs_ffmpeg
@pytest.mark.parametrize(
    ("fps", "sound", "limit", "heard"),
    [
        ("25/1", 0.2, 12, 0.2),
        ("25/1", 0.8, 12, 0.48),
        ("25/1", 0.8, 0, 0.8),
        ("25/1", 0.8, 16, 0.64),  # all of the frames
        ("60000/1001", 0.8, 12, 12 * 1001 / 60000),
    ],
)
def test_frame_limit_cuts_only_longer_audio(  # noqa: PLR0913 (one argument for each column)
    tmp_path: Path, zero_raft: ZeroFlowRaft, fps: str, sound: float, limit: int, heard: float
) -> None:
    """Keep all requested frames with short audio and cut longer audio only on a frame-limited run.

    At 25 fps the first 12 frames last 0.48 seconds. Copying AAC can round the cut to a whole audio packet.

    """
    src, ref = tmp_path / "src.mov", tmp_path / "ref.mov"
    _, frames = noisy_static(n=16)
    write_prores(frames, src, fps)
    tone = ["-f", "lavfi", "-i", f"sine=sample_rate=48000:duration={sound}"]
    subprocess.run(["ffmpeg", "-v", "error", "-i", src, *tone, "-c:v", "copy", "-c:a", "aac", ref], check=True)
    out = stabilize_video(
        src,
        ref,
        tmp_path / "out.mp4",
        max_frames=limit,
        radius=1,
        device="cpu",
        raft=zero_raft,
        encoder=X265_MAIN10,
        torch_threads=torch.get_num_threads(),
    )
    assert count_frames(out) == (limit or len(frames))
    [audio] = ffprobe_streams(out, "codec_name,duration", select="a")
    assert audio["codec_name"] == "aac"
    assert float(audio["duration"]) == pytest.approx(heard, abs=1024 / 48000)


@needs_ffmpeg
@pytest.mark.parametrize("late", ["picture", "sound"])
@pytest.mark.parametrize("suffix", [".mp4", ".ts"])
@pytest.mark.parametrize("limit", [0, 12])
def test_the_sound_stays_in_step_where_refs_picture_and_sound_start_apart(
    tmp_path: Path, zero_raft: ZeroFlowRaft, suffix: str, late: str, limit: int
) -> None:
    """Check that the sound is as far from the picture in OUT as in REF, whichever of them starts 0.4 seconds later."""
    src, ref = tmp_path / "src.mov", tmp_path / f"ref{suffix}"
    _, frames = noisy_static(n=16)
    write_prores(frames, src, "25/1")
    tone = ["-f", "lavfi", "-i", "sine=sample_rate=48000:duration=2"]
    delay = ["-itsoffset", "0.4"]
    inputs = [*delay, "-i", src, *tone] if late == "picture" else ["-i", src, *delay, *tone]
    encode = ["-fps_mode", "passthrough", "-c:v", "libx264", "-c:a", "aac"]  # no frames repeated for the late start
    subprocess.run(["ffmpeg", "-v", "error", *inputs, *encode, ref], check=True)
    out = stabilize_video(
        src,
        ref,
        tmp_path / "out.mp4",
        max_frames=limit,
        radius=1,
        device="cpu",
        raft=zero_raft,
        encoder=X265_MAIN10,
        torch_threads=torch.get_num_threads(),
    )

    def sound(path: Path) -> list[float]:
        """Return when each packet of the sound starts, in seconds after the picture does."""
        args = ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "packet=pts_time", "-of", "json"]
        packets = json.loads(subprocess.run([*args, path], capture_output=True, check=True).stdout)["packets"]
        [video] = ffprobe_streams(path, "start_time", select="v")
        return [float(p["pts_time"]) - float(video["start_time"]) for p in packets]

    kept = [t for t in sound(ref) if t < (limit or math.inf) / 25]
    assert sound(out)[-1] == pytest.approx(kept[-1], abs=0.002)


@needs_ffmpeg
@pytest.mark.parametrize("name", ["cut.mkv", "cut.ts", "recording.ts"])
def test_the_sound_stays_in_step_where_refs_first_frames_cannot_be_decoded(
    tmp_path: Path, zero_raft: ZeroFlowRaft, name: str
) -> None:
    """Check a cut and a recording that begin with frames that need the part before them: a beep stays at its flash.

    The sound starts at the beginning all the same, before the first frame that ffmpeg gives. It may be off by a packet
    (1024 samples, 21 ms) after a cut, which is less than a frame.

    """
    full, ref, src = tmp_path / f"full{Path(name).suffix}", tmp_path / name, tmp_path / "src.mov"
    white = "drawbox=t=fill:color=white:enable='between(n,60,62)'"
    picture = ["-f", "lavfi", "-i", f"color=black:size=128x96:rate=25:duration=3,noise=alls=3,{white}"]
    beep = ["-f", "lavfi", "-i", "aevalsrc=0.5*sin(2*PI*880*t)*gte(t\\,2.4):sample_rate=48000:duration=3"]
    hevc = ["-c:v", "libx265", "-x265-params", "log-level=error:keyint=25:min-keyint=25:scenecut=0"]
    h264 = ["-c:v", "libx264", "-g", "25", "-sc_threshold", "0"]
    encode = [*(h264 if name == "recording.ts" else hevc), "-c:a", "aac"]
    subprocess.run(["ffmpeg", "-v", "error", *picture, *beep, *encode, str(full)], check=True)
    if name == "recording.ts":
        packets = full.read_bytes()
        ref.write_bytes(packets[len(packets) // 188 // 6 * 188 :])  # from a sixth of it on, in whole packets
    else:
        subprocess.run(["ffmpeg", "-v", "error", "-ss", "1.2", "-i", str(full), "-c", "copy", str(ref)], check=True)
    info = probe(ref)
    assert info.frames < count_frames(ref)
    write_prores(read_frames(ref, 0, info.frames, 128, 96), src, "25/1")
    out = stabilize_video(
        src,
        ref,
        tmp_path / "out.mp4",
        radius=1,
        device="cpu",
        raft=zero_raft,
        encoder=X265_MAIN10,
        torch_threads=torch.get_num_threads(),
    )
    flash = int((read_frames(out, 0, info.frames, 128, 96).mean(dim=(1, 2, 3)) > 0.5).nonzero()[0]) / 25
    assert flash > 0
    assert tone_starts(out) == [pytest.approx(flash, abs=0.03)]


@needs_ffmpeg
def test_a_sound_that_starts_late_in_a_transport_stream_is_copied(tmp_path: Path, zero_raft: ZeroFlowRaft) -> None:
    """Check a sound that starts after 6 megabytes of picture: by itself ffmpeg looks for its form in the first 5."""
    ref = tmp_path / "ref.ts"
    picture = ["-f", "lavfi", "-i", "color=gray:size=320x192:rate=10:duration=7,noise=alls=100:allf=t"]
    tone = ["-itsoffset", "6", "-f", "lavfi", "-i", "sine=sample_rate=48000:duration=1"]
    encode = ["-c:v", "libx264", "-preset", "ultrafast", "-qp", "0", "-c:a", "aac"]
    subprocess.run(["ffmpeg", "-v", "error", *picture, *tone, *encode, str(ref)], check=True)
    assert ref.stat().st_size > 6_000_000
    out = stabilize_video(
        ref,
        ref,
        tmp_path / "out.mp4",
        radius=1,
        device="cpu",
        raft=zero_raft,
        encoder=X265_MAIN10,
        torch_threads=torch.get_num_threads(),
    )
    assert count_frames(out) == 70
    [sound] = ffprobe_streams(out, "start_time,duration", select="a")
    assert float(sound["start_time"]) == pytest.approx(6, abs=0.03)
    assert float(sound["duration"]) == pytest.approx(1, abs=0.05)


@needs_ffmpeg
@pytest.mark.parametrize(
    ("late", "codec"), [("sound", "aac"), ("sound", "libopus"), ("picture", "aac"), ("slides", "aac")]
)
def test_a_transport_stream_whose_sound_or_picture_comes_much_later_keeps_its_sound_in_step(
    tmp_path: Path, zero_raft: ZeroFlowRaft, late: str, codec: str
) -> None:
    """Check 12 seconds between the start of the two, and slides that the file holds after 4 minutes of their sound.

    ffmpeg takes a step of more than 10 seconds in the times of such a file for a jump. ffprobe finds no form of a sound
    that late, and of an Opus track, whose form is known without its sound, it says that it starts with the file.

    """
    ref = tmp_path / "ref.ts"
    rate, seconds = ("1/10", 240) if late == "slides" else ("10", 14)
    picture = ["-f", "lavfi", "-i", f"testsrc2=size=64x48:rate={rate}:duration={seconds}"]
    tone = ["-f", "lavfi", "-i", f"sine=sample_rate=48000:duration={seconds}"]
    delay = ["-itsoffset", "12"]
    inputs = {"sound": [*picture, *delay, *tone], "picture": [*delay, *picture, *tone], "slides": [*picture, *tone]}
    encode = ["-c:v", "libx264", "-c:a", codec]
    subprocess.run(["ffmpeg", "-v", "error", *inputs[late], *encode, str(ref)], check=True)
    out = stabilize_video(
        ref,
        ref,
        tmp_path / "out.mp4",
        radius=1,
        device="cpu",
        raft=zero_raft,
        encoder=X265_MAIN10,
        torch_threads=torch.get_num_threads(),
    )
    [sound] = ffprobe_streams(out, "start_time,duration", select="a")
    start, end = {"sound": (12, 26), "picture": (0, 2), "slides": (0, 240)}[late]
    assert float(sound["start_time"]) == pytest.approx(start, abs=0.05)
    assert float(sound["duration"]) == pytest.approx(end - start, abs=0.1)


@needs_ffmpeg
@pytest.mark.parametrize("codec", ["aac", "ac3", "mp2"])
def test_the_sounds_of_two_recordings_stay_with_their_pictures(
    tmp_path: Path, zero_raft: ZeroFlowRaft, codec: str
) -> None:
    """Check two short recordings joined in one transport stream, whose packets are mixed where they meet.

    If ffmpeg used REF's picture as well as its sound, it would take the end of the first AC-3 or MP2 sound, which comes
    after the start of the second picture, for a jump back, and the second sound would be 4 seconds late.

    """
    ref = tmp_path / "ref.ts"
    two_recordings(ref, codec)
    out = stabilize_video(
        ref,
        ref,
        tmp_path / "out.mp4",
        radius=1,
        device="cpu",
        raft=zero_raft,
        encoder=X265_MAIN10,
        torch_threads=torch.get_num_threads(),
    )
    assert tone_starts(out) == [pytest.approx(1, abs=0.05), pytest.approx(5, abs=0.1)]


@needs_ffmpeg
@pytest.mark.parametrize("codec", ["aac", "ac3"])
def test_a_sound_that_only_the_second_of_two_recordings_has_starts_with_it(
    tmp_path: Path, zero_raft: ZeroFlowRaft, codec: str
) -> None:
    """Check two recordings joined in one transport stream, the first of them silent, each with times from 0 on.

    ffprobe lists the first packet of the second recording's sound before the last one of the first one's picture.

    """
    ref = tmp_path / "ref.ts"
    with ref.open("wb") as joined:
        for name, silent in (("first.ts", True), ("second.ts", False)):
            picture = ["-f", "lavfi", "-i", "testsrc2=size=64x48:rate=10:duration=4"]
            tone = [] if silent else ["-f", "lavfi", "-i", "sine=sample_rate=48000:duration=4", "-c:a", codec]
            encode = ["-c:v", "libx264", "-bf", "0", "-pes_payload_size", "0"]
            part = tmp_path / name
            subprocess.run(["ffmpeg", "-v", "error", *picture, *tone, *encode, str(part)], check=True)
            joined.write(part.read_bytes())
    out = stabilize_video(
        ref,
        ref,
        tmp_path / "out.mp4",
        radius=1,
        device="cpu",
        raft=zero_raft,
        encoder=X265_MAIN10,
        torch_threads=torch.get_num_threads(),
    )
    assert count_frames(out) == 80
    [sound] = ffprobe_streams(out, "start_time,duration", select="a")
    assert float(sound["start_time"]) == pytest.approx(4, abs=0.05)
    assert float(sound["duration"]) == pytest.approx(4, abs=0.05)


@needs_ffmpeg
def test_a_second_track_that_starts_much_later_keeps_its_place(tmp_path: Path, zero_raft: ZeroFlowRaft) -> None:
    """Check a transport stream with one sound from the start and another one 12 seconds later."""
    ref = tmp_path / "ref.ts"
    picture = ["-f", "lavfi", "-i", "testsrc2=size=64x48:rate=5:duration=14"]
    tones = ["-f", "lavfi", "-i", "sine=sample_rate=48000:duration=14"]
    tones += ["-itsoffset", "12", "-f", "lavfi", "-i", "sine=sample_rate=48000:duration=2"]
    encode = ["-map", "0", "-map", "1", "-map", "2", "-c:v", "libx264", "-c:a", "aac"]
    subprocess.run(["ffmpeg", "-v", "error", *picture, *tones, *encode, str(ref)], check=True)
    out = stabilize_video(
        ref,
        ref,
        tmp_path / "out.mp4",
        radius=1,
        device="cpu",
        raft=zero_raft,
        encoder=X265_MAIN10,
        torch_threads=torch.get_num_threads(),
    )
    starts = [float(sound["start_time"]) for sound in ffprobe_streams(out, "start_time", select="a")]
    assert starts == [pytest.approx(0, abs=0.05), pytest.approx(12, abs=0.05)]


@pytest.mark.parametrize(("starts", "empty"), [((5, 0, 30), False), ((5, 60, 90), True)])
def test_a_track_that_only_a_later_recording_has_does_not_move_or_stop_the_sound(
    tmp_path: Path, zero_raft: ZeroFlowRaft, starts: tuple[int, int, int], empty: bool
) -> None:
    """Check three recordings joined in one transport stream, the second of which has another audio track.

    ffmpeg finds that track only if it reads on beyond the first recording, of 6 megabytes. Its sound would start the
    file earlier, and without any sound it could not be copied.

    """
    ref = tmp_path / "ref.ts"
    with ref.open("wb") as joined:
        for start, seconds, tracks in zip(starts, (7, 1, 2), (1, 2, 1), strict=True):
            part = tmp_path / f"{start}.ts"
            picture = ["-f", "lavfi", "-i", f"color=gray:size=320x192:rate=10:duration={seconds},noise=alls=100:allf=t"]
            tone = ["-f", "lavfi", "-i", f"sine=sample_rate=48000:duration={seconds}"]
            encode = ["-map", "0", *["-map", "1"] * tracks, "-c:v", "libx264", "-preset", "ultrafast", "-qp", "0"]
            sound = ["-c:a", "aac", *(["-bsf:a:1", "noise=drop=1"] if empty and tracks > 1 else [])]
            shift = ["-output_ts_offset", str(start), str(part)]
            subprocess.run(["ffmpeg", "-v", "error", *picture, *tone, *encode, *sound, *shift], check=True)
            joined.write(part.read_bytes())
    out = stabilize_video(
        ref,
        ref,
        tmp_path / "out.mp4",
        radius=1,
        device="cpu",
        raft=zero_raft,
        encoder=X265_MAIN10,
        torch_threads=torch.get_num_threads(),
    )
    assert count_frames(out) == 100
    [sound] = ffprobe_streams(out, "start_time", select="a")
    assert float(sound["start_time"]) == pytest.approx(0, abs=0.05)


@pytest.fixture
def clip_here(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Write an 8-frame 64x48 ProRes clip, clip.mov, into ``tmp_path``, and make that the current folder.

    Returns:
        The clip's name in the current folder.

    """
    monkeypatch.chdir(tmp_path)
    _, noisy = noisy_static(n=8)
    write_prores(noisy, tmp_path / "clip.mov", "60000/1001")
    return Path("clip.mov")


def _run(src: str | Path, ref: str | Path, out: str, messages: list[str], raft: ZeroFlowRaft | None = None) -> Path:
    """Run :func:`stabilize_video` on the CPU with the zero-motion stand-in: radius 1, segments of 4 frames, libx265.

    Its progress messages go into ``messages``.

    """
    return stabilize_video(
        src,
        ref,
        out,
        radius=1,
        segment=4,
        device="cpu",
        raft=raft if raft is not None else ZeroFlowRaft(),
        encoder=X265_MAIN10,
        log=messages.append,
        torch_threads=torch.get_num_threads(),  # keep this process's setting for the tests that follow
    )


def _entries(folder: Path) -> dict[str, object]:
    """Return every entry under ``folder``, by its path there: a link's target, a file's bytes, or "folder"."""
    return {
        str(p.relative_to(folder)): os.readlink(p) if p.is_symlink() else p.read_bytes() if p.is_file() else "folder"
        for p in sorted(folder.rglob("*"))
    }


def _make(entries: dict[str, str]) -> None:
    """Make each entry, by its path in the current folder: "clip" copies clip.mov, "-> NAME" is a link to NAME.

    "=> NAME" is a hard link to NAME, by its path in the current folder. Any other value is written as the file's
    text. Missing folders on the way are made.

    """
    for name, what in entries.items():
        path = Path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        if what == "clip":
            shutil.copy("clip.mov", path)
        elif what.startswith("-> "):
            path.symlink_to(what.removeprefix("-> "))
        elif what.startswith("=> "):
            path.hardlink_to(what.removeprefix("=> "))
        else:
            path.write_text(what)


def _frames(path: str | Path) -> np.ndarray:
    """Return the 8 frames of a 64x48 video."""
    return read_frames(path, 0, 8, 64, 48).numpy()


@needs_ffmpeg
@pytest.mark.parametrize("resumed", [False, True], ids=["fresh", "resumed"])
def test_a_run_leaves_every_other_entry_of_its_segments_folder_as_it_is(clip_here: Path, resumed: bool) -> None:
    """Check that a run deletes only its own files in its segments folder, and keeps the folder then and says so.

    The folder holds a file of another name, a sub-folder with a file in it, and a link to a file outside. The resumed
    run, stopped after its first segment, also finds a partial segment and an old join list there. OUT is the output
    of a run that met none of them. A run that took the whole folder for its own would delete the file and the link,
    and then stop at the sub-folder, which unlink does not delete.

    """
    _run(clip_here, clip_here, "plain.mp4", [])
    _make({"o.segments/notes.txt": "notes", "o.segments/sub/notes.txt": "more notes", "elsewhere.txt": "elsewhere"})
    _make({"o.segments/link.txt": "-> ../elsewhere.txt"})
    seg_dir = Path("o.segments")
    others = _entries(seg_dir)
    messages: list[str] = []
    if resumed:
        with pytest.raises(RuntimeError, match="simulated crash"):
            _run(clip_here, clip_here, "o.mp4", messages, ZeroFlowRaft(fail_after=6))
        assert sorted(p.name for p in seg_dir.glob("*.mp4")) == ["000000-000004.mp4"]
        _make({"o.segments/000004-000008.partial.mp4": "cut off", "o.segments/concat.txt": "file 'x.mp4'\n"})
    _run(clip_here, clip_here, "o.mp4", messages)
    assert _entries(seg_dir) == others
    assert ("  resuming at frame 4 (1 segments already done)" in messages) == resumed
    assert [m for m in messages if "stays" in m] == ["  o.segments stays: it holds other files than the run's"]
    assert np.array_equal(_frames("o.mp4"), _frames("plain.mp4"))


@needs_ffmpeg
def test_segment_chain_deletes_only_the_runs_own_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that the chain's check deletes the run's other files in the folder, and leaves every other entry.

    The run's other files are segments that are not part of the chain (here one after a gap), partial segments,
    numbered as the segment writer numbers them, also past frame 999999, and an old join list. Its settings stay, and
    so do the entries of other names, a sub-folder with what it holds, and a link. Names the writer never gives stay
    too: numbers in other digits than 0 to 9, a number of seven digits with a leading zero, and a name that ends in a
    newline. A check that took every entry for the run's would delete all but the chain and the settings, and stop at
    the sub-folder; one that took digits of any script, any number of leading zeros, or a name with a newline at its
    end would delete those.

    """
    monkeypatch.chdir(tmp_path)
    _, noisy = noisy_static(n=4)
    seg_dir = Path("out.segments")
    seg_dir.mkdir()
    with SegmentWriter(seg_dir, 64, 48, "60000/1001", 8, 4, encoder=X265_MAIN10, log=lambda m: None) as w:
        for t in range(4):
            w.write(t, noisy[t])
    others = ["notes.txt", "segment.mp4", "000004-000008.mov", "4-8.mp4", "sub/000004-000008.mp4"]
    others += [
        "\u0660" * 5 + "\u0664-" + "\u0660" * 5 + "\u0668.partial.mp4",  # Arabic-Indic digits
        "\uff10" * 5 + "\uff14-" + "\uff10" * 5 + "\uff18.partial.mp4",  # fullwidth digits
        "0000004-000008.partial.mp4",
        "000004-000008.partial.mp4\n",
        "concat.txt\n",
    ]
    _make({"out.segments/settings.json": "{}", **{f"out.segments/{name}": "another name" for name in others}})
    _make({"out.segments/link.txt": "-> notes.txt"})
    kept = _entries(seg_dir)
    own = [
        "000004-000008.partial.mp4",
        "000005-000008.mp4",
        "999996-1000000.partial.mp4",
        "1000000-1000004.partial.mp4",
        "concat.txt",
    ]
    _make({f"out.segments/{name}": "the run's own" for name in own})
    assert segment_chain(seg_dir, 8) == ([seg_dir / "000000-000004.mp4"], 4)
    assert _entries(seg_dir) == kept


def test_segment_chain_goes_on_past_frame_999999(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that the chain takes the segments past frame 999999, which the segment writer names with seven digits.

    The writer pads a frame number to six digits and writes a larger one in full. A chain that took only names of six
    digits would stop before the first segment that reaches frame 1000000: the run would end in "segments reach frame
    999600, expected 10000200", and every rerun would encode the same frames again and end the same way. From frame
    10000000 on, the number has eight digits. A number of seven digits with a leading zero, which the writer never
    gives, makes no segment, and the file stays.

    """
    monkeypatch.chdir(tmp_path)
    names = ["000000-999600.mp4", "999600-1000200.mp4", "1000200-9999600.mp4", "9999600-10000200.mp4"]
    _make({f"out.segments/{name}": "a segment" for name in [*names, "0999600-1000200.mp4"]})

    def frames_in_the_name(path: Path) -> int:
        """Return the frame count that a segment's name gives, which a segment with all its frames holds."""
        first, end = path.stem.split("-")
        return int(end) - int(first)

    monkeypatch.setattr(stabilize_video_module, "count_frames", frames_in_the_name)
    seg_dir = Path("out.segments")
    assert segment_chain(seg_dir, 10000200) == ([seg_dir / name for name in names], 10000200)
    assert sorted(os.listdir(seg_dir)) == sorted([*names, "0999600-1000200.mp4"])


@pytest.mark.parametrize(
    "name",
    [
        "000000-000600.mp4\n",
        "000000-000600.mp4.bak",
        "\u0660" * 6 + "-" + "\u0660" * 3 + "\u0666\u0660\u0660.mp4",  # Arabic-Indic digits
        "\uff10" * 6 + "-" + "\uff10" * 3 + "\uff16\uff10\uff10.mp4",  # fullwidth digits
        "0000000-0000600.mp4",
    ],
    ids=["newline", "more-after-mp4", "arabic-indic", "fullwidth", "leading-zeros"],
)
def test_a_name_the_writer_never_gives_makes_no_segment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """Check that a file whose name the segment writer never gives is not taken for a segment, and stays.

    Its name reads as frames 0 to 600, and every file counts as 600 frames here, so a chain that took it would join
    that file into OUT; with a newline at the end of the name, the join list would hold the newline too, and ffmpeg
    would refuse the list at the end of every run. The check of the settings does not take it for a segment either:
    a run with other settings goes on.

    """
    monkeypatch.chdir(tmp_path)
    _make({f"out.segments/{name}": "another file", "out.segments/settings.json": '{"radius": 1}'})
    monkeypatch.setattr(stabilize_video_module, "count_frames", lambda path: 600)
    seg_dir = Path("out.segments")
    stabilize_video_module._record_settings(seg_dir, {"radius": 2})
    assert segment_chain(seg_dir, 600) == ([], 0)
    assert sorted(os.listdir(seg_dir)) == sorted([name, "settings.json"])


@needs_ffmpeg
def test_names_in_another_case_are_the_runs_own_where_the_disk_ignores_case(clip_here: Path) -> None:
    """Check that a name that differs from one of the run's only in case is the run's where the disk ignores case.

    The segments folder holds 000000-000004.MP4, CONCAT.TXT and Settings.json. On a disk that ignores case, the run
    opens them under its own names, so it deletes them as its own and removes the folder; elsewhere they are other
    files, which stay with the folder. OUT is right either way. A run that went by spelling alone on a disk that
    ignores case would write its first segment into 000000-000004.MP4, miss it in the chain and fail after every
    frame, and would leave its join list and settings behind in CONCAT.TXT and Settings.json.

    """
    ignores_case = Path("CLIP.MOV").exists()
    _make({f"o.segments/{name}": "another name" for name in ("000000-000004.MP4", "CONCAT.TXT", "Settings.json")})
    others = _entries(Path("o.segments"))
    messages: list[str] = []
    _run(clip_here, clip_here, "o.mp4", messages)
    if ignores_case:
        assert sorted(os.listdir()) == ["clip.mov", "o.mp4"]
        assert not any("stays" in m for m in messages)
    else:
        assert _entries(Path("o.segments")) == others
        assert "  o.segments stays: it holds other files than the run's" in messages
    assert np.array_equal(_frames("o.mp4"), _frames(_run(clip_here, clip_here, "plain.mp4", [])))


@needs_ffmpeg
@pytest.mark.parametrize("folder", ["absent", "empty"])
def test_a_run_removes_its_segments_folder_when_nothing_else_is_in_it(clip_here: Path, folder: str) -> None:
    """Check that a run removes its segments folder at the end when only its own files were in it, and says nothing."""
    if folder == "empty":
        Path("o.segments").mkdir()
    messages: list[str] = []
    _run(clip_here, clip_here, "o.mp4", messages)
    assert sorted(os.listdir()) == ["clip.mov", "o.mp4"]
    assert not any("stays" in m for m in messages)
    assert count_frames("o.mp4") == 8


@needs_ffmpeg
def test_a_run_whose_segments_folder_is_a_link_keeps_the_link(clip_here: Path) -> None:
    """Check that a segments folder that is a link to a folder is used, and that the link and the folder stay.

    The run did not make the link. It deletes its own files in the folder the link names, and says that the link
    stays. A run that removed the folder with shutil.rmtree would end in OSError after OUT is written: it does not
    take a link.

    """
    Path("elsewhere").mkdir()
    Path("o.segments").symlink_to("elsewhere", target_is_directory=True)
    messages: list[str] = []
    _run(clip_here, clip_here, "o.mp4", messages)
    assert os.readlink("o.segments") == "elsewhere"
    assert list(Path("elsewhere").iterdir()) == []
    assert [m for m in messages if "stays" in m] == ["  o.segments stays: it is a link, which the run did not make"]
    assert count_frames("o.mp4") == 8


def _in_folder_error(name: str, path: str, entry: str = "o.segments/in.mp4") -> str:
    """Return the error for ``name`` (SRC or REF) at ``path``, which is ``entry`` in o.segments, the folder of o.mp4."""
    return (
        f"{name} {path} is {entry}, one of the files in o.segments, where the run keeps the segments of OUT o.mp4: "
        "move it out of that folder, or choose another OUT"
    )


def _partial_error(name: str, path: str) -> str:
    """Return the error for ``name`` (SRC or REF) at ``path``, which is o.partial.mp4, the partial o.mp4."""
    return (
        f"{name} {path} is o.partial.mp4, the file the run writes OUT o.mp4 to until it is complete: rename it, or "
        "choose another OUT"
    )


_NOT_A_FOLDER = (
    "o.segments is not a folder, and the run keeps the segments of OUT o.mp4 there: move it, or choose another OUT"
)
_INSIDE = {"o.segments/in.mp4": "clip"}  # an input in the segments folder
_LINKED_INTO = {**_INSIDE, "in.mp4": "-> o.segments/in.mp4"}  # and a link to it outside the folder
_PARTIAL = {"o.partial.mp4": "clip"}  # an input with the name of the partial OUT

# Cases of working files made, SRC, REF and the error: SRC and REF in the segments folder or as the partial OUT, each
# under several spellings, SRC with a hard link in the folder or a link there that has one of the run's names, and the
# segments folder's name taken by a file or a link that is not a folder.
_WORKING_FILE_CASES = [
    pytest.param(
        _INSIDE, "o.segments/in.mp4", "clip.mov", _in_folder_error("SRC", "o.segments/in.mp4"), id="src-inside"
    ),
    pytest.param(
        _INSIDE, "./o.segments/in.mp4", "clip.mov", _in_folder_error("SRC", "./o.segments/in.mp4"), id="src-dot"
    ),
    pytest.param(
        _INSIDE, "file:o.segments/in.mp4", "clip.mov", _in_folder_error("SRC", "file:o.segments/in.mp4"), id="src-file"
    ),
    pytest.param(_LINKED_INTO, "in.mp4", "clip.mov", _in_folder_error("SRC", "in.mp4"), id="src-linked-into"),
    pytest.param(
        _INSIDE, "clip.mov", "o.segments/in.mp4", _in_folder_error("REF", "o.segments/in.mp4"), id="ref-inside"
    ),
    pytest.param(
        _INSIDE, "clip.mov", "./o.segments/in.mp4", _in_folder_error("REF", "./o.segments/in.mp4"), id="ref-dot"
    ),
    pytest.param(
        _INSIDE, "clip.mov", "file:o.segments/in.mp4", _in_folder_error("REF", "file:o.segments/in.mp4"), id="ref-file"
    ),
    pytest.param(_LINKED_INTO, "clip.mov", "in.mp4", _in_folder_error("REF", "in.mp4"), id="ref-linked-into"),
    pytest.param(
        {"o.segments/notes.mp4": "=> clip.mov"},
        "clip.mov",
        "clip.mov",
        _in_folder_error("SRC", "clip.mov", "o.segments/notes.mp4"),
        id="hard-linked-from",
    ),
    pytest.param(
        {"o.segments/settings.json.partial": "-> ../clip.mov"},
        "clip.mov",
        "clip.mov",
        _in_folder_error("SRC", "clip.mov", "o.segments/settings.json.partial"),
        id="linked-from-a-name-of-the-run",
    ),
    pytest.param(_PARTIAL, "o.partial.mp4", "clip.mov", _partial_error("SRC", "o.partial.mp4"), id="src-partial"),
    pytest.param(
        _PARTIAL, "file:o.partial.mp4", "clip.mov", _partial_error("SRC", "file:o.partial.mp4"), id="src-partial-file"
    ),
    pytest.param(
        _PARTIAL, "clip.mov", "./o.partial.mp4", _partial_error("REF", "./o.partial.mp4"), id="ref-partial-dot"
    ),
    pytest.param(
        {**_PARTIAL, "in.mp4": "-> o.partial.mp4"},
        "clip.mov",
        "in.mp4",
        _partial_error("REF", "in.mp4"),
        id="ref-partial-link",
    ),
    pytest.param({"o.segments": "a file"}, "clip.mov", "clip.mov", _NOT_A_FOLDER, id="folder-a-file"),
    pytest.param({"o.segments": "-> missing"}, "clip.mov", "clip.mov", _NOT_A_FOLDER, id="folder-a-broken-link"),
    pytest.param({"o.segments": "-> clip.mov"}, "clip.mov", "clip.mov", _NOT_A_FOLDER, id="folder-a-link-to-a-file"),
]


@needs_ffmpeg
@pytest.mark.parametrize(("made", "src", "ref", "message"), _WORKING_FILE_CASES)
def test_stabilize_video_refuses_inputs_among_its_working_files(
    made: dict[str, str],
    src: str,
    ref: str,
    message: str,
    clip_here: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check that SRC or REF in the segments folder or as the partial OUT, or a folder name taken, stop the run first.

    The inputs are compared as files, under any spelling: ``./``, ``file:``, a link into the folder, a hard link in
    the folder to an input, and a link there to an input that has one of the run's names. The run raises ValueError,
    which names the entry of the folder that the input is, before it reads either input with ffprobe, loads RAFT or
    makes a file. Without the check, the run would delete an input in the folder before it reads it, write its
    settings into SRC through settings.json.partial, overwrite an input named as the partial OUT (or fail at the join
    after every frame), and end in FileExistsError where the folder's name is taken.

    """
    _make(made)
    before = _entries(tmp_path)
    probed: list[str | os.PathLike] = []
    probe = stabilize_video_module.probe

    def recorded_probe(path: str | os.PathLike) -> VideoInfo:
        """Record the file, then read it with ffprobe."""
        probed.append(path)
        return probe(path)

    monkeypatch.setattr(stabilize_video_module, "probe", recorded_probe)
    raft = ZeroFlowRaft()
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        _run(src, ref, "o.mp4", [], raft)
    assert _entries(tmp_path) == before
    assert (probed, raft.calls) == ([], 0)


@needs_ffmpeg
def test_inputs_named_like_the_working_files_elsewhere_are_read_as_usual(clip_here: Path, tmp_path: Path) -> None:
    """Check that only the run's own folder and partial OUT count: inputs of those names elsewhere are read and kept.

    SRC is a file named o.partial.mp4 in another folder, and REF a file in a sub-folder of the segments folder, which
    the run does not touch. The folder also holds a link to SRC under a name the run does not give its files, which it
    neither reads nor writes: it stays as it is, and so does the folder at the end, for both.

    """
    _make({"elsewhere/o.partial.mp4": "clip", "o.segments/sub/in.mp4": "clip"})
    _make({"o.segments/src.mov": "-> ../elsewhere/o.partial.mp4"})
    before = _entries(tmp_path)
    messages: list[str] = []
    _run("elsewhere/o.partial.mp4", "o.segments/sub/in.mp4", "o.mp4", messages)
    after = _entries(tmp_path)
    assert after.pop("o.mp4")
    assert after == before
    assert "  o.segments stays: it holds other files than the run's" in messages
    assert np.array_equal(_frames("o.mp4"), _frames(_run(clip_here, clip_here, "plain.mp4", [])))
