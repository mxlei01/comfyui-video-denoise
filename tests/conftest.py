"""Shared test helpers: stand-ins for RAFT (a static camera, a pan), synthetic noisy frames, and ffmpeg helpers."""

import json
import os
import re
import shutil
import struct
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any, NoReturn

import numpy as np
import pytest
import torch

from comfyui_video_denoise import config
from comfyui_video_denoise.video import write_prores

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def found(path: Callable[[], Path]) -> bool:
    """Return whether the file ``path()`` names exists; False when it cannot say where (no home directory).

    For skip conditions, which run when the tests are collected.

    """
    try:
        return path().exists()
    except RuntimeError:  # the default model folder is under a home directory that does not exist
        return False


def _has_drawtext() -> bool:
    """Return whether ffmpeg has the drawtext filter, which some builds leave out; False without ffmpeg."""
    if shutil.which("ffmpeg") is None:
        return False
    args = ["ffmpeg", "-hide_banner", "-filters"]
    filters = subprocess.run(args, capture_output=True, text=True, check=False, timeout=60).stdout
    return re.search(r"^\s*\S+\s+drawtext\s", filters, re.MULTILINE) is not None


def _caption_needs() -> list[str]:
    """Return what the review videos' captions need and this machine lacks: the caption font, ffmpeg's drawtext."""
    lacks = [] if found(config.caption_font) else ["the caption font (COMFYUI_VIDEO_DENOISE_FONT)"]
    return lacks if _has_drawtext() else [*lacks, "ffmpeg's drawtext filter"]


_CAPTION_NEEDS = _caption_needs()  # asked once, when the tests are collected
needs_font = pytest.mark.skipif(bool(_CAPTION_NEEDS), reason=f"needs {' and '.join(_CAPTION_NEEDS)}")


@pytest.fixture
def no_home(monkeypatch: pytest.MonkeyPatch) -> None:
    """Take the home directory away, as for a user the password database does not know, with no HOME.

    The three path variables are unset as well. POSIX only: elsewhere the test is skipped.

    """
    if os.name != "posix":
        pytest.skip("stands in a user that the POSIX password database does not know")
    import pwd

    def unknown_user(key: int | str) -> NoReturn:
        """Fail as the password database does for a user id or name it does not know."""
        raise KeyError(key)

    monkeypatch.delenv("HOME", raising=False)
    monkeypatch.setattr(pwd, "getpwuid", unknown_user)
    monkeypatch.setattr(pwd, "getpwnam", unknown_user)
    for var in ("COMFYUI_ROOT", "COMFYUI_VIDEO_DENOISE_MODELS", "COMFYUI_VIDEO_DENOISE_CACHE"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(RuntimeError, match="home directory"):
        Path("~").expanduser()  # there is no home directory


def ffprobe_streams(path: str | os.PathLike, entries: str, select: str | None = None) -> list[dict[str, Any]]:
    """Return ffprobe's ``entries`` (comma-separated stream fields) for every stream of ``path``, in stream order.

    Args:
        path: the media file.
        entries: the fields to read, e.g. ``"codec_name,duration"``; a stream that lacks one leaves it out.
        select: an ffprobe stream specifier (``"a"``, ``"v:0"``) to read only those streams; None reads them all.

    """
    pick = [] if select is None else ["-select_streams", select]
    args = ["ffprobe", "-v", "error", *pick, "-show_entries", f"stream={entries}", "-of", "json", os.fspath(path)]
    return json.loads(subprocess.run(args, capture_output=True, text=True, check=True).stdout)["streams"]


# Rec.709 primaries, transfer and matrix as the codes a ProRes frame header or a colr atom stores, and as the colour
# tags of a decoded frame of limited-range Rec.709 video.
REC709 = (1, 1, 1)
REC709_FRAME = {"color_range": "tv", "color_space": "bt709", "color_primaries": "bt709", "color_transfer": "bt709"}


def colr_tags(path: str | os.PathLike) -> tuple[int, int, int] | None:
    """Return the primaries, transfer and matrix codes of the colr atom of an MOV or MP4 file, or None without one.

    The atom is read from the file itself: ffprobe's stream fields give its values when it exists and the stream's
    own tags when it does not, so they cannot tell the two apart.

    """
    atoms = re.findall(rb"colr(?:nclc|nclx)(.{6})", Path(path).read_bytes(), re.DOTALL)
    if not atoms:
        return None
    [atom] = atoms  # one video track
    primaries, transfer, matrix = struct.unpack(">3H", atom)
    return primaries, transfer, matrix


def colr_full_range(path: str | os.PathLike) -> bool | None:
    """Return the full-range flag of the nclx colr atom of an MP4 or MOV file, or None without one.

    An nclx atom stores the range after the three codes (the top bit of one more byte); an nclc atom has no range.

    """
    flags = re.findall(rb"colrnclx.{6}(.)", Path(path).read_bytes(), re.DOTALL)
    if not flags:
        return None
    [flag] = flags  # one video track
    return bool(flag[0] & 0x80)


def prores_tags(path: str | os.PathLike) -> tuple[int, int, int]:
    """Return the primaries, transfer and matrix codes in the frame header of the first ProRes frame of ``path``.

    The header is read from the file itself: where it leaves the tags unspecified, ffmpeg 6.1's decoder reports the
    container's tags for the frame instead.

    """
    data = Path(path).read_bytes()
    header = data.index(b"icpf") + 4  # a frame starts with its size and "icpf", then the frame header
    return data[header + 14], data[header + 15], data[header + 16]


def frame_tags(path: str | os.PathLike) -> dict[str, str]:
    """Return the colour tags ffprobe gives the first decoded video frame of ``path``.

    The HEVC decoder gives the tags of the stream itself (its VUI). The H.264 decoder, and ffmpeg 6.1's ProRes decoder,
    give the container's tags for those the stream leaves unspecified.

    """
    keys = ("color_range", "color_space", "color_primaries", "color_transfer")
    entries = f"frame={','.join(keys)}"
    args = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-read_intervals", "%+#1", "-show_entries", entries]
    out = subprocess.run([*args, "-of", "json", os.fspath(path)], capture_output=True, text=True, check=True).stdout
    frame = json.loads(out)["frames"][0]
    return {key: frame[key] for key in keys if key in frame}  # newer ffprobe adds the frame's side data


def tag_srgb(src: str | os.PathLike, dst: Path) -> Path:
    """Copy the ProRes video ``src`` to ``dst`` with the sRGB transfer, as ComfyUI tags its ProRes files.

    The primaries and matrix are Rec.709. All three are set in every frame header and in the container.

    Returns:
        ``dst``.

    """
    headers = "prores_metadata=color_primaries=bt709:color_trc=13:colorspace=bt709"  # 13: the sRGB transfer
    container = ["-color_primaries", "bt709", "-color_trc", "iec61966-2-1", "-colorspace", "bt709"]
    args = ["-c", "copy", "-bsf:v", headers, *container]
    subprocess.run(["ffmpeg", "-v", "error", "-i", os.fspath(src), *args, str(dst)], check=True)
    return dst


def with_tone(src: str | os.PathLike, dst: Path, codec: str) -> Path:
    """Copy ``src``'s video to ``dst`` with a 440 Hz tone in ``codec`` as its sound, cut to the video's length.

    Returns:
        ``dst``.

    """
    tone = ["-f", "lavfi", "-i", "sine=frequency=440:duration=5"]  # longer than the clip: -shortest cuts it
    remux = ["-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", codec, "-shortest"]
    subprocess.run(["ffmpeg", "-v", "error", "-i", os.fspath(src), *tone, *remux, str(dst)], check=True)
    return dst


def two_recordings(path: Path, codec: str) -> None:
    """Write a transport stream of two recordings of 4 seconds each, whose times start from 0 again, with ``codec``.

    Each has a tone from its second 1 to its second 2.

    """
    once = path.with_name(f"once{path.suffix}")
    picture = ["-f", "lavfi", "-i", "testsrc2=size=64x48:rate=10:duration=4"]
    tone = ["-f", "lavfi", "-i", "aevalsrc=0.5*sin(2*PI*440*t)*between(t\\,1\\,2):sample_rate=48000:duration=4"]
    subprocess.run(["ffmpeg", "-v", "error", *picture, *tone, "-c:v", "libx264", "-c:a", codec, str(once)], check=True)
    path.write_bytes(2 * once.read_bytes())


def tone_starts(path: str | os.PathLike) -> list[float]:
    """Return when each tone in ``path`` starts that comes after at least half a second of silence, in seconds."""
    pcm = ["-map", "0:a", "-af", "aresample=async=1:first_pts=0", "-ac", "1", "-f", "f32le", "-"]  # from 0 seconds on
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), *pcm], capture_output=True, check=True).stdout
    loud = np.flatnonzero(np.abs(np.frombuffer(raw, np.float32)) > 0.1) / 48000
    return [float(time) for time in loud[np.diff(loud, prepend=-1) > 0.5]]


def field_coded_h264(frames: int) -> bytes:
    """Return ``frames`` pictures of 32x32 at 25 a second as H.264 coded in fields, as many camcorders record it.

    No encoder in ffmpeg writes such video. Each field is a packet of its own, with two raw macroblocks (I_PCM).

    """

    def bits(count: int, value: int) -> str:
        """Return ``value`` in ``count`` binary digits."""
        return f"{value:0{count}b}"

    def ue(value: int) -> str:
        """Return ``value`` in H.264's code for numbers of any size (Exp-Golomb)."""
        digits = f"{value + 1:b}"
        return "0" * (len(digits) - 1) + digits

    def unit(head: int, data: bytes) -> bytes:
        """Return a NAL unit, with the bytes put in that keep a start code from occurring inside it."""
        return b"\0\0\0\1" + bytes([head]) + re.sub(rb"\0\0(?=[\0-\3])", b"\0\0\3", data)

    def packed(digits: str, *, end: bool = False) -> bytes:
        """Return binary digits as bytes, filled up with zeros, after the closing 1 if they ``end`` a unit."""
        digits += "1" * end
        digits += "0" * (-len(digits) % 8)
        return int(digits, 2).to_bytes(len(digits) // 8)

    size = ue(1) + ue(0)  # two macroblocks wide and one high in each field
    timing = "1" + bits(32, 1) + bits(32, 50) + "1"  # 50 fields a second
    sequence = bits(24, 0x4D001E) + ue(0) * 3 + ue(4) + ue(1) + "0" + size + "0010" + "1" + "0000" + timing + "0000"
    picture = ue(0) * 2 + "00" + ue(0) * 3 + "000" + ue(0) * 3 + "100"
    stream = unit(0x67, packed(sequence, end=True)) + unit(0x68, packed(picture, end=True))
    for i in range(2 * frames):  # the fields, top and bottom in turn
        first = i == 0
        header = ue(0) + ue(7) + ue(0) + bits(4, i // 2 % 16) + "1" + bits(1, i % 2) + ue(0) * first
        header += bits(8, i % 256) + "0" * (1 + first) + ue(0) + ue(1)
        luma = bytes([64 + i // 2 % 128]) * 256
        blocks = packed(header + ue(25)) + luma + b"\x80" * 128 + packed(ue(25)) + luma + b"\x80" * 128
        stream += unit(9, b"\x10") + unit(0x65 if first else 0x41, blocks + b"\x80")
    return stream


def cover_first(clip: Path, cover: Path) -> None:
    """Give the MP4 ``clip`` a cover picture that is stored in front of its tracks, as some programs store it.

    ffmpeg writes the tags, which hold the cover, behind the tracks: move them. The file's length and the place of its
    samples stay the same.

    """
    made = clip.with_name("made.mp4")
    inputs = ["-i", str(clip), "-i", str(cover), "-map", "0", "-map", "1"]
    attach = ["-c", "copy", "-disposition:v:1", "attached_pic"]
    subprocess.run(["ffmpeg", "-v", "error", *inputs, *attach, str(made)], check=True)
    data = made.read_bytes()
    start = data.index(b"moov") - 4
    end = start + int.from_bytes(data[start : start + 4])
    boxes, at = [], start + 8
    while at < end:
        size = int.from_bytes(data[at : at + 4])
        boxes.append(data[at : at + size])
        at += size
    boxes.sort(key=lambda box: {b"mvhd": 0, b"udta": 1}.get(box[4:8], 2))
    clip.write_bytes(data[: start + 8] + b"".join(boxes) + data[end:])
    made.unlink()


class ZeroFlowRaft:
    """Stands in for RAFT: zero motion everywhere (a static camera), so tests run on the CPU without weights."""

    def __init__(self, fail_after: int | None = None) -> None:
        self.calls = 0
        self.fail_after = fail_after

    def __call__(self, a: torch.Tensor, b: torch.Tensor, num_flow_updates: int = 12) -> list[torch.Tensor]:
        """Return zero flow for every image pair; raise once ``fail_after`` calls have been made."""
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise RuntimeError("simulated crash")
        n, _, h, w = a.shape
        return [torch.zeros(n, 2, h, w, dtype=a.dtype)]


@pytest.fixture
def zero_raft() -> ZeroFlowRaft:
    """Return a RAFT stand-in that sees no motion."""
    return ZeroFlowRaft()


class ShiftRaft:
    """Stands in for RAFT on a pan: each image pair gets one whole-pixel flow, the shift from image1 to image2.

    Every shift of up to ``max_shift`` pixels each way is tried, and the flow is the one under which image2 matches
    image1 best (smallest mean absolute difference). As with RAFT, a flow (dx, dy) at a pixel of image1 says where
    its content is in image2: dx pixels to the right, dy down.

    """

    def __init__(self, max_shift: int = 6) -> None:
        self.max_shift = max_shift

    def __call__(self, a: torch.Tensor, b: torch.Tensor, num_flow_updates: int = 12) -> list[torch.Tensor]:
        """Return the best whole-pixel shift of every image pair as a flow that is the same at every pixel."""
        n, _, h, w = a.shape
        m = self.max_shift
        shifts = [(dx, dy) for dy in range(-m, m + 1) for dx in range(-m, m + 1)]
        flow = torch.zeros(n, 2, h, w, dtype=a.dtype)
        for i in range(n):
            core = a[i, :, m : h - m, m : w - m]  # the part of image1 that stays inside image2 under every shift
            err = [(core - b[i, :, m + dy : h - m + dy, m + dx : w - m + dx]).abs().mean() for dx, dy in shifts]
            flow[i, 0], flow[i, 1] = shifts[int(torch.stack(err).argmin())]
        return [flow]


def noisy_static(
    n: int = 8, h: int = 48, w: int = 64, sigma: float = 0.05, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a static smooth picture and copies of it with independent noise per frame.

    Returns:
        ``(clean, noisy)``: clean is (h, w, 3) and noisy (n, h, w, 3), both in 0..1.

    """
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing="ij")
    clean = torch.stack([0.3 + 0.4 * xx, 0.3 + 0.4 * yy, 0.5 + 0.0 * xx], -1)
    noisy = (clean + sigma * torch.randn(n, h, w, 3, generator=g)).clamp(0, 1)
    return clean, noisy


@pytest.fixture
def two_versions(tmp_path: Path) -> dict[str, Path]:
    """Write one static picture with strong (base) and weak (clean) frame-to-frame noise, 256x192, 6 frames."""
    g = torch.Generator().manual_seed(1)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, 192), torch.linspace(0, 1, 256), indexing="ij")
    pic = torch.stack([0.3 + 0.3 * xx, 0.35 + 0.3 * yy, 0.4 + 0.1 * xx * yy], -1)
    paths: dict[str, Path] = {}
    for name, sigma in (("base", 0.03), ("clean", 0.005)):
        frames = (pic + sigma * torch.randn(6, 192, 256, 3, generator=g)).clamp(0, 1)
        paths[name] = tmp_path / f"{name}.mov"
        write_prores(frames, paths[name], "60000/1001")
    return paths
