"""Reading and writing video with ffmpeg.

Frames move between ffmpeg and torch as 16-bit RGB (``rgb48le``), so 10-bit sources keep their precision. Frame
numbers always count decoded frames in presentation order, from 0.

A file's name reaches ffmpeg and ffprobe as that file. A relative name that they would read as an option
(``-clip.mov``) is handed over as ``./NAME``. So is one they would read as a protocol (``clip:1.mov``,
``file:clip.mov``) where there is an entry of that name (a file, a folder or a link), and, where there is none, an
output's, which is then a new file, unless it is in the file protocol's spelling ``file:NAME``. Every other name is
handed over as written: an input that is a URL or another of ffmpeg's protocols stays one, and ``file:NAME``, where
nothing is named so, is ffmpeg's spelling of the file NAME, as an input and as an output. The checks that compare files
compare the ones ffmpeg opens.

torch is imported only by the functions that make or take tensors, so the metrics (which fork worker processes)
can use this module without loading torch.
"""

from __future__ import annotations

import contextlib
import glob
import json
import os
import re
import secrets
import subprocess
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import numpy as np

if TYPE_CHECKING:
    import torch

# A filter that tags frames as Rec.709 video (primaries, transfer, matrix and limited range); it changes no pixel. The
# writers here end their filter chains with it, after the scale filter that converts to that matrix and range: the
# encoder takes the tags from the frames into the stream, and the muxer writes them into the container. Output options
# cannot do this on every ffmpeg: from 7.1 on, an encode ignores -color_primaries and -color_trc, and the MOV and MP4
# muxers write a colr atom only when the primaries, transfer and matrix are all set.
TAG_BT709 = "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"

# The matrices, by ffprobe's names, from which every ffmpeg converts to Rec.709's: those of BT.601 (the first two),
# SMPTE 240M, FCC and BT.2020.
_CONVERTED_MATRICES = ("smpte170m", "bt470bg", "smpte240m", "fcc", "bt2020nc")

# Container colour tags for Rec.709 video, for stream copies (which pass no filter), such as the join of segments.
BT709_TAGS = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]

# HEVC Main 10 on NVENC with its slowest, highest-quality preset (p7, tune hq), 80 Mbps VBR with peaks of 100 Mbps:
# a high bitrate for 1080p at up to 60 fps. Larger frames may need more; pass other encoder arguments for those.
NVENC_HEVC = [
    "-c:v",
    "hevc_nvenc",
    "-profile:v",
    "main10",
    "-preset",
    "p7",
    "-tune",
    "hq",
    "-rc",
    "vbr",
    "-b:v",
    "80M",
    "-maxrate",
    "100M",
    "-bufsize",
    "160M",
    "-tag:v",
    "hvc1",
]

# A CPU fallback with the same container tags, for machines without NVENC (and the tests).
X265_MAIN10 = [
    "-c:v",
    "libx265",
    "-preset",
    "medium",
    "-crf",
    "12",
    "-tag:v",
    "hvc1",
    "-x265-params",
    "log-level=error",
]

# Filter chain that converts 16-bit RGB to 10-bit 4:2:0 video-range Rec.709 and tags it so.
TO_P010 = f"scale=out_color_matrix=bt709:out_range=tv,format=p010le,{TAG_BT709}"

# Longest select expression one ffmpeg call gets: Linux takes at most 128 KiB in one argument.
MAX_SELECT = 100_000

# The stream that every reader and ffprobe take: the first video stream that is not a picture attached to the file.
# Cover art can be stored before the video, and "v:0" would take it for the video.
_VIDEO = "V:0"

# For the readers, which check that they got every frame they asked for, and for the reviews. ffmpeg decodes on past the
# last frame of a window while it writes. Where most of what it tries there is damaged, ffmpeg 5.1 and 8.1 on would exit
# with status 69 all the same.
_ANY_ERROR_RATE = ("-max_error_rate", "1")

# The formats whose timestamps may jump (AVFMT_TS_DISCONT in libavformat). ffmpeg starts such an input at the earliest
# of the streams it uses, and any other at the earliest of all its streams.
_JUMPING = frozenset(("mpegts", "mpeg", "hls", "ogg"))

# How many packets, from a file's first keyframe on, probe decodes to find those that give no frame. The frames that
# need a picture from before a cut follow that keyframe directly, and H.264 and HEVC allow no more than 16 of them.
_START = 32


@dataclass(frozen=True)
class VideoInfo:
    """Size, length and rate of a video stream."""

    width: int
    height: int
    frames: int
    fps: str  # as ffprobe reports it, e.g. "60000/1001"


def _reported_frames(stream: dict[str, Any]) -> int | None:
    """Return the container's count if it agrees with the stream's timing, else request a packet count.

    An edit can end playback early while leaving the original sample count in the container. Use the duration
    and average rate only to detect a discrepancy, never to guess how many frames to read.

    """
    if not stream.get("nb_frames", "").isdigit():
        return None
    frames = int(stream["nb_frames"])
    rate = stream.get("avg_frame_rate", "0/0")
    if "duration_ts" in stream and rate != "0/0":
        duration = int(stream["duration_ts"]) * Fraction(stream["time_base"])
        if round(duration * Fraction(rate)) != frames:
            return None
    return frames


def _hides_its_end(path: str | os.PathLike) -> bool:
    """Return whether the video's last group of pictures has a packet marked for discard.

    An MP4 or MOV hides its last frame if that has no duration, and its count and timing agree all the same.

    """
    entries = ["-read_intervals", "999999%", "-show_entries", "packet=flags:packet_side_data=", "-of", "csv=p=0"]
    args = ["ffprobe", "-v", "error", "-select_streams", _VIDEO, *entries, _ffmpeg_name(path)]
    return "D" in subprocess.run(args, capture_output=True, text=True, check=False).stdout


def _frame_rate(path: str | os.PathLike, stream: dict[str, Any], *, fields: bool = False) -> str:
    """Return the video's base rate, the lowest that fits the time of every frame, or a lower one that fits it better.

    Where frames come unevenly, as in many recordings of phones and screens, the base rate can be that of the stream's
    clock, such as 90000 a second. With H.264 coded in fields, it can be the rate of the fields. So if the average is
    far lower, or the video may be coded in ``fields``, look at the first frames. If nearly all of them are the same
    number of the base rate's steps apart, the rate follows from that: a gap or a long last frame has lowered the
    average. Otherwise take the average if it is far lower.

    """
    base, average = stream["r_frame_rate"], stream.get("avg_frame_rate", "0/0")
    if "0" in (base.partition("/")[2], average.partition("/")[0]):  # one of them is not known
        return base
    far_lower = Fraction(base) >= Fraction(3, 2) * Fraction(average)
    if far_lower or fields:
        steps = Counter(round((b - a) * float(Fraction(base))) for a, b in pairwise(_first_times(path)))
        step, times = steps.most_common(1)[0] if steps else (0, 0)
        if step > 0 and times > 0.9 * steps.total():
            rate = Fraction(base) / step
            return f"{rate.numerator}/{rate.denominator}"
    return average if far_lower else base


def _first_times(path: str | os.PathLike) -> list[float]:
    """Return the times, in seconds, of the frames that the video's first packets give, in display order."""
    entries = ["-read_intervals", "%+#250", "-show_entries", "frame=best_effort_timestamp_time", "-of", "json"]
    args = ["ffprobe", "-v", "error", "-select_streams", _VIDEO, *entries, _ffmpeg_name(path)]
    data = json.loads(subprocess.run(args, capture_output=True, text=True, check=False).stdout or "{}")
    times = (frame.get("best_effort_timestamp_time") for frame in data.get("frames", []))
    return [float(time) for time in times if time is not None]


def probe(path: str | os.PathLike) -> VideoInfo:
    """Read the first video stream's size, frame count and frame rate.

    The size is the one ffmpeg decodes to: width and height are swapped for a stream rotated by 90 or 270 degrees,
    as ffmpeg turns its frames upright.

    Count packets if the container's count is missing, disagrees with the timing or holds more than the frames shown. A
    cut copied from between keyframes can keep earlier packets for decoding without displaying their frames. Leave out
    the packets that give no frame (see :func:`_frames_given`).

    The rate is the stream's base rate, or a lower one where its frames come unevenly (see :func:`_frame_rate`).

    Raises:
        ValueError: "ffprobe cannot read <path>: <reason>", with ffprobe's reason (such as "No such file or
            directory", "Is a directory" or "Invalid data found when processing input"), if ffprobe fails on the
            file; "<path> has no video stream", if it reads the file and finds none (an audio file, for example).

    """
    name = _ffmpeg_name(path)
    r = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            _VIDEO,
            "-read_intervals",
            "%+#1",
            "-show_entries",
            "stream=width,height,nb_frames,r_frame_rate,avg_frame_rate,time_base,duration_ts"
            ",codec_name,field_order:stream_side_data=rotation:packet=flags:format=format_name",
            "-of",
            "json",
            name,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if r.returncode:  # ffprobe's last line gives the reason, after the name it was given
        last = (r.stderr.strip().splitlines() or [f"ffprobe exited with status {r.returncode}"])[-1]
        raise ValueError(f"ffprobe cannot read {path}: {last.removeprefix(f'{name}: ')}")
    data = json.loads(r.stdout)
    streams = data.get("streams", [])
    if not streams:
        raise ValueError(f"{path} has no video stream")
    s = streams[0]
    fields = s.get("codec_name") == "h264" and s.get("field_order") != "progressive"
    # A count that may hold more than the frames shown: with preroll, with an AVI's dropped frames, which it stores as
    # empty chunks, with VP8's hidden frames, and with a packet for each field.
    too_many = (
        any("D" in packet["flags"] for packet in data.get("packets", []))
        or data["format"]["format_name"] == "avi"
        or s.get("codec_name") == "vp8"
        or fields
    )
    frames = None if too_many else _reported_frames(s)
    if frames is None or _hides_its_end(path):
        frames = _frames_given(path, hidden=s.get("codec_name") == "vp8")
    width, height = int(s["width"]), int(s["height"])
    if any(round(d.get("rotation", 0)) % 180 == 90 for d in s.get("side_data_list", [])):
        width, height = height, width
    return VideoInfo(width, height, frames, _frame_rate(path, s, fields=fields))


def count_frames(path: str | os.PathLike) -> int:
    """Count packets for display in the first video stream, or return -1 if ffprobe cannot count them.

    Read only packet flags, so a transport stream's program listing and rotation side data cannot add fields or
    duplicate a count. This also excludes packets marked for discard (D) without decoding a whole video just to
    verify a join. Stream the flags to keep memory use independent of the file's length. A cut can begin with packets
    that cannot be decoded, which this counts and :func:`probe` leaves out.

    """
    return _shown_packets(path)[0]


def _shown_packets(path: str | os.PathLike) -> tuple[int, int]:
    """Return :func:`count_frames`' count, and how many packets of any kind come before the first keyframe."""
    entries = ["-show_entries", "packet=flags:packet_side_data=", "-of", "default=nw=1:nk=1"]
    args = ["ffprobe", "-v", "error", "-select_streams", _VIDEO, *entries, _ffmpeg_name(path)]
    shown = before = 0
    keyframe = False
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as process:
        assert process.stdout is not None
        for flags in process.stdout:
            keyframe = keyframe or b"K" in flags
            before += not keyframe
            shown += b"D" not in flags
    if process.returncode or not shown:
        return -1, 0
    return shown, before if keyframe else 0


def _frames_given(path: str | os.PathLike, *, hidden: bool = False) -> int:
    """Count the frames that ffmpeg gives for the video, decoding as little of it as that takes (-1 if ffprobe cannot).

    Read the flags of all packets, but decode only the start. Decode the whole file where packets give no frame after
    the start as well, or where ``hidden`` ones can come anywhere.

    """
    shown, before = _shown_packets(path)
    if shown < 0:
        return shown
    lost = _lost(path, before + 2 * _START)
    if hidden or (lost and lost != _lost(path, before + _START)):
        lost = _lost(path)
    return shown - lost


def _lost(path: str | os.PathLike, packets: int | None = None) -> int:
    """Return how many packets for display give no frame, among the video's first ``packets`` or all of them.

    A stream that was cut without encoding begins at a keyframe, but the frames right after it in the file can come
    before it in display order and need a picture from before the cut (an open group of pictures, as x265 makes them by
    default). A recording can begin between two keyframes. ffmpeg drops such frames. An MP4 or MOV cut marks them for
    discard; other containers do not. H.264 coded in fields has two packets for a frame, and VP8 packets with a hidden
    frame. Where nothing can be decoded, return 0: reading the file then says what is wrong.

    """
    span = ["-read_intervals", f"%+#{packets}"] if packets else []
    entries = ["-show_entries", "stream=nb_read_frames:packet=flags:packet_side_data=", "-of", "json"]
    args = ["ffprobe", "-v", "error", "-select_streams", _VIDEO, *span, "-count_frames", *entries, _ffmpeg_name(path)]
    data = json.loads(subprocess.run(args, capture_output=True, text=True, check=False).stdout or "{}")
    shown = sum("D" not in packet["flags"] for packet in data.get("packets", []))
    decoded = sum(int(stream.get("nb_read_frames", 0)) for stream in data.get("streams", []))
    return shown - decoded if 0 < decoded < shown else 0


def _picture_start(path: str | os.PathLike) -> tuple[float, bool]:
    """Return how many seconds after the start of the file the video's first frame is, and whether its times may jump.

    The start is where ffmpeg starts the file when it uses its video and its sound. The first frame comes later where
    the sound starts first, as in many transport streams and in a fragmented MP4 with B-frames, and where the first
    packets give no frame, as in a cut or a recording (see :func:`_lost`).

    """
    ffprobe = ["ffprobe", "-v", "error", "-of", "json"]
    entries = ["-show_entries", "format=format_name,start_time:stream=codec_type,start_time"]
    data = json.loads(subprocess.run([*ffprobe, *entries, _ffmpeg_name(path)], capture_output=True, check=True).stdout)
    jumps = not _JUMPING.isdisjoint(data["format"]["format_name"].split(","))
    used = [s for s in data["streams"] if jumps and s["codec_type"] in ("video", "audio")] or [data["format"]]
    start = min((float(s["start_time"]) for s in used if "start_time" in s), default=0.0)
    entries = ["-select_streams", _VIDEO, "-show_entries", "frame=best_effort_timestamp_time"]
    for packets in (2 * _START, 32 * _START, None):  # all of them if a recording's first keyframe is that late
        span = ["-read_intervals", f"%+#{packets}"] if packets else []
        args = [*ffprobe, *span, *entries, _ffmpeg_name(path)]
        frames = json.loads(subprocess.run(args, capture_output=True, check=False).stdout or "{}").get("frames")
        if frames:
            return float(frames[0].get("best_effort_timestamp_time", start)) - start, jumps
    return 0.0, jumps


def ffmpeg_has(kind: str, name: str) -> bool:
    """Return whether the ffmpeg on the ``PATH`` lists the filter or encoder ``name``; some builds leave some out.

    An encoder that is listed may still fail to start, as NVENC does without an NVIDIA GPU and driver.

    Args:
        kind: ``"filters"`` or ``"encoders"``, the list ffmpeg prints with ``-filters`` or ``-encoders``.
        name: the filter or encoder, such as ``"drawtext"`` or ``"hevc_nvenc"``.

    Raises:
        FileNotFoundError: if there is no ffmpeg on the ``PATH``.

    """
    listed = subprocess.run(["ffmpeg", "-hide_banner", f"-{kind}"], capture_output=True, text=True, check=False).stdout
    return re.search(rf"^\s*\S+\s+{re.escape(name)}\s", listed, re.MULTILINE) is not None


# What libavformat reads as a protocol at the start of a name, instead of a file (url_find_protocol and URL_SCHEME_CHARS
# in libavformat/avio.c, the same from FFmpeg 5.1 to 9.1): a colon after nothing but letters, digits, "+", "-" and ".",
# or after nothing at all, as in "clip1:final.mov", ":clip.mov" or "clip:1/final.mov" (in a folder "clip:1"); or
# "subfile," with a colon anywhere after it.
_PROTOCOL = re.compile(r"[A-Za-z0-9+.-]*:|subfile,.*:", re.DOTALL)


def _ffmpeg_name(path: str | os.PathLike, *, output: bool = False) -> str:
    """Return the name to give ffmpeg or ffprobe for the file ``path``, in a spelling they read as that file.

    They read a relative name that starts with ``-`` as an option (ffprobe's input, ffmpeg's output; ``-`` alone as
    standard input or output), and one that begins as :data:`_PROTOCOL` describes as a protocol, ``file:`` among
    them. Such a name is handed over as ``./NAME``, which they read as the entry NAME here: one that starts with ``-``
    always, as it names no URL or protocol and ffprobe would otherwise take it for an option (``-report`` writes a log
    file), and one that looks like a protocol where there is an entry of that name here (a file, a folder or a link),
    and also where there is none if it is an output other than ``file:NAME``: ffmpeg then writes a new file of that
    name. Where there is none, an input that looks like a protocol, such as a URL, ``concat:a.mov|b.mov`` or
    ``file:NAME``, and an output ``file:NAME`` are handed over as written; ffmpeg's file protocol opens NAME for
    ``file:NAME`` (see :func:`_file_name`). So are a name with a drive (on Windows, where ffmpeg reads ``C:`` as one)
    and every other name. The name is ``path`` as :func:`os.fsdecode` gives it, as :func:`check_output` reads it too.

    Args:
        path: the file, as the caller names it.
        output: whether ffmpeg writes the file; else ffmpeg or ffprobe reads it.

    """
    name = os.fsdecode(path)
    if name.startswith("-"):
        return os.path.join(os.curdir, name)
    if not _PROTOCOL.match(name) or os.path.splitdrive(name)[0]:
        return name
    if os.path.lexists(name) or (output and not name.startswith("file:")):
        return os.path.join(os.curdir, name)
    return name


def _file_name(path: str | os.PathLike) -> str:
    """Return the name of the entry ffmpeg opens for ``path``, as :func:`_ffmpeg_name` hands it over.

    That is ``path`` itself, unless it is ``file:NAME`` and there is no entry of that name here: ffmpeg's file protocol
    then opens NAME. The name is ``path`` as :func:`os.fsdecode` gives it.

    """
    name = os.fsdecode(path)
    return name.removeprefix("file:") if name.startswith("file:") and not os.path.lexists(name) else name


def _same_file(a: str | os.PathLike, b: str | os.PathLike) -> bool:
    """Return whether ``a`` and ``b``, as ffmpeg opens them, are one local file, as :func:`check_output` compares them.

    False when either is not a file here, such as a URL or a file that does not exist.

    """
    a, b = _file_name(a), _file_name(b)
    return os.path.isfile(a) and os.path.isfile(b) and os.path.samefile(a, b)


def check_output(
    path: str | os.PathLike, inputs: Iterable[str | os.PathLike] = (), *, suffix: str | None = None
) -> None:
    """Check that the output file ``path`` ends in ``suffix`` and is none of ``inputs``, which writing it would replace.

    The names are compared as ffmpeg opens them (see :func:`_file_name`), by the files they are (``os.path.samefile``),
    not by how they are spelled: ``./ref.mp4`` is ``ref.mp4``, and so are a link to it and ``file:ref.mp4`` where
    nothing is named so (a file literally named ``file:ref.mp4`` is that file). An input is compared only when it and
    ``path`` are both files here; one that is not a local file, such as a URL or another of ffmpeg's protocols, is not.

    Args:
        path: the file to be written.
        inputs: the files that are read.
        suffix: the ending the name must have, in lower case with its dot, such as ``".mp4"``; None takes any.

    Raises:
        ValueError: "<path> does not end in <suffix>" (in any letter case); "<path> is one of the inputs, which it
            would replace".

    """
    if suffix is not None and Path(path).suffix.lower() != suffix:
        raise ValueError(f"{path} does not end in {suffix}")
    if any(_same_file(path, p) for p in inputs):
        raise ValueError(f"{path} is one of the inputs, which it would replace")


def read_frames(path: str | os.PathLike, first: int, n: int, width: int, height: int) -> torch.Tensor:
    """Decode frames ``first .. first+n-1`` as float32 RGB in 0..1, shape (n, height, width, 3), on the CPU."""
    import torch

    vf = f"trim=start_frame={first}:end_frame={first + n},setpts=PTS-STARTPTS"
    output = [*_ANY_ERROR_RATE, "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb48le", "-"]
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", _ffmpeg_name(path), "-map", f"0:{_VIDEO}", "-vf", vf, *output],
        capture_output=True,
        check=True,
    ).stdout
    a = np.frombuffer(raw, np.uint16).reshape(-1, height, width, 3)
    if len(a) != n:
        raise RuntimeError(f"{path}: got {len(a)} frames from {first}, expected {n}")
    return torch.from_numpy(a.astype(np.float32) / 65535.0)


def _select_terms(frames: Sequence[int]) -> list[tuple[str, int]]:
    """Describe increasing frame numbers as ffmpeg expression terms, one per run of frames with a constant step.

    Returns:
        Each term, with the number of frames it selects.

    """
    terms = []
    i = 0
    while i < len(frames):
        a, j, step = frames[i], i + 1, 1
        if j < len(frames):
            step = frames[j] - a
            while j < len(frames) and frames[j] - frames[j - 1] == step:
                j += 1
        if j - i < 3:  # one frame, or two that may begin a longer run with another step
            terms.append((f"eq(n\\,{a})", 1))
            i += 1
        else:
            every = "" if step == 1 else f"*not(mod(n-{a}\\,{step}))"
            terms.append((f"between(n\\,{a}\\,{frames[j - 1]}){every}", j - i))
            i = j
    return terms


def read_rgb8(path: str | os.PathLike, frames: Sequence[int], width: int, height: int) -> np.ndarray:
    """Decode the listed frames as uint8 RGB, shape (len(frames), H, W, 3).

    Runs of frames with a constant step are one term each of ffmpeg's frame selection; a list that still gives an
    expression too long for one ffmpeg call is read in several calls.

    Args:
        path: the video.
        frames: frame numbers, strictly increasing and from 0; an empty list gives no frames.
        width: frame width.
        height: frame height.

    Returns:
        The frames, in the listed order.

    Raises:
        ValueError: if the frame numbers repeat, go down or are negative.
        RuntimeError: if the file ends before the last listed frame.

    """
    if len(frames) == 0:
        return np.empty((0, height, width, 3), np.uint8)
    if frames[0] < 0 or any(b <= a for a, b in pairwise(frames)):
        raise ValueError("frame numbers must be strictly increasing and from 0")
    chunks: list[list[str]] = []  # the terms of each ffmpeg call
    counts: list[int] = []  # the frames each call selects, after which ffmpeg stops instead of decoding on
    size = 0
    for term, count in _select_terms(frames):
        if not chunks or size + 1 + len(term) > MAX_SELECT:
            chunks.append([])
            counts.append(0)
            size = -1  # no "+" before the first term
        chunks[-1].append(term)
        counts[-1] += count
        size += 1 + len(term)
    parts = []
    for chunk, count in zip(chunks, counts, strict=True):
        raw = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                _ffmpeg_name(path),
                "-map",
                f"0:{_VIDEO}",
                *_ANY_ERROR_RATE,
                "-vf",
                f"select='{'+'.join(chunk)}'",
                "-fps_mode",
                "passthrough",
                "-frames:v",
                str(count),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ],
            capture_output=True,
            check=True,
        ).stdout
        parts.append(np.frombuffer(raw, np.uint8).reshape(-1, height, width, 3))
    a = parts[0] if len(parts) == 1 else np.concatenate(parts)
    if len(a) != len(frames):
        raise RuntimeError(f"{path}: got {len(a)} of the {len(frames)} listed frames")
    return a


def _encoder_frame(frame: torch.Tensor) -> torch.Tensor:
    """Take a detached frame to the CPU, promoting half precision before scaling it to 16-bit RGB.

    65535 overflows float16 and rounds to 65536 in bfloat16, which would wrap white to black in uint16.

    """
    import torch

    frame = frame.detach().cpu()
    return frame.float() if frame.dtype in (torch.float16, torch.bfloat16) else frame


def write_prores(frames: torch.Tensor, path: str | os.PathLike, fps: str) -> None:
    """Write (n, H, W, 3) frames in 0..1 as ProRes 422 HQ 10-bit with Rec.709 tags.

    The frames may be on any device, and may require grad: each is detached and taken to the CPU before it is
    converted.

    Raises:
        RuntimeError: "ffmpeg failed writing <path>", if ffmpeg fails, also when it exits before it has taken every
            frame (as for a folder that does not exist; ffmpeg's own message is on stderr). Whatever happens, its
            input is closed and it is waited for.

    """
    import torch

    n, height, width, _ = frames.shape
    p = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb48le",
            "-s",
            f"{width}x{height}",
            "-r",
            fps,
            "-i",
            "-",
            "-c:v",
            "prores_ks",
            "-profile:v",
            "3",
            "-pix_fmt",
            "yuv422p10le",
            "-vf",
            f"scale=out_color_matrix=bt709:out_range=tv,{TAG_BT709}",
            _ffmpeg_name(path, output=True),
        ],
        stdin=subprocess.PIPE,
    )
    assert p.stdin is not None
    broken = False
    try:
        for i in range(n):
            x = (_encoder_frame(frames[i]).clamp(0, 1) * 65535.0 + 0.5).to(torch.int32).numpy()
            p.stdin.write(x.astype(np.uint16).tobytes())
        p.stdin.close()
    except BrokenPipeError:  # ffmpeg exited before it took every frame
        broken = True
    finally:
        with contextlib.suppress(BrokenPipeError):  # bytes still buffered for an ffmpeg that is gone
            p.stdin.close()
        status = p.wait()
    if broken or status:
        raise RuntimeError(f"ffmpeg failed writing {path}")


def retag_bt709(path: str | os.PathLike) -> None:
    """Retag a ProRes file as Rec.709 in place (stream copy; the pixels are untouched).

    ComfyUI's CreateVideo/SaveVideo tag ProRes as sRGB although the pixels are Rec.709 video, which makes players
    and editing applications show a contrast shift. The file is the one ffmpeg opens under the name ``path`` (for
    ``file:NAME``, NAME, unless there is an entry of that name; see :func:`_file_name`). The retagged copy is written
    next to it under a name of its own (``<stem>.<pid>.<random>.retag<suffix>``) and then moved over it, so no other
    file next to it is touched.

    Raises:
        subprocess.CalledProcessError: if ffmpeg fails, as for a file that is not ProRes. The file is left as it was,
            and the copy is removed.

    """
    # ffmpeg reads the name as given: the name of the file it opens, spelled for ffmpeg again, could mean another file.
    given, path = path, Path(_file_name(path))
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.{secrets.token_hex(4)}.retag{path.suffix}")
    # The copy is a new local file, also where its name is in the file protocol's spelling (next to a file named so).
    copy = os.path.join(os.curdir, tmp) if os.fspath(tmp).startswith("file:") else _ffmpeg_name(tmp, output=True)
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                _ffmpeg_name(given),
                "-map",
                "0",
                "-c",
                "copy",
                "-bsf:v",
                "prores_metadata=color_primaries=bt709:color_trc=bt709:colorspace=bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-colorspace",
                "bt709",
                copy,
            ],
            check=True,
        )
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)  # still there only when ffmpeg or the move failed


def _remove_orphans(out: str) -> None:
    """Delete the temporary files of :func:`decode_luma` into ``out`` whose writing process no longer runs."""
    for tmp in glob.glob(f"{glob.escape(out)}.*.*.tmp.npy"):
        pid = tmp[len(out) + 1 :].split(".", 1)[0]
        if not pid.isdigit():
            continue
        try:
            os.kill(int(pid), 0)  # signal 0 only checks that the process exists
        except ProcessLookupError:
            with contextlib.suppress(FileNotFoundError):  # another decode may have removed it first
                os.remove(tmp)
        except PermissionError:  # a process of another user: it runs
            pass


def _holds_luma(out: str, n: int, height: int, width: int) -> bool:
    """Return whether the file ``out`` holds a whole uint16 array of shape (n, height, width), as a luma cache does.

    Only the array's header is read, and the file's length checked against it. A file NumPy cannot read as one array
    (such as one cut short) holds none.

    """
    try:
        a = np.load(out, mmap_mode="r")
    # NumPy raises errors of many types for a file it cannot map as one array (EOFError, OverflowError, TypeError,
    # ValueError, tokenize.TokenError, zipfile.BadZipFile, ...): whatever the error, such a file is no usable cache
    except Exception:
        return False
    if not isinstance(a, np.ndarray):  # an .npz archive, which keeps its file open
        a.close()
        return False
    return a.shape == (n, height, width) and a.dtype == np.uint16


def _luma_filter(path: str | os.PathLike) -> str:
    """Return the ffmpeg filter that gives the luma of a video as limited-range Rec.709 video stores it.

    It converts RGB, full range, and the matrices in ``_CONVERTED_MATRICES``, by the tag of the first frame, which is
    what ffmpeg goes by. Any other video keeps the luma it stores. ffmpeg would take video without a tag for BT.601,
    but it is mostly Rec.709 that lost its tag, and an untagged copy should measure like the original. The tag can also
    be one that ffmpeg refuses to convert, as in ProRes video whose header leaves the matrix at 0.

    """
    span = ["-select_streams", _VIDEO, "-read_intervals", f"%+#{_START}"]
    args = ["ffprobe", "-v", "error", *span, "-show_entries", "frame=color_space", "-of", "json", _ffmpeg_name(path)]
    data = json.loads(subprocess.run(args, capture_output=True, text=True, check=False).stdout or "{}")
    if any(frame.get("color_space") in _CONVERTED_MATRICES for frame in data.get("frames", [])[:1]):
        return "scale=out_color_matrix=bt709:out_range=tv:flags=bicubic+accurate_rnd"
    return "scale=in_color_matrix=bt709:out_color_matrix=bt709:out_range=tv"


def decode_luma(path: str | os.PathLike, out: str | os.PathLike, width: int, height: int, first: int, n: int) -> None:
    """Cache the luma of frames ``first .. first+n-1`` as 10-bit values in a .npy file, shape (n, H, W) uint16.

    The values are those of limited-range Rec.709 video, black being 64 and white 940. Other video, as many phones and
    cameras record it, is converted to them, so that it compares with what ``stabilize`` writes of it (see
    :func:`_luma_filter`).

    Skipped when ``out`` is at least as new as the modification and change times of ``path`` and holds an array
    of that shape and type. A copy can preserve the modification time but updates the change time. ``out`` gets the time
    at which its decode began, so a video that changes while it is decoded is decoded again. Any other file
    there (of another shape or type, cut short, or no array at all) is decoded again. Each decode writes a temporary
    file of its own in the folder of ``out`` (``<out>.<pid>.<random>.tmp.npy``) and then moves it into place, so an
    interrupted decode never leaves a short cache behind and decodes of the same cache at the same time do not write
    one file. The temporary files of decodes whose process is gone (killed, or cut off by a power failure) are deleted
    by the next decode of ``out``. A bare file name goes in the current folder.
    """
    out = str(out)
    _remove_orphans(out)
    if os.path.exists(out):
        src = os.stat(_file_name(path))
        if os.stat(out).st_mtime_ns >= max(src.st_mtime_ns, src.st_ctime_ns) and _holds_luma(out, n, height, width):
            return
    if os.path.dirname(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
    # one yuv422p10le frame: the luma plane, then two chroma planes of half the width, rounded up for an odd width
    fs = (width + 2 * ((width + 1) // 2)) * height * 2
    tmp = f"{out}.{os.getpid()}.{secrets.token_hex(4)}.tmp.npy"
    try:
        arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint16, shape=(n, height, width))
        begun = os.stat(tmp).st_mtime_ns  # by the clock of the cache's disk, as the time of any file there
        # setpts restarts the timestamps after the cut; without it ffmpeg pads the gap with copies of the first frame
        cut = f"trim=start_frame={first},setpts=PTS-STARTPTS," if first else ""
        p = subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                _ffmpeg_name(path),
                "-map",
                f"0:{_VIDEO}",
                *_ANY_ERROR_RATE,
                "-vf",
                f"{cut}{_luma_filter(path)}",
                "-fps_mode",
                "passthrough",
                "-frames:v",
                str(n),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "yuv422p10le",
                "-",
            ],
            stdout=subprocess.PIPE,
            bufsize=fs * 2,
        )
        assert p.stdout is not None
        got = 0
        while got < n:
            b = p.stdout.read(fs)
            if len(b) < fs:
                break
            arr[got] = np.frombuffer(b, np.uint16)[: width * height].reshape(height, width)
            got += 1
        p.stdout.close()
        status = p.wait()
        arr.flush()
        del arr
        if got != n:
            raise RuntimeError(f"{path}: decoded {got} frames from {first}, expected {n}")
        if status:
            raise RuntimeError(f"ffmpeg failed decoding luma from {path}")
        os.utime(tmp, ns=(begun, begun))
        os.replace(tmp, out)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.remove(tmp)  # still there only when the decode failed


class StreamFrames:
    """A sequential ffmpeg decoder that looks like an (N, H, W, 3) tensor read in increasing frame order.

    Args:
        path: the video.
        n: number of frames in the file to expose (ffmpeg stops after them; frames past it are never read).
        width: frame width.
        height: frame height.
        first: the frame of the file that becomes index 0 (to resume part-way through a file).
        threads: decoder threads.

    """

    def __init__(
        self, path: str | os.PathLike, n: int, width: int, height: int, first: int = 0, threads: int = 8
    ) -> None:
        """Start the decoder."""
        self.shape = (n - first, height, width, 3)
        self.width, self.height, self.next = width, height, 0
        skip = ["-vf", f"trim=start_frame={first},setpts=PTS-STARTPTS"] if first else []
        self.p = subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-threads",
                str(threads),
                "-i",
                _ffmpeg_name(path),
                "-map",
                f"0:{_VIDEO}",
                *skip,
                "-fps_mode",
                "passthrough",
                "-frames:v",
                str(n - first),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb48le",
                "-",
            ],
            stdout=subprocess.PIPE,
            bufsize=width * height * 6 * 2,
        )

    def __len__(self) -> int:
        """Return the number of frames exposed."""
        return self.shape[0]

    def __getitem__(self, i: int) -> torch.Tensor:
        """Frame ``i`` as float32 RGB in 0..1, (H, W, 3). Frames must be requested in order, each once."""
        import torch

        if i != self.next:
            raise RuntimeError(f"frames must be read in order: asked {i}, next is {self.next}")
        fs = self.width * self.height * 6
        assert self.p.stdout is not None
        b = self.p.stdout.read(fs)
        if len(b) < fs:
            raise RuntimeError(f"decoder ended at frame {i}")
        self.next += 1
        return torch.from_numpy(
            np.frombuffer(b, np.uint16).reshape(self.height, self.width, 3).astype(np.float32) / 65535.0
        )

    def close(self) -> None:
        """Stop the decoder."""
        if self.p.stdout:
            self.p.stdout.close()
        self.p.wait()

    def __enter__(self) -> Self:
        """Return the reader; the decoder stops when the ``with`` block ends."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Stop the decoder."""
        self.close()


class SegmentWriter:
    """Encode frames into numbered segment files that are only kept once complete.

    Frames ``a .. b-1`` go to ``<a>-<b>.partial.mp4`` in ``seg_dir``; when the segment's last frame is written, its
    frame count is verified and it is renamed to ``<a>-<b>.mp4``. A crash therefore loses at most one segment.

    Args:
        seg_dir: folder for the segment files.
        width: frame width.
        height: frame height.
        fps: frame rate, e.g. "60000/1001".
        n: total frames in the video (the last segment ends there).
        seg_len: frames per segment.
        encoder: ffmpeg video encoder arguments (default: HEVC Main 10 on NVENC).
        log: where progress messages go.

    """

    def __init__(
        self,
        seg_dir: Path,
        width: int,
        height: int,
        fps: str,
        n: int,
        seg_len: int,
        encoder: Sequence[str] = NVENC_HEVC,
        log: Callable[[str], None] = print,
    ) -> None:
        """Prepare the writer (no encoder runs until the first frame arrives)."""
        self.dir, self.width, self.height, self.fps, self.n, self.len = seg_dir, width, height, fps, n, seg_len
        self.encoder, self.log = list(encoder), log
        self.enc: subprocess.Popen | None = None
        self.a = self.b = 0
        self.next: int | None = None  # a resumed run can start anywhere in the video
        self.tmp = seg_dir / "unused"

    def _open(self, t: int) -> None:
        self.a, self.b = t, min(t + self.len, self.n)
        self.tmp = self.dir / f"{self.a:06d}-{self.b:06d}.partial.mp4"
        self.enc = subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb48le",
                "-s",
                f"{self.width}x{self.height}",
                "-r",
                self.fps,
                "-i",
                "-",
                "-an",
                "-vf",
                TO_P010,
                *self.encoder,
                "-movflags",
                "+faststart",
                _ffmpeg_name(self.tmp, output=True),
            ],
            stdin=subprocess.PIPE,
        )

    def write(self, t: int, frame: torch.Tensor) -> None:
        """Encode frame ``t`` ((H, W, 3) float in 0..1). Frames must arrive in order.

        The first frame may be any frame from 0 through ``n - 1`` to resume a run. Subsequent frames must be
        consecutive across segment boundaries. After :meth:`abort`, restart at the dropped segment's first frame.
        Values outside 0..1 are clamped to it, as :func:`write_prores` does. The frame may be on any device, and may
        require grad: it is detached and taken to the CPU first.

        Raises:
            ValueError: "frame <t> holds values that are not finite (NaN or infinite)", if it does. Nothing of the frame
                is encoded, so its segment is never finished; leaving the ``with`` block drops it.
            RuntimeError: if ``t`` is outside the video or out of order, if a finished segment has the wrong frame
                count, or if the encoder fails ("encoder failed on <segment file>"). Leaving the ``with`` block drops
                the unfinished segment, even if the encoder exited before taking every frame.

        """
        if not 0 <= t < self.n:
            raise RuntimeError(f"frame {t} is outside a video of {self.n} frames")
        if self.next is not None and t != self.next:
            raise RuntimeError(f"segment writer expected frame {self.next}, got {t}")
        x = _encoder_frame(frame).numpy()
        if not np.isfinite(x).all():
            raise ValueError(f"frame {t} holds values that are not finite (NaN or infinite)")
        if self.enc is None:
            self._open(t)
        assert self.enc is not None
        assert self.enc.stdin is not None
        last = t + 1 == self.b
        try:
            self.enc.stdin.write((np.clip(x, 0, 1) * 65535.0 + 0.5).astype(np.uint16).tobytes())
            if last:
                self.enc.stdin.close()
        except BrokenPipeError:  # the encoder exited before it took every frame
            with contextlib.suppress(BrokenPipeError):  # bytes still buffered for an encoder that is gone
                self.enc.stdin.close()
            self.enc.wait()
            raise RuntimeError(f"encoder failed on {self.tmp}") from None
        self.next = t + 1
        if last:
            if self.enc.wait():
                raise RuntimeError(f"encoder failed on {self.tmp}")
            got = count_frames(self.tmp)
            if got != self.b - self.a:
                raise RuntimeError(f"{self.tmp}: {got} frames, expected {self.b - self.a}")
            os.replace(self.tmp, self.dir / f"{self.a:06d}-{self.b:06d}.mp4")
            self.enc = None
            self.log(f"  segment {self.a}-{self.b} saved")

    @property
    def busy(self) -> bool:
        """True while a segment is open (some of its frames are still to come)."""
        return self.enc is not None

    def abort(self) -> None:
        """Stop the open segment's encoder, if there is one, and delete its partial file; finished segments stay."""
        if self.enc is None:
            return
        self.enc.kill()
        self.enc.wait()
        if self.enc.stdin:
            with contextlib.suppress(BrokenPipeError):  # bytes still buffered for an encoder that is gone
                self.enc.stdin.close()
        self.tmp.unlink(missing_ok=True)
        self.enc = None
        self.next = self.a

    def __enter__(self) -> Self:
        """Return the writer; an unfinished segment is dropped when the ``with`` block ends."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Drop the open segment, if any (after the last frame there is none)."""
        self.abort()
