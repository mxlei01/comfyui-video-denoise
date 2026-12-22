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
import math
import os
import re
import secrets
import subprocess
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from operator import itemgetter
from pathlib import Path
from statistics import median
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
# of the streams it uses, and any other at the earliest of all its streams. Where the times of a stream it uses fall
# back, or go ahead by more than ten seconds, it moves all that follows in the file so that this stream goes on.
_JUMPING = frozenset(("mpegts", "mpeg", "hls", "ogg"))

# ffprobe where it decodes frames: with as many threads as ffmpeg takes by itself, and not with one.
_DECODING_FFPROBE = ("ffprobe", "-v", "error", "-threads", "0")

# How many packets, from a file's first keyframe on, probe decodes to find those that give no frame. The frames that
# need a picture from before a cut follow that keyframe directly, and H.264 and HEVC allow no more than 16 of them.
_START = 32

# By how many seconds the picture may end before or after its sound, for its rate to count as that of its frames.
_IN_STEP = 0.1

# How many gaps a video may have for its rate to be that of the frames between them, and not their average rate.
_FEW_GAPS = 3

# Frames more than this many seconds apart are not a slow stretch of the video but a jump: a recorder that paused, or
# recordings that were joined. In a transport stream, ffmpeg takes them for one as well.
_JUMP = 10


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


def _hides_frames(path: str | os.PathLike, *, reordered: bool) -> bool:
    """Return whether a packet at the video's start, or in its last group of pictures, is marked for discard.

    An MP4 or MOV that was cut without encoding marks the packets it keeps only for decoding. They come first, or right
    after the first keyframe if the video's frames are ``reordered`` (an open group of pictures, see :func:`_lost`). It
    hides its last frame if that has no duration. Its count and timing can agree all the same. Return True also where
    the first packet is no keyframe, as in a copy of a recording that begins between two of them.

    """
    spans = f"%+#{_START if reordered else 1},999999%"
    entries = ["-read_intervals", spans, "-show_entries", "packet=flags:packet_side_data=", "-of", "csv=p=0"]
    args = ["ffprobe", "-v", "error", "-select_streams", _VIDEO, *entries, _ffmpeg_name(path)]
    flags = subprocess.run(args, capture_output=True, text=True, check=False).stdout
    return "D" in flags or flags.startswith("_")


def _frame_rate(
    path: str | os.PathLike,
    stream: dict[str, Any],
    frames: int,
    seconds: Fraction,
    *,
    fields: bool = False,
    hidden: int = 0,
    matroska: bool = False,
) -> str:
    """Return the video's base rate if its frames keep it, else the rate they do keep, or their average rate.

    The base rate is the lowest that fits the time of every frame. Where frames come unevenly or some were dropped, as
    in many recordings of phones and screens, it is the rate of the stream's clock, such as 90000 a second, or the one
    that the frames would have without the gaps. It can be the rate of the fields of an interlaced video. At such a
    rate the frames do not last as long as the video, and the picture would end before the sound. ffprobe looks only at
    the start of the file, so the rate of a recording that gets faster later is too low, and the picture would end after
    the sound. Then go by the times of the frames, and also where the file states no length. A raw stream has no times,
    and ffprobe gives any of them an average of 25: then go by how long its packets last.

    Args:
        path: the video.
        stream: what ffprobe says of its base rate and its average rate.
        frames: how many frames it has.
        seconds: how long it is, or 0 if the file does not say.
        fields: whether it is H.264 whose packets can hold one field each, so that their times are not the frames'.
        hidden: how many packets hold no frame to show, as VP8 has them between the others.
        matroska: whether it is an MKV or a WebM, which do not say when a packet is decoded.

    """
    base, average = stream["r_frame_rate"], stream.get("avg_frame_rate", "0/0")
    if base.endswith("/0") or frames < 2:
        return base
    averaged, lasts, in_step = not average.startswith("0/"), frames / Fraction(base), min(_IN_STEP, seconds / 10)
    # The average can tell that the frames last longer, where ffprobe gets the length of a slow transport stream wrong.
    ends_early = max(seconds, frames / Fraction(average) if averaged else 0) - lasts > in_step
    ends_late = lasts - seconds > in_step
    if not fields and seconds and not ends_early and not ends_late:
        return base
    decoded, shown, lasting = _packet_times(path, matroska=matroska)
    if fields:
        decoded = shown = _first_times(path)
    rate = _rate_of(decoded, shown, Fraction(base), hidden)
    packets = frames if fields else len(lasting)
    # film can be shown for two and three fields in turn, so a frame can last two and a half steps in the mean
    if rate is None and packets and (halves := round(2 * sum(lasting) * Fraction(base) / packets)):
        rate = 2 * Fraction(base) / halves
    if rate is None:
        return average if averaged else base
    return f"{rate.numerator}/{rate.denominator}"


def _rate_of(decoded: Sequence[float], shown: Sequence[float], base: Fraction, hidden: int = 0) -> Fraction | None:
    """Return the rate of frames whose times are multiples of ``1 / base``, or None if the times do not tell.

    If most frames are the same step apart, take the rate that follows, provided that it keeps the picture in step with
    the sound over the whole length, or would do so but for a few gaps. Else take the average rate: a phone that goes
    from 30 frames a second to 24 has no gaps. Look at neighbours first, then at every second frame: film on an NTSC DVD
    shows its frames for two and three fields in turn.

    Args:
        decoded: when the frames are decoded, in seconds, in the order they are stored in. Frames that are shown
            steadily are decoded as steadily, in any order, and where two recordings were joined the time falls back
            only once. In a live recording, frames that arrived together share a time.
        shown: when they are shown.
        base: the video's base rate.
        hidden: how many of the packets hold no frame to show.

    """
    # The first frames are decoded some time before they are shown, and the last ones too. Some may lack that time.
    lasts = sum(_steps(decoded)) + max(shown, default=0) - max(decoded, default=0)
    lasts -= min(shown, default=0) - min(decoded, default=0)
    frames = len(shown) - 1 - hidden
    if lasts <= 0 or frames <= 0:
        return None
    in_step = min(_IN_STEP, lasts / 10)
    for apart in (1, 2):
        times = [b - a for a, b in zip(decoded, decoded[apart:], strict=False)]
        steps = [round(time * float(base)) for time in times]
        step, steady = max(Counter(steps).items(), key=itemgetter(1), default=(0, 0))
        if step > 0 and steady > len(steps) / 2:
            rate = base * apart / step
            # how much longer than at that rate the frames last that seem to keep it, each time counted ``apart`` times
            off = sum(time for time, n in zip(times, steps, strict=True) if n == step) / apart - steady / rate
            few_gaps = len(steps) - steady <= _FEW_GAPS and abs(off) <= in_step
            if few_gaps or abs(lasts - frames / rate) <= in_step:
                return rate
    return (frames / Fraction(lasts)).limit_denominator(1001) or Fraction(1, round(lasts / frames))


def _steps(times: Sequence[float]) -> list[float]:
    """Return how far each time is from the one before, as if the clock went on where it jumps: by the usual step.

    It falls back where recordings were joined, and goes ahead by more than ten seconds where a recorder paused, unless
    such pauses are usual, as in a slide show. The usual step is the median, without the frames that share a time. A
    fall by fewer than three such steps is no jump: ffprobe works out some times of an MPEG program stream, and can get
    one wrong by a frame or two, which the next steps make up for.

    """
    steps = [b - a for a, b in pairwise(times)]
    usual = median([step for step in steps if step > 0] or [0])
    return [step if -3 * usual < step <= max(_JUMP, 10 * usual) else usual for step in steps]


def _packet_times(path: str | os.PathLike, *, matroska: bool = False) -> tuple[list[float], list[float], list[float]]:
    """Return when the video's packets for display are decoded and shown, and how long they last, in seconds.

    The times are in the order of the packets in the file. An AVI does not say when a packet is shown, and an MPEG
    program stream says it of some packets only: then the time it is decoded at stands in. A ``matroska`` file does not
    say when packets are decoded, and what ffprobe works out for it can be wrong: then it is when they are shown, in
    order. In an MPEG program stream with H.264, many packets have neither time: then the others tell when they are
    decoded, and that stands in for when they are shown. A raw stream says neither of any packet.

    Begin with the first keyframe, and leave out the packets right after it that are shown before it: in a cut or a
    recording they give no frame (see :func:`_lost`), and ffmpeg can store them all under one time when it cuts.

    """
    entries = ["-show_entries", "packet=pts_time,dts_time,duration_time,flags:packet_side_data=", "-of", "csv=p=0"]
    args = ["ffprobe", "-v", "error", "-select_streams", _VIDEO, *entries, _ffmpeg_name(path)]
    decoded, shown, lasting, begins = [], [], [], -math.inf
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True) as process:
        assert process.stdout is not None
        for line in process.stdout:
            if "," not in line:  # ffprobe 5.1 prints an empty line for the side data of a transport stream's packet
                continue
            pts, dts, duration = (math.nan if value == "N/A" else float(value) for value in line.split(",")[:3])
            flags = line.split(",")[3]
            if "K" in flags and begins == -math.inf:
                decoded, shown, lasting, begins = [], [], [], pts
            if "D" in flags or (len(shown) < 2 and pts < begins):
                continue
            if not math.isnan(duration):
                lasting.append(duration)
            if not math.isnan(dts) or math.isnan(pts):
                decoded.append(dts)
            if not math.isnan(pts) or not math.isnan(dts):
                shown.append(dts if math.isnan(pts) else pts)
    if matroska or not decoded:
        # Where recordings were joined, put each in order by itself. One starts with a packet that is shown before all
        # of the last 17: within a recording, H.264 and HEVC store no more than 16 packets too early. The first 17 tell
        # nothing: if a file begins before zero, ffprobe gives no time for its first keyframe, which comes before them.
        starts = [i for i in range(17, len(shown)) if shown[i] < min(shown[i - 17 : i])]
        decoded = [time for a, b in pairwise([0, *starts, len(shown)]) for time in sorted(shown[a:b])]
    elif any(map(math.isnan, decoded)):
        decoded = shown = _evenly(decoded)
    return decoded, shown, lasting


def _evenly(times: Sequence[float]) -> list[float]:
    """Return the times from the first known one to the last, with the unknown ones (NaN) evenly between the others.

    If the clock jumps or the video pauses between two known times, the unknown ones follow the first of them at the
    usual step, so that the jump stays in one place and :func:`_steps` can see it.

    """
    known = [i for i, time in enumerate(times) if not math.isnan(time)]
    steps = [(times[b] - times[a]) / (b - a) for a, b in pairwise(known)]
    usual = median([step for step in steps if step > 0] or [0])
    even = []
    for (a, b), step in zip(pairwise(known), steps, strict=True):
        apart = usual if step < 0 else min(step, usual)
        even += [times[a] + apart * i for i in range(b - a)]
    return [*even, *(times[i] for i in known[-1:])]


def _first_times(path: str | os.PathLike) -> list[float]:
    """Return when the frames that the video's first packets give are shown, in seconds."""
    entries = ["-read_intervals", "%+#250", "-show_entries", "frame=best_effort_timestamp_time", "-of", "json"]
    args = [*_DECODING_FFPROBE, "-select_streams", _VIDEO, *entries, _ffmpeg_name(path)]
    data = json.loads(subprocess.run(args, capture_output=True, text=True, check=False).stdout or "{}")
    times = [frame.get("best_effort_timestamp_time") for frame in data.get("frames", [])]
    return [float(time) for time in times if time is not None]


def probe(path: str | os.PathLike) -> VideoInfo:
    """Read the first video stream's size, frame count and frame rate.

    The size is the one ffmpeg decodes to. It turns frames upright, so width and height are swapped for a stream rotated
    by 90 or 270 degrees. From 7.1 on it leaves out what the file marks as not to be shown (a clean aperture), rounded
    to whole samples of colour. ffprobe then lists that as cropped: take the size of the first frame.

    Count packets if the container's count is missing, disagrees with the timing or holds more than the frames shown. A
    cut copied from between keyframes can keep earlier packets for decoding without displaying their frames. Leave out
    the packets that give no frame (see :func:`_frames_given`).

    The rate is the stream's base rate, or a lower one where its frames do not keep that (see :func:`_frame_rate`).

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
            "-show_entries",
            "stream=width,height,nb_frames,r_frame_rate,avg_frame_rate,time_base,duration_ts"
            ",codec_name,field_order,has_b_frames"
            ":stream_side_data=rotation,crop_top,crop_bottom,crop_left,crop_right:format=format_name,duration",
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
    vp8, fields = s.get("codec_name") == "vp8", s.get("codec_name") == "h264" and s.get("field_order") != "progressive"
    # A count that may hold more than the frames shown: with an AVI's dropped frames, which it stores as empty chunks,
    # with VP8's hidden frames, and with a packet for each field.
    container, reordered = data["format"]["format_name"], bool(s.get("has_b_frames"))
    too_many = container == "avi" or vp8 or fields
    frames, lost = None if too_many else _reported_frames(s), 0
    # An MP4 can store the frames that a cut lost without a mark, mostly when it was made from an AVI or an MPEG program
    # stream. They follow the first keyframe directly.
    if frames is None or _hides_frames(path, reordered=reordered) or (reordered and _lost(path, 2)):
        frames, lost = _frames_given(path, hidden=vp8, fields=fields)
    width, height, sides = int(s["width"]), int(s["height"]), s.get("side_data_list", [])
    if any(round(d.get("rotation", 0)) % 180 == 90 for d in sides):
        width, height = height, width
    cropped = any(d.get(f"crop_{edge}") for d in sides for edge in ("top", "bottom", "left", "right"))
    if cropped or not width:  # ffprobe gives a size of 0 where it does not read enough of a transport stream
        width, height = _size_given(path) or (width, height)
    seconds = int(s.get("duration_ts", 0)) * Fraction(s["time_base"]) or Fraction(data["format"].get("duration", 0))
    rate = _frame_rate(
        path,
        s,
        frames,
        seconds,
        fields=fields and lost > 0,
        hidden=lost if vp8 else 0,
        matroska=container.startswith("matroska"),
    )
    return VideoInfo(width, height, frames, rate)


def _size_given(path: str | os.PathLike) -> tuple[int, int] | None:
    """Return the width and height of the first frame that ffmpeg gives for the video, or None if it gives none."""
    args = ["ffmpeg", "-v", "error", "-i", _ffmpeg_name(path), "-map", f"0:{_VIDEO}", "-frames:v", "1"]
    listed = subprocess.run([*args, "-f", "framecrc", "-"], capture_output=True, text=True, check=False).stdout
    size = re.search(r"^#dimensions 0: (\d+)x(\d+)$", listed, re.MULTILINE)
    return (int(size[1]), int(size[2])) if size else None


def count_frames(path: str | os.PathLike) -> int:
    """Count packets for display in the first video stream, or return -1 if ffprobe cannot count them.

    Read only packet flags, so a transport stream's program listing and rotation side data cannot add fields or
    duplicate a count. This also excludes packets marked for discard (D) without decoding a whole video just to
    verify a join. Stream the flags to keep memory use independent of the file's length. A cut can begin with packets
    that cannot be decoded, which this counts and :func:`probe` leaves out.

    """
    return _shown_packets(path)[0]


def _shown_packets(path: str | os.PathLike) -> tuple[int, int, bool]:
    """Return :func:`count_frames`' count, the packets before the first keyframe, and whether all are keyframes."""
    entries = ["-show_entries", "packet=flags:packet_side_data=", "-of", "default=nw=1:nk=1"]
    args = ["ffprobe", "-v", "error", "-select_streams", _VIDEO, *entries, _ffmpeg_name(path)]
    packets = shown = before = keyframes = 0
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as process:
        assert process.stdout is not None
        for flags in process.stdout:
            packets += 1
            keyframes += b"K" in flags
            before += not keyframes
            shown += b"D" not in flags
    if process.returncode or not shown:
        return -1, 0, False
    return shown, before if keyframes else 0, keyframes == packets


def _frames_given(path: str | os.PathLike, *, hidden: bool = False, fields: bool = False) -> tuple[int, int]:
    """Count the frames that ffmpeg gives for the video, and the packets that give none, decoding little of it.

    The first count is -1 if ffprobe cannot count them. The second leaves out the packets before the first keyframe if
    others can be ``hidden``.

    Read the flags of all packets, but decode only the start. Decode the whole file where packets give no frame after
    the start as well, or where ``hidden`` ones can come anywhere. Decode nothing where every packet is a keyframe, as
    in ProRes video, unless packets can hold one of the ``fields`` of a frame.

    """
    shown, before, keyframes_only = _shown_packets(path)
    if shown < 0 or (keyframes_only and not (hidden or fields)):
        return shown, 0
    lost = 0 if hidden else _lost(path, before + 2 * _START)
    if hidden or (lost and lost != _lost(path, before + _START)):
        lost = shown - (_decoded_frames(path) or shown)
    return shown - lost, max(0, lost - before) if hidden else lost


def _decoded_frames(path: str | os.PathLike) -> int:
    """Return how many frames ffmpeg gives for the video, by decoding all of it."""
    args = ["ffmpeg", "-v", "error", "-nostats", "-progress", "-", "-i", _ffmpeg_name(path), "-map", f"0:{_VIDEO}"]
    output = [*_ANY_ERROR_RATE, "-fps_mode", "passthrough", "-f", "null", "-"]
    progress = subprocess.run([*args, *output], capture_output=True, text=True, check=False).stdout
    return max((int(n) for n in re.findall(r"^frame=\s*(\d+)", progress, re.MULTILINE)), default=0)


def _lost(path: str | os.PathLike, packets: int) -> int:
    """Return how many packets for display give no frame, among the video's first ``packets``.

    A stream that was cut without encoding begins at a keyframe, but the frames right after it in the file can come
    before it in display order and need a picture from before the cut (an open group of pictures, as x265 makes them by
    default). A recording can begin between two keyframes. ffmpeg drops such frames. An MP4 or MOV cut marks them for
    discard; other containers do not. H.264 coded in fields has two packets for a frame. Where nothing can be decoded,
    return 0: reading the file then says what is wrong.

    """
    span = ["-read_intervals", f"%+#{packets}", "-count_frames"]
    entries = ["-show_entries", "stream=nb_read_frames:packet=flags:packet_side_data=", "-of", "json"]
    shown = decoded = 0
    # Several threads are faster, but with them ffprobe also leaves out the good frames next to a damaged one that is
    # among the last: if any are missing, count again with one.
    for threads in ("0", "1"):
        args = ["ffprobe", "-v", "error", "-threads", threads, "-select_streams", _VIDEO, *span, *entries]
        run = subprocess.run([*args, _ffmpeg_name(path)], capture_output=True, text=True, check=False)
        data = json.loads(run.stdout or "{}")
        shown = sum("D" not in packet["flags"] for packet in data.get("packets", []))
        decoded = sum(int(stream.get("nb_read_frames", 0)) for stream in data.get("streams", []))
        if decoded >= shown:
            return 0
    return shown - decoded if decoded else 0


def _sound_input(path: str | os.PathLike, *, tracks: int | None = None) -> tuple[list[str], float]:
    """Return ffmpeg's arguments for an input to read the sound of ``path`` from, and how late that starts, in seconds.

    That is counted from the video's first frame. It is negative where the sound starts first, as in many transport
    streams and in a fragmented MP4 with B-frames, and where the first packets give no frame, as in a cut or a recording
    (see :func:`_lost`).

    Use only the sound of the input. Where recordings were joined, the last packets of one can come after the first ones
    of the next. If ffmpeg used the picture as well, it could take each change between them for a jump of the clock (see
    :data:`_JUMPING`), and move the sound by seconds.

    To copy a track, and to know when it starts, ffmpeg must have read some of it. In a transport stream it can start
    late: then read on for it, by up to 200 megabytes and any number of seconds, and not by the 5 megabytes or 7 seconds
    that ffmpeg and ffprobe read by themselves. Read on only where a track needs it. In recordings that were joined,
    ffmpeg would also find the tracks that only a later one has. These move the start of the file if they start earlier,
    and end the copy in an error if they are empty.

    Args:
        path: the video.
        tracks: how many of its audio tracks are used, from the first on; None for all.

    """
    entries = "format=format_name,start_time:stream=index,codec_type,sample_rate,start_time"
    first = _first_frame(path, "best_effort_timestamp_time", 2 * _START)
    for reading in ([], ["-probesize", "200M", "-analyzeduration", "1000000M"]):
        args = ["ffprobe", "-v", "error", *reading, "-show_entries", entries, "-of", "json", _ffmpeg_name(path)]
        data = json.loads(subprocess.run(args, capture_output=True, check=True).stdout)
        kinds: dict[str | None, list[dict[str, Any]]] = {}
        for s in data["streams"]:  # ffprobe names no kind for some streams, such as the applications in a TV recording
            kinds.setdefault(s.get("codec_type"), []).append(s)
        sounds = kinds.get("audio", [])[:tracks]
        if not sounds or first is None:
            return ["-i", _ffmpeg_name(path)], 0.0
        jumps = not _JUMPING.isdisjoint(data["format"]["format_name"].split(","))
        starts = [float(s["start_time"]) for s in (sounds if jumps else [data["format"]]) if "start_time" in s]
        start, sound, lost = min(starts, default=0.0), None, 0.0
        if jumps:
            sound, lost = _first_sound(
                path, kinds["video"][0]["index"], {s["index"] for s in sounds}, float(first), reading
            )
        # Of a track that it has not read, ffprobe says no sample rate, or that it starts where the file does.
        if all(int(s.get("sample_rate", 0)) for s in sounds) and (sound is None or abs(sound - start) < 1):
            break
    return [*reading, "-i", _ffmpeg_name(path)], round(start - float(first) + lost, 6)


def _first_sound(
    path: str | os.PathLike, picture: int, sounds: Collection[int], first: float, reading: Sequence[str]
) -> tuple[float | None, float]:
    """Return when the first packet of sound is due by the file's clock, and how many seconds that has lost by then.

    Where recordings were joined, the clock starts again. If only a later one has sound, the time of that does not say
    how much picture comes before it. Read the packets up to it, and see which pictures are around it. In most files the
    clock has lost nothing.

    Args:
        path: the video.
        picture: the index of its video stream.
        sounds: the indices of the audio streams that are used.
        first: when its first frame is shown, from which on the clock can lose time.
        reading: how far ffprobe read the file to number its streams, as arguments. In joined recordings, it numbers
            them by the order in which it finds them.

    """
    entries = ["-show_entries", "packet=stream_index,dts_time:packet_side_data=", "-of", "csv=p=0"]
    times: list[float] = []
    sound, before = None, 0
    with subprocess.Popen(
        ["ffprobe", "-v", "error", *reading, *entries, _ffmpeg_name(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    ) as process:
        assert process.stdout is not None
        for line in process.stdout:
            index, time = f"{line.strip()},".split(",")[:2]
            if not index.isdigit() or time in ("", "N/A"):
                continue
            if int(index) == picture:
                times.append(float(time))
            elif sound is None and int(index) in sounds:
                sound, before = float(time), len(times)
            # The last pictures of a recording can come after the first sound of the next: look at some more.
            if sound is not None and len(times) >= before + 10:
                process.kill()
                break
    if sound is None or not times:
        return sound, 0.0

    def lost(time: float, since: int) -> float:
        """Return what the clock has lost at the first picture within a second of ``time``, or else the nearest."""
        at = min(range(since, len(times)), key=lambda i: max(1, abs(times[i] - time)))
        return times[0] + sum(_steps(times)[:at]) - times[at]

    return sound, lost(sound, max(0, before - 1)) - lost(first, 0)


def _first_frame(path: str | os.PathLike, entry: str, *packets_first: int) -> str | None:
    """Return what ffprobe says of the first frame that the video gives under ``entry``, or None if it says nothing.

    Decode as many packets as ``packets_first`` says, one number after the other, until they give a frame, and then
    more: a recording's first keyframe can be late.

    """
    for packets in (*packets_first, 32 * _START, None):
        span = ["-read_intervals", f"%+#{packets}"] if packets else []
        entries = [*span, "-show_entries", f"frame={entry}", "-of", "json"]
        args = [*_DECODING_FFPROBE, "-select_streams", _VIDEO, *entries, _ffmpeg_name(path)]
        frames = json.loads(subprocess.run(args, capture_output=True, check=False).stdout or "{}").get("frames")
        if frames:
            return frames[0].get(entry)
    return None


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
        ValueError: "the frames have <n> channels, not 3", if they are not RGB.
        RuntimeError: "ffmpeg failed writing <path>", if ffmpeg fails, also when it exits before it has taken every
            frame (as for a folder that does not exist; ffmpeg's own message is on stderr). Whatever happens, its
            input is closed and it is waited for.

    """
    import torch

    n, height, width, channels = frames.shape
    if channels != 3:
        raise ValueError(f"the frames have {channels} channels, not 3")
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
    be one that ffmpeg refuses to convert, such as YCgCo.

    After a first frame that is tagged as Rec.709, each later frame goes by its own tag, which differs where recordings
    were joined. There ffmpeg does take frames without a tag for BT.601.

    """
    matrix = _first_frame(path, "color_space", 1, 2 * _START)
    if matrix in _CONVERTED_MATRICES:
        return "scale=out_color_matrix=bt709:out_range=tv:flags=bicubic+accurate_rnd"
    if matrix == "bt709":
        return "scale=out_color_matrix=bt709:out_range=tv"
    # From 7.1 on, ffmpeg refuses frames with one of the other tags, such as YCgCo, whatever in_color_matrix says.
    retag = "" if matrix in (None, "unknown", "reserved", "gbr") else "setparams=colorspace=bt709,"
    return f"{retag}scale=in_color_matrix=bt709:out_color_matrix=bt709:out_range=tv"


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
            ValueError: "frame <t> has the shape <its shape>, not <the writer's>", or "frame <t> holds values that are
                not finite (NaN or infinite)". Nothing of the frame is encoded, so its segment is never finished;
                leaving the ``with`` block drops it.
            RuntimeError: if ``t`` is outside the video or out of order, if a finished segment has the wrong frame
                count, or if the encoder fails ("encoder failed on <segment file>"). Leaving the ``with`` block drops
                the unfinished segment, even if the encoder exited before taking every frame.

        """
        if not 0 <= t < self.n:
            raise RuntimeError(f"frame {t} is outside a video of {self.n} frames")
        if self.next is not None and t != self.next:
            raise RuntimeError(f"segment writer expected frame {self.next}, got {t}")
        if tuple(frame.shape) != (self.height, self.width, 3):
            raise ValueError(f"frame {t} has the shape {tuple(frame.shape)}, not {(self.height, self.width, 3)}")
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
