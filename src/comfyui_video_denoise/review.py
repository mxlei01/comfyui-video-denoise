"""Review videos for people: versions next to the original, labelled, frame-exact.

The reference panel should be what the viewer knows as "the original" for this footage: for graded footage that
is the graded render, never the camera file, whose colour pipeline differs.

Every input is retimed by frame index (``settb`` + ``setpts=N``) to one frame rate: the first input's, unless one is
given. Files written by ComfyUI use a 1/16000 time base with uneven frame durations; without the retiming, stacking
them next to other renders repeats or skips frames and puts the panels a frame apart.

Every panel plays from its own first frame (``Panel.first``): ``n`` frames of it in an excerpt, the rest of the file
in a whole-clip review. Excerpts are silent; a whole-clip review has the first panel's sound, if it has any, from the
same point (``first / fps`` seconds into the file) until its picture ends, or until the sound does if that is sooner.
A panel whose first frame is past the end of its file raises ValueError before anything is written, and so does an
``out`` that is one of the panels' files, under any spelling, before anything is read. Names reach ffmpeg and ffprobe
as :mod:`comfyui_video_denoise.video` hands them over, so a panel's file or an ``out`` named ``-a.mp4`` or ``a:1.mp4``
is read or written as that file.

The captions are drawn with the font file :func:`comfyui_video_denoise.config.caption_font` names
(``COMFYUI_VIDEO_DENOISE_FONT``), which is read each time; a review raises FileNotFoundError before anything is written
if there is no such file.

Videos are H.264 CRF 14 so the review encode does not hide the noise being judged.
"""

import os
import re
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from . import config
from .video import _ANY_ERROR_RATE, _VIDEO, _ffmpeg_name, _sound_input, check_output, probe

# The Rec.709 primaries and transfer, set on the frames of every review: the encoder takes them from there into the
# stream and the muxer into the container, whatever the inputs were tagged (from ffmpeg 7.1 on, an encode ignores the
# -color_primaries and -color_trc output options). The matrix and range stay output options (see _encoder), which tag
# them on every version; setting them on the frames instead would change how ffmpeg 6.1 converts an RGB input to the
# encoder's 4:2:0.
_TAG_PRIMARIES = "setparams=color_primaries=bt709:color_trc=bt709"


@dataclass(frozen=True)
class Panel:
    """One video in a review: its file, its caption and the frame in it where the window starts.

    Raises:
        ValueError: "<path>: the window cannot start at frame <first>, before frame 0", if ``first`` is negative.

    """

    path: Path
    label: str
    first: int = 0

    def __post_init__(self) -> None:
        """Refuse a window that starts before the file does, which ffmpeg would read from frame 0."""
        if self.first < 0:
            raise ValueError(f"{self.path}: the window cannot start at frame {self.first}, before frame 0")


def _encoder(fps: str) -> list[str]:
    """Return the H.264 output arguments for review videos: the Rec.709 matrix and limited range.

    :func:`_picture` gives the frames the Rec.709 primaries and transfer.

    """
    return [
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        "14",
        "-pix_fmt",
        "yuv420p",
        "-r",
        fps,
        "-colorspace",
        "bt709",
        "-color_range",
        "tv",
        "-movflags",
        "+faststart",
    ]


def _picture(graph: str) -> list[str]:
    """Return the arguments that run ``graph`` and map its picture, ``[v]``, with the Rec.709 primaries and transfer."""
    return ["-filter_complex", f"{graph};[v]{_TAG_PRIMARIES}[tagged]", "-map", "[tagged]"]


AUDIO = ["-c:a", "aac", "-b:a", "256k"]


def _quoted(value: str) -> str:
    r"""Return ``value`` quoted as the value of a filter's option, to be read as written.

    It is escaped for the two parsers it passes through: the filter's option parser reads ``\``, ``'`` and ``:``
    (and drops whitespace at either end of the value unless it is escaped), and the filter-graph parser, which sees
    the value in single quotes, only ``'``.

    """
    value = value.replace("\\", "\\\\").replace("'", "\\'").replace(":", "\\:")  # the option parser
    value = re.sub(r"^[ \t\n\r]+|[ \t\n\r]+$", lambda m: "".join("\\" + c for c in m[0]), value)  # ...and its trimming
    value = value.replace("'", "'\\''")  # the filter-graph parser: close the quotes, an escaped quote, open them again
    return f"'{value}'"


def font_file() -> Path:
    """Return the caption font, :func:`comfyui_video_denoise.config.caption_font`, once it is known to be a file.

    Raises:
        FileNotFoundError: if there is no file at that path; the message names the path and the variable to set.
        RuntimeError: if the path's leading ``~`` cannot be expanded; the message names the variable to set.

    """
    font = config.caption_font()
    if not os.path.isfile(font):  # unlike Path.is_file, never raises: a folder it may not search has no file either
        raise FileNotFoundError(f"no caption font file at {font}: set COMFYUI_VIDEO_DENOISE_FONT to a font file")
    return font


def caption(text: str, x: str = "14", y: str = "14", size: int = 34) -> str:
    r"""Return a drawtext filter that writes ``text`` in white on a translucent black box, in the caption font.

    ``text`` is drawn as written: it is escaped for each of the three parsers it passes through. Drawtext's text
    expansion reads ``\`` and ``%`` (``%{...}`` sequences); the filter's option parser and the filter-graph parser
    read it as :func:`_quoted` says. The font's path passes only those two, and is quoted the same way.

    Raises:
        FileNotFoundError: if the caption font is not a file (see :func:`font_file`).
        RuntimeError: if the font's path has a leading ``~`` that cannot be expanded.

    """
    text = text.replace("\\", "\\\\").replace("%", "\\%")  # drawtext's text expansion
    return (
        f"drawtext=fontfile={_quoted(str(font_file()))}:text={_quoted(text)}:x={x}:y={y}:fontsize={size}:"
        f"fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=10"
    )


def _ff(args: list[str], out: str | os.PathLike) -> None:
    """Run ffmpeg quietly with ``args``, writing the file ``out`` (overwriting it); raise if it fails."""
    subprocess.run(["ffmpeg", "-v", "error", *_ANY_ERROR_RATE, "-y", *args, _ffmpeg_name(out, output=True)], check=True)


def _has_audio(path: str | os.PathLike) -> bool:
    """Return whether ``path`` has an audio stream."""
    args = ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0"]
    return bool(subprocess.run([*args, _ffmpeg_name(path)], capture_output=True, text=True, check=True).stdout.strip())


def _rate(fps: str | None, panel: Panel) -> str:
    """Return ``fps``, or else the frame rate of ``panel``'s file as ffprobe reports it."""
    return fps if fps is not None else probe(panel.path).fps


def _centred_half(width: int, height: int) -> tuple[int, int, int, int]:
    """Return the default grid crop ``(w, h, x, y)`` for a frame: half its width and height, centred.

    The sides are rounded down to even numbers (at least 2): the grid is encoded as 4:2:0 video, which needs an even
    width and height, and with three columns or a single row an odd crop side would make the grid's side odd.

    """
    w, h = max(2, width // 4 * 2), max(2, height // 4 * 2)
    return w, h, (width - w) // 2, (height - h) // 2


def _played(panels: Sequence[Panel]) -> list[int] | None:
    """Return how many frames each panel plays from its first frame on; None if ffprobe cannot count a file's frames.

    Each file is read with ffprobe once.

    """
    counts = {path: probe(path).frames for path in dict.fromkeys(p.path for p in panels)}
    if min(counts.values()) <= 0:
        return None
    return [counts[p.path] - p.first for p in panels]


class _Window:
    """How every panel is cut, retimed and looped."""

    def __init__(self, n: int | None, loops: int, fps: str) -> None:
        if n and loops < 1:  # ffmpeg counts repetitions after the first play and treats -1 as forever
            raise ValueError(f"loops must be at least 1 for an excerpt, got {loops}")
        self.n, self.loops, self.fps = n, loops, fps
        f = Fraction(fps)
        self.retime = f"settb={f.denominator}/{f.numerator},setpts=N,"

    def source(self, i: int, p: Panel) -> tuple[list[str], str]:
        """Return the input arguments and the start of the filter chain for panel ``p``, the command's input ``i``.

        The chain takes the video's frames from ``p``'s first one on, ``n`` of them.

        Raises:
            ValueError: if ``p``'s first frame is past the end of its file, which would leave the panel empty.

        """
        if p.first:
            frames = probe(p.path).frames
            if p.first >= frames:
                raise ValueError(f"{p.path}: first frame {p.first} is past its last frame, {frames - 1}")
        pre = f"[{i}:{_VIDEO}]"
        if self.n:
            pre += f"trim=start_frame={p.first}:end_frame={p.first + self.n},"
        elif p.first:
            pre += f"trim=start_frame={p.first},"
        pre += self.retime
        if self.n:
            pre += f"loop=loop={self.loops - 1}:size={self.n}:start=0," + self.retime
        return ["-i", _ffmpeg_name(p.path)], pre

    def sound(self, p: Panel, *, tracks: int | None = None) -> tuple[list[str], str] | None:
        """Return the input arguments and the audio filter prefix for ``p``'s sound under whole clips, or None.

        Excerpts are silent, and so is a whole-clip review whose first panel ``p`` has no sound. Otherwise the
        sound starts where ``p``'s picture does, ``p.first`` frames (``p.first / fps`` seconds) into the file. The
        review uses the first ``tracks`` of the file's audio tracks, or all of them if that is None. It takes them from
        an input of their own (see :func:`~comfyui_video_denoise.video._sound_input`).

        """
        if self.n or not _has_audio(p.path):
            return None
        arguments, late = _sound_input(p.path, tracks=tracks)
        start = float(p.first / Fraction(self.fps)) - late
        # not PTS-STARTPTS, which would pull a sound that begins later than that to the start of the picture
        return arguments, f"atrim=start={start:.6f},asetpts=PTS-{start:.6f}/TB," if start else ""

    def end(self, frames: int) -> str:
        """Return the audio filter that ends the sound with a picture of ``frames`` frames, ``frames / fps`` seconds in.

        A sound that ends sooner is left as it is: the rest of the picture is silent.

        """
        return f"atrim=end={float(frames / Fraction(self.fps)):.6f}"

    def audio(self, panels: Sequence[Panel], *, longest: bool = False) -> tuple[list[str], list[str]]:
        """Return the input and the output arguments for the sound of the first panel (see :meth:`sound`), or ``-an``.

        The input comes after those of the ``panels``. The sound ends where the picture does (see :meth:`end`), which
        plays as long as the shortest of ``panels`` does from its first frame on, or as the longest with ``longest``. It
        is left whole if ffprobe cannot count the frames of a panel's file.

        """
        sound = self.sound(panels[0])
        if sound is None:
            return [], ["-an"]
        arguments, pre = sound
        played = _played(panels)
        if played is not None:
            pre += self.end(max(played) if longest else min(played))
        cut = ["-af", pre.rstrip(",")] if pre else []
        return arguments, ["-map", f"{len(panels)}:a", *cut, *AUDIO]


def side_by_side(
    panels: list[Panel],
    out: str | os.PathLike,
    *,
    width: int,
    height: int,
    n: int | None = None,
    loops: int = 3,
    fps: str | None = None,
) -> Path:
    """Write all panels next to each other, full frames, playing together; the first panel is the reference.

    Args:
        panels: the reference first, then the versions.
        out: the .mp4 to write.
        width: frame width of every panel.
        height: frame height.
        n: an excerpt length in frames (looped ``loops`` times, silent); None for whole clips with the first
            panel's sound, if it has any, which play until the shortest one ends.
        loops: how often an excerpt plays (at least 1).
        fps: frame rate of all inputs, e.g. ``"60000/1001"``; None takes the first panel's.

    Raises:
        ValueError: if there are fewer than two panels, or if ``out`` is one of the panels' files under any spelling
            ("<out> is one of the inputs, which it would replace"; see
            :func:`~comfyui_video_denoise.video.check_output`), before anything is read or written; if ``loops`` is
            below 1 for an excerpt, before anything is written.

    """
    if len(panels) < 2:
        raise ValueError(f"side_by_side takes at least two panels, the reference and a version; got {len(panels)}")
    check_output(out, [p.path for p in panels])
    fps = _rate(fps, panels[0])
    win = _Window(n, loops, fps)
    args, parts = [], []
    for i, p in enumerate(panels):
        ia, pre = win.source(i, p)
        args += ia
        parts.append(f"{pre}{caption(p.label)}[p{i}]")
    k = len(panels)
    boxes = ",".join(f"drawbox=x={j * width - 2}:y=0:w=4:h={height}:color=white@0.9:t=fill" for j in range(1, k))
    fc = ";".join(parts) + ";" + "".join(f"[p{i}]" for i in range(k)) + f"hstack=inputs={k}:shortest=1,{boxes}[v]"
    sound, audio = win.audio(panels)
    _ff([*args, *sound, *_picture(fc), *audio, *_encoder(fps)], out)
    return Path(out)


def ab(
    first: Panel,
    second: Panel,
    out: str | os.PathLike,
    *,
    n: int | None = None,
    loops: int = 3,
    fps: str | None = None,
) -> Path:
    """Write the reference, then the version, one after the other, each at its full size.

    Args:
        first: the reference, shown first.
        second: the version, shown second.
        out: the .mp4 to write.
        n: an excerpt length in frames (each looped ``loops`` times, silent); None for whole clips, both with the
            reference's sound, if it has any, each up to the end of its own picture.
        loops: how often each excerpt plays (at least 1).
        fps: frame rate of both inputs; None takes the reference's.

    Raises:
        ValueError: if ``out`` is the file of ``first`` or of ``second`` under any spelling ("<out> is one of the
            inputs, which it would replace"; see :func:`~comfyui_video_denoise.video.check_output`), before anything is
            read or written; if ``loops`` is below 1 for an excerpt, before anything is written.

    """
    check_output(out, [first.path, second.path])
    fps = _rate(fps, first)
    win = _Window(n, loops, fps)
    (ia, pa), (ib, pb) = win.source(0, first), win.source(1, second)
    sound = win.sound(first, tracks=1)  # the graph below takes the first track alone
    if sound is None:
        fc = f"{pa}{caption(first.label)}[a];{pb}{caption(second.label)}[b];[a][b]concat=n=2:v=1:a=0[v]"
        _ff([*ia, *ib, *_picture(fc), "-an", *_encoder(fps)], out)
    else:
        arguments, pre = sound
        played = _played([first, second])
        if played is None:  # a file's frames cannot be counted: the whole sound under each clip
            sounds = f"[2:a]{pre}asplit=2[s0][s1]"
        else:  # each clip's sound ends with its picture, so that the next clip follows at once
            sounds = f"[2:a]{pre}asplit=2[c0][c1];[c0]{win.end(played[0])}[s0];[c1]{win.end(played[1])}[s1]"
        fc = (
            f"{pa}{caption(first.label)}[a];{pb}{caption(second.label)}[b];"
            f"{sounds};[a][s0][b][s1]concat=n=2:v=1:a=1[v][au]"
        )
        _ff([*ia, *ib, *arguments, *_picture(fc), "-map", "[au]", *_encoder(fps), *AUDIO], out)
    return Path(out)


def split(
    first: Panel,
    second: Panel,
    out: str | os.PathLike,
    *,
    width: int,
    height: int,
    x: int | None = None,
    n: int | None = None,
    loops: int = 3,
    fps: str | None = None,
) -> Path:
    """Write one picture: the reference left of ``x``, the version right of it.

    Args:
        first: the reference, shown on the left.
        second: the version, shown on the right.
        out: the .mp4 to write.
        width: frame width of both panels.
        height: frame height.
        x: where the picture splits, in pixels from the left edge; None splits it at the middle, rounded down to
            an even column so that both halves keep an even width.
        n: an excerpt length in frames (looped ``loops`` times, silent); None for whole clips with the
            reference's sound, if it has any.
        loops: how often an excerpt plays (at least 1).
        fps: frame rate of both inputs; None takes the reference's.

    Raises:
        ValueError: if ``out`` is the file of ``first`` or of ``second`` under any spelling ("<out> is one of the
            inputs, which it would replace"; see :func:`~comfyui_video_denoise.video.check_output`), before anything is
            read or written; if ``loops`` is below 1 for an excerpt, before anything is written.

    """
    check_output(out, [first.path, second.path])
    if x is None:
        x = width // 4 * 2  # the middle, on an even column: 4:2:0 video needs even widths
    fps = _rate(fps, first)
    win = _Window(n, loops, fps)
    (ia, pa), (ib, pb) = win.source(0, first), win.source(1, second)
    fc = (
        f"{pa}crop={x}:{height}:0:0[l];{pb}crop={width - x}:{height}:{x}:0[r];[l][r]hstack=inputs=2,"
        f"drawbox=x={x - 2}:y=0:w=4:h={height}:color=white@0.9:t=fill,{caption(first.label)},"
        f"{caption(second.label, x='w-text_w-14')}[v]"
    )
    sound, audio = win.audio([first, second], longest=True)
    _ff([*ia, *ib, *sound, *_picture(fc), *audio, *_encoder(fps)], out)
    return Path(out)


def grid(
    panels: list[Panel],
    out: str | os.PathLike,
    *,
    cols: int | None = None,
    crop: tuple[int, int, int, int] | None = None,
    n: int | None = None,
    loops: int = 3,
    fps: str | None = None,
) -> Path:
    """Write 1:1 crops of every panel in a grid, row by row; the first panel is the reference.

    Args:
        panels: the reference first, then the versions, all of one frame size.
        out: the .mp4 to write.
        cols: columns (default: 2 for up to four panels, else 3); cells left over are black.
        crop: the region ``(w, h, x, y)`` in pixels; None takes half the frame's width and height (rounded down to
            even numbers, which 4:2:0 video needs), centred, with the frame size read from the first panel.
        n: an excerpt length in frames (looped ``loops`` times, silent); None for whole clips with the first
            panel's sound, if it has any, which play until the shortest one ends.
        loops: how often an excerpt plays (at least 1).
        fps: frame rate of all inputs; None takes the first panel's.

    Raises:
        ValueError: if there is no panel, or if ``out`` is one of the panels' files under any spelling ("<out> is one
            of the inputs, which it would replace"; see :func:`~comfyui_video_denoise.video.check_output`), before
            anything is read or written; if ``loops`` is below 1 for an excerpt, before anything is written.

    """
    if not panels:
        raise ValueError("grid takes at least one panel, the reference; got 0")
    check_output(out, [p.path for p in panels])
    if crop is None or fps is None:
        info = probe(panels[0].path)
        crop = crop if crop is not None else _centred_half(info.width, info.height)
        fps = fps if fps is not None else info.fps
    win = _Window(n, loops, fps)
    cols = cols or (2 if len(panels) <= 4 else 3)
    w, h, x, y = crop
    args, parts = [], []
    for i, p in enumerate(panels):
        ia, pre = win.source(i, p)
        args += ia
        parts.append(f"{pre}crop={w}:{h}:{x}:{y},{caption(p.label, size=26)}[p{i}]")
    k = len(panels)
    while k % cols:
        parts.append(f"color=black:s={w}x{h}:r={fps}[p{k}]")
        k += 1
    rows = []
    for r in range(k // cols):
        parts.append("".join(f"[p{r * cols + j}]" for j in range(cols)) + f"hstack=inputs={cols}:shortest=1[r{r}]")
        rows.append(f"[r{r}]")
    parts.append(
        "".join(rows) + (f"vstack=inputs={len(rows)}:shortest=1," if len(rows) > 1 else "") + "format=yuv420p[v]"
    )
    sound, audio = win.audio(panels)
    _ff([*args, *sound, *_picture(";".join(parts)), *audio, *_encoder(fps)], out)
    return Path(out)
