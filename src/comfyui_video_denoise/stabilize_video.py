"""Stabilize a whole video file: streaming, resumable, with the reference's audio copied in.

Frames are decoded, stabilized and encoded one at a time (only the ±radius window is kept), so clip length does
not matter. The video is encoded in segments of ``segment`` frames in ``<OUT name without .mp4>.segments/``. A
segment is kept only after its frame count has been verified, and running the same command again after an
interruption (a crash or power cut) continues after the last complete segment. Decoding restarts ``radius`` frames
earlier, so the first resumed frame sees the same neighbours as in an uninterrupted run. The folder records the
settings the segments were made with, and a fingerprint of SRC and of REF (the file size and a SHA-256 of the first
and the last mebibyte; not the path, so a moved or copied file is the same input), and a run with other settings or
other files stops instead of mixing them. An input that is not a local file (a URL, or another of ffmpeg's protocols
such as ``file:``) has no fingerprint and is not checked; a rerun that names a local input that way keeps the
fingerprint recorded before, for the reruns after it. At the end the segments are joined (stream copy) with the
reference's audio into ``<OUT name without .mp4>.partial.mp4``, its frame count is verified, and it is renamed to OUT.

In the segments folder, the run deletes only files of its own names (on a disk that ignores case, also in another letter
case): segments that are not part of the verified chain, partial segments and an old join list when it looks for the
chain, and its segments, join list and settings at the end. Any other entry (a file of another name, a sub-folder, a
link) stays as it is, and so does the folder then, as does a folder that is a link; the log says so. Otherwise the
folder is removed at the end. A SRC or REF that is one of the files in the folder or is the partial OUT, and a folder
name taken by something that is not a folder, are refused before anything is read or written (see
:func:`check_working_files`).

Names reach ffmpeg and ffprobe as :mod:`comfyui_video_denoise.video` hands them over, so a SRC, REF or OUT named
``-a.mp4`` or ``a:1.mp4``, and the files the run keeps next to such an OUT, are read or written as those files. The
join list names the segments so that ffmpeg reads them in the segments folder also when OUT's path holds ``#`` or
``?`` (see :func:`_join_entry`); an OUT whose path also holds a line break, which would end a line of that list, is
refused before anything is read or written.
"""

import hashlib
import json
import math
import numbers
import os
import re
import subprocess
import time
from collections.abc import Callable, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import torch

from .raft import load_raft
from .stabilize import FlowModel, check_flow_scale, stabilize_iter
from .video import (
    _VIDEO,
    BT709_TAGS,
    NVENC_HEVC,
    SegmentWriter,
    StreamFrames,
    VideoInfo,
    _ffmpeg_name,
    _picture_start,
    _reading,
    _same_file,
    check_output,
    count_frames,
    probe,
)

# A frame number as SegmentWriter writes it in a segment's name: six digits, and more, without a leading zero, from
# frame 1000000 on.
_NUMBER = r"(?:[0-9]{6}|[1-9][0-9]{6,})"
# A finished segment's name, matched whole: its first frame and the frame after its last.
_SEGMENT = re.compile(rf"({_NUMBER})-({_NUMBER})\.mp4")
# The names of the run's own files in the segments folder besides its settings, matched whole: segments, partial
# segments and the join list.
_WORKING = re.compile(rf"{_NUMBER}-{_NUMBER}(?:\.partial)?\.mp4|concat\.txt")
_SETTINGS = "settings.json"  # in the segments folder: the settings its segments were made with
_OWN_SETTINGS = (_SETTINGS, f"{_SETTINGS}.partial")  # the settings, and the file they are written through
_INPUTS = {"src": "SRC", "ref": "REF"}  # the input files whose fingerprints the settings hold, by key
_MIB = 1 << 20
# The weights divide by 2*sigma*sigma in single precision. Below this sigma that product is subnormal: less than the
# smallest normal single-precision number. A CPU still divides by it (down to about 1.9e-23, where it rounds to 0),
# but some GPU backends flush a subnormal to 0, and a pixel that matches exactly then gets the weight 0/0, NaN, and
# comes out black.
_LEAST_SIGMA = math.sqrt(torch.finfo(torch.float32).tiny / 2)


def segment_chain(seg_dir: Path, n: int) -> tuple[list[Path], int]:
    """Return the verified segments that join up from frame 0 and the frame they reach.

    The run's other files in ``seg_dir`` are deleted: segments that are not part of the chain (after a gap, or without
    their frames), partial segments and an old join list, by the names the run gives them (on a disk that ignores case,
    also in another letter case). The settings the segments were made with stay, and so does every entry of another name
    (a file, a sub-folder, a link), which the run did not make.
    """
    chain: list[Path] = []
    nxt = 0
    found = sorted((int(m[1]), int(m[2]), p) for p in seg_dir.iterdir() if (m := _SEGMENT.fullmatch(p.name)))
    for a, b, p in found:
        if a == nxt and b <= n and count_frames(p) == b - a:
            chain.append(p)
            nxt = b
    for p in _own_files(seg_dir):
        if p not in chain:
            p.unlink()
    return chain, nxt


def _opened_as(p: Path, name: str) -> bool:
    """Return whether the disk opens the entry ``p`` under ``name`` in its folder, as a disk that ignores case does."""
    try:
        return os.path.samestat(os.lstat(p), os.lstat(p.with_name(name)))
    except OSError:  # no entry of that name: the disk tells the two names apart
        return False


def _own_files(seg_dir: Path, also: tuple[str, ...] = ()) -> list[Path]:
    """Return the entries of ``seg_dir`` that the run opens under the names it gives its files there.

    Those are the names of segments and partial segments, numbered as SegmentWriter numbers them, the join list's and
    the names in ``also``. An entry whose name differs from one of them only in case counts too where the disk opens
    it under that name, as a disk that ignores case does; elsewhere it is another file.

    """
    entries = sorted(seg_dir.iterdir())
    names = {p.name for p in entries}
    own = []
    for p in entries:
        name = p.name.casefold()
        if (_WORKING.fullmatch(name) or name in also) and (
            name == p.name or (name not in names and _opened_as(p, name))
        ):
            own.append(p)
    return own


def _segments_folder(out: Path) -> Path:
    """Return the folder in which the run that writes ``out`` keeps its segments: ``<out without .mp4>.segments``."""
    return out.with_name(out.stem + ".segments")


def _partial(out: Path) -> Path:
    """Return the file the run writes ``out`` to until it is complete: ``<out without .mp4>.partial.mp4``."""
    return out.with_name(out.stem + ".partial" + out.suffix)


def _join_entry(segment: Path, lst: Path) -> str:
    """Return the line of the join list ``lst`` that names ``segment`` for ffmpeg's concat demuxer.

    The demuxer reads an entry relative to the list's name taken as a URL, in which ``?`` and ``#`` begin a query and
    a fragment: from a list ``a#b.segments/concat.txt`` it would read ``000000-000600.mp4`` in the folder above, not
    the segment. A list whose path holds either names each segment in the file protocol's spelling, ``file:PATH``,
    which the demuxer reads as it is; any other list names it by its bare name, which it reads in the list's folder.
    The entry is quoted, and a quote in it is closed, escaped and opened again. The demuxer reads the list line by
    line, so a ``file:PATH`` entry cannot hold a line break: :func:`check_working_files` refuses an OUT whose path
    would need one.

    """
    name = f"file:{segment}" if "?" in str(lst) or "#" in str(lst) else segment.name
    return "file '" + name.replace("'", "'\\''") + "'\n"


def check_working_files(src: str | os.PathLike, ref: str | os.PathLike, out: str | os.PathLike) -> None:
    """Check that the join list can name the segments of ``out``, and that the run's files are apart from SRC and REF.

    The run keeps its segments in the folder ``<out without .mp4>.segments``, which must be a folder or not exist yet,
    deletes files of its own names there, and writes OUT to ``<out without .mp4>.partial.mp4`` until it is complete.
    That folder's path may not hold a line break (LF or CR) together with ``#`` or ``?``: the list that joins the
    segments would then name each by that path (see :func:`_join_entry`), and ffmpeg reads the list line by line.
    Neither SRC nor REF may be one of the files in that folder, which the run could take for a segment or delete, nor
    the partial OUT, which the run would replace. The inputs are compared as
    :func:`~comfyui_video_denoise.video.check_output` compares them, by the files they are (``./NAME`` and a link are
    NAME, and so are ``file:NAME`` where nothing is named so and a hard link in the folder to NAME); an input that is
    not a local file, such as a URL, is not compared. A link in the folder counts only where it has one of the names
    the run gives its files there (such as ``settings.json.partial``, which the run writes through): the run leaves a
    link of another name, and what it points to, alone. Files in the folder's sub-folders, which the run does not
    touch, are not compared either.

    Args:
        src: the version to stabilize.
        ref: the original it was made from.
        out: the output .mp4.

    Raises:
        ValueError: "OUT <out> has both a line break and '#' or '?' in its path, so the list that joins its segments
            cannot name them: choose another OUT" (``out`` as :func:`repr` shows it; checked first); "<folder> is not
            a folder, and the run keeps the segments of OUT <out> there: move it, or choose another OUT"; "SRC <src> is
            <partial OUT>, the file the run writes OUT <out> to until it is complete: rename it, or choose another
            OUT"; "SRC <src> is <entry>, one of the files in <folder>, where the run keeps the segments of OUT <out>:
            move it out of that folder, or choose another OUT" (REF in its place where it is REF).

    """
    seg_dir, partial = _segments_folder(Path(out)), _partial(Path(out))
    if any(c in str(seg_dir) for c in "#?") and any(c in str(seg_dir) for c in "\n\r"):
        raise ValueError(
            f"OUT {os.fsdecode(out)!r} has both a line break and '#' or '?' in its path, so the list that joins its "
            "segments cannot name them: choose another OUT"
        )
    if os.path.lexists(seg_dir) and not seg_dir.is_dir():  # a file, or a link to anything but a folder
        raise ValueError(
            f"{seg_dir} is not a folder, and the run keeps the segments of OUT {out} there: move it, or choose "
            "another OUT"
        )
    entries = []
    if seg_dir.is_dir():
        own = _own_files(seg_dir, _OWN_SETTINGS)
        entries = [p for p in sorted(seg_dir.iterdir()) if p in own or not p.is_symlink()]
    for name, path in (("SRC", src), ("REF", ref)):
        if _same_file(path, partial):
            raise ValueError(
                f"{name} {path} is {partial}, the file the run writes OUT {out} to until it is complete: rename it, "
                "or choose another OUT"
            )
        entry = next((p for p in entries if _same_file(path, p)), None)
        if entry is not None:
            raise ValueError(
                f"{name} {path} is {entry}, one of the files in {seg_dir}, where the run keeps the segments of OUT "
                f"{out}: move it out of that folder, or choose another OUT"
            )


def _remove_working_files(seg_dir: Path, log: Callable[[str], None]) -> None:
    """Delete the finished run's own files in ``seg_dir``, and the folder if nothing else is in it.

    Its own files are the segments, the join list and the settings, by the names the run gives them (see
    :func:`_own_files`). Every other entry stays, and so does the folder then, as does a folder that is a link, which
    the run did not make; the log says so in one line.

    """
    for p in _own_files(seg_dir, _OWN_SETTINGS):
        p.unlink()
    if seg_dir.is_symlink():
        log(f"  {seg_dir} stays: it is a link, which the run did not make")
    elif any(seg_dir.iterdir()):
        log(f"  {seg_dir} stays: it holds other files than the run's")
    else:
        seg_dir.rmdir()


def _fingerprint(path: str | os.PathLike) -> dict[str, Any] | None:
    """Return what tells the input file ``path`` from another: its size and a SHA-256 of its first and last mebibyte.

    The rest of the file is not read, so a large file costs no more than a small one. Neither the path nor the
    modification time counts: a file that was moved or copied is the same input. An input that is not a file here
    (ffmpeg also reads URLs and its other protocols, such as ``file:``) has no fingerprint, None, and is not
    checked.

    """
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        digest = hashlib.sha256(f.read(_MIB))
        f.seek(max(_MIB, size - _MIB))  # a file of up to 2 MiB is hashed whole, once
        digest.update(f.read(_MIB))
    return {"size": size, "sha256": digest.hexdigest()}


def _record_settings(seg_dir: Path, settings: dict[str, Any]) -> None:
    """Write the run's settings into ``seg_dir``, after checking that its segments were made with the same ones.

    The input files' fingerprints (``src`` and ``ref`` in ``settings``) are compared only where both the folder and
    this run have one; an input that is not a local file has none. Where the folder has none, the run resumes
    without that check and records its own; where this run's input has none, the folder's is kept, and the runs
    after this one are checked against it. The frame rate, which follows from ``src`` by this version's rules, is
    compared where the folder has one: 0.1.1 and earlier recorded none.

    Raises:
        ValueError: naming each setting, and each input file, that differs, if ``seg_dir`` holds segments made with
            other settings or from other files.

    """
    path = seg_dir / _SETTINGS
    if path.exists() and any(_SEGMENT.fullmatch(p.name) for p in seg_dir.iterdir()):
        old = json.loads(path.read_text())
        changed = []
        for k, v in settings.items():
            if k in _INPUTS:
                if old.get(k) and v and old[k] != v:  # named, without the hashes, which would tell the reader nothing
                    changed.append(f"{_INPUTS[k]} is not the file they were made from")
            elif old.get(k) != v and (k != "fps" or k in old):
                changed.append(f"{k} {old.get(k)!r} (now {v!r})")
        if changed:
            raise ValueError(
                f"{seg_dir} holds segments made with other settings: {', '.join(changed)}. Run with the same "
                "settings and files to continue, or delete the folder to start again"
            )
        settings = {**settings, **{k: old[k] for k in _INPUTS if old.get(k) and not settings.get(k)}}
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(settings))
    os.replace(tmp, path)  # a power cut leaves the old file or the new one, never half of one


def _json_number(x: float) -> float:
    """Return the number ``x`` as JSON can write it: Python's own numbers as they are, others (NumPy's) as int or float.

    The json module writes ints and floats, kinds of them included (such as NumPy's float64), but no other number: a
    NumPy integer or float32 stops it.

    """
    if isinstance(x, (int, float)):
        return x
    return int(x) if isinstance(x, numbers.Integral) else float(x)


def _check_settings(radius: int, sigma: float, segment: int, max_frames: int, torch_threads: int) -> None:
    """Check the settings of :func:`stabilize_video` that no run could work with.

    Raises:
        ValueError: naming the first setting that is out of range and its value: ``radius``, ``segment`` or
            ``torch_threads`` that is not an integer of at least 1, ``max_frames`` that is not an integer of at least
            0, or ``sigma`` that is not a finite number above 0, or so small that ``2 * sigma * sigma`` underflows in
            single precision (below about 7.7e-20).

    """
    for name, value, least in [
        ("radius", radius, 1),
        ("segment", segment, 1),
        ("max_frames", max_frames, 0),
        ("torch_threads", torch_threads, 1),
    ]:
        if not isinstance(value, numbers.Integral) or value < least:
            raise ValueError(f"{name} must be an integer of at least {least}, got {value!r}")
    if not isinstance(sigma, numbers.Real) or not 0 < sigma < math.inf:  # NaN fails both comparisons
        raise ValueError(f"sigma must be a finite number above 0, got {sigma!r}")
    if sigma < _LEAST_SIGMA:
        raise ValueError(
            f"sigma {sigma!r} is too small: below about {_LEAST_SIGMA:.2g}, 2*sigma*sigma underflows in single "
            "precision and the weights can come out NaN, which makes the frames black"
        )


def check_inputs(src: VideoInfo, ref: VideoInfo) -> None:
    """Check that SRC and REF, as :func:`~comfyui_video_denoise.video.probe` read them, have one frame size and length.

    Args:
        src: what ``probe`` gave for SRC.
        ref: what ``probe`` gave for REF.

    Raises:
        ValueError: "SRC has no frames that ffprobe can count" (or REF); "SRC <width>x<height> <n> frames does not match
            REF <width>x<height> <n> frames", if they differ.

    """
    for name, info in (("SRC", src), ("REF", ref)):
        if info.frames < 1:
            raise ValueError(f"{name} has no frames that ffprobe can count")
    if (src.width, src.height, src.frames) != (ref.width, ref.height, ref.frames):
        raise ValueError(
            f"SRC {src.width}x{src.height} {src.frames} frames does not match "
            f"REF {ref.width}x{ref.height} {ref.frames} frames"
        )


def stabilize_video(
    src: str | os.PathLike,
    ref: str | os.PathLike,
    out: str | os.PathLike,
    *,
    radius: int = 6,
    sigma: float = 3.0,
    flow_scale: float = 0.5,
    segment: int = 600,
    max_frames: int = 0,
    device: str = "cuda",
    raft: FlowModel | None = None,
    torch_threads: int = 4,
    encoder: Sequence[str] = NVENC_HEVC,
    log: Callable[[str], None] = print,
) -> Path:
    """Stabilize ``src`` with motion read from ``ref`` and write ``out`` with ``ref``'s audio.

    Args:
        src: the version to stabilize, e.g. a noise-reduced render.
        ref: the original it was made from (same frames); motion and mismatch are measured on it and its audio
            stream is copied unchanged.
        out: the output .mp4 (HEVC Main 10 on NVENC by default, at a variable bitrate that aims at 80 Mbps;
            Rec.709 tags).
        radius: neighbours on each side.
        sigma: mismatch tolerance in 8-bit levels.
        flow_scale: resolution at which RAFT runs, relative to the frames: more than 0, at most 1 (the command and
            the ComfyUI node take 0.25 to 1). Lower is faster and needs less GPU memory; higher follows the motion
            more precisely.
        segment: frames per resumable segment.
        max_frames: process only the first N frames and cut longer audio to match at an audio packet boundary.
            0 processes every frame and keeps the whole audio stream.
        device: where the maths runs.
        raft: an already loaded RAFT model (loaded from the model folder when None).
        torch_threads: torch's CPU threads, set with ``torch.set_num_threads`` for the whole process. The heavy work
            runs on the GPU and the CPU side only feeds it, so a few threads are enough; give more when ``device``
            is the CPU.
        encoder: ffmpeg video encoder arguments for the segments.
        log: where progress messages go.

    Returns:
        The output path.

    Raises:
        ValueError: if ``flow_scale`` is not more than 0 and at most 1, if ``radius``, ``segment`` or
            ``torch_threads`` is not an integer of at least 1, ``max_frames`` not one of at least 0 or ``sigma`` not
            a finite number of at least about 7.7e-20, if ``out`` does not end in .mp4 or is ``src`` or ``ref``
            (see :func:`~comfyui_video_denoise.video.check_output`), if ``out``'s path holds a line break together
            with ``#`` or ``?``, if the name of ``out``'s segments folder is taken by something that is not a folder,
            or ``src`` or ``ref`` is one of the files in that folder or the file ``out`` is written to until it is
            complete (see :func:`check_working_files`; all checked before anything is read or written), if ffprobe
            cannot read ``src`` or ``ref`` or finds no video stream in it (see
            :func:`~comfyui_video_denoise.video.probe`), if ``src`` and ``ref`` differ in frame size or length (see
            :func:`check_inputs`), or if the segments of an interrupted run were made with another ``radius``,
            ``sigma``, ``flow_scale``, ``max_frames`` or ``encoder``, or from another ``src`` or ``ref`` file ("SRC is
            not the file they were made from"; see the module docstring).

    """
    check_flow_scale(flow_scale)
    _check_settings(radius, sigma, segment, max_frames, torch_threads)
    check_output(out, (src, ref), suffix=".mp4")
    check_working_files(src, ref, out)
    torch.set_num_threads(torch_threads)
    info = probe(src)
    check_inputs(info, probe(ref))
    n = min(info.frames, max_frames) if max_frames else info.frames
    settings = {
        "radius": _json_number(radius),
        "sigma": _json_number(sigma),
        "flow_scale": _json_number(flow_scale),
        "frames": _json_number(n),
        "fps": info.fps,
        "encoder": list(encoder),
    }
    settings.update(src=_fingerprint(src), ref=_fingerprint(ref))  # read before anything is written
    out = Path(out)
    seg_dir = _segments_folder(out)
    seg_dir.mkdir(exist_ok=True)
    _record_settings(seg_dir, settings)
    chain, start = segment_chain(seg_dir, n)
    t0 = time.time()
    if start < n:
        if start:
            log(f"  resuming at frame {start} ({len(chain)} segments already done)")
        raft = raft if raft is not None else load_raft(device)
        first = max(0, start - radius)  # context frames before the resume point
        done = 0
        # On an error the decoders stop and the unfinished segment is dropped; finished segments stay for a rerun.
        with (
            StreamFrames(src, n, info.width, info.height, first) as s_frames,
            StreamFrames(ref, n, info.width, info.height, first) as r_frames,
            SegmentWriter(seg_dir, info.width, info.height, info.fps, n, segment, encoder, log) as writer,
        ):
            for i, frame in stabilize_iter(
                s_frames, r_frames, raft, radius=radius, sigma=sigma, flow_scale=flow_scale, device=device
            ):
                t = i + first
                if t < start:
                    continue
                writer.write(t, frame)
                done += 1
                if (t + 1) % 200 == 0 or t + 1 == n:
                    rate = done / (time.time() - t0)
                    log(f"  {t + 1}/{n} frames  {rate:.2f} fps  eta {(n - t - 1) / max(rate, 1e-6) / 60:.0f} min")
        chain, start = segment_chain(seg_dir, n)
        if start != n:
            raise RuntimeError(f"segments reach frame {start}, expected {n}")
    lst = seg_dir / "concat.txt"
    lst.write_bytes(os.fsencode("".join(_join_entry(p, lst) for p in chain)))  # in the encoding of file names
    tmp = _partial(out)
    reading = _reading(ref)
    late, jumps = _picture_start(ref, reading=reading)
    r = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            _ffmpeg_name(lst),
            # Limit only REF. With -shortest a short audio track also cuts frames from the joined video.
            *(["-t", f"{float(n / Fraction(info.fps)):.6f}"] if max_frames else []),
            # OUT's picture starts at 0: start the sound as much sooner as REF's first frame is after the file's start.
            # Where times may jump, ffmpeg takes a step of more than 10 seconds for a jump, this one too.
            *(["-dts_delta_threshold", f"{10 + late:.0f}"] if late > 9 else []),
            *(["-itsoffset", f"{-late:.6f}"] if late else []),
            *reading,
            "-i",
            _ffmpeg_name(ref),
            "-map",
            "0:v",
            "-map",
            "1:a?",
            "-dn",
            "-c",
            "copy",
            "-tag:v",
            "hvc1",
            *BT709_TAGS,
            "-movflags",
            "+faststart",
            _ffmpeg_name(tmp, output=True),
            # Where times may jump, ffmpeg would start REF at its sound: use its picture as well. Use all of it: a sound
            # that starts more than 10 seconds after the last packet used is taken for a jump, and moved to that packet.
            *(["-map", f"1:{_VIDEO}", "-c", "copy", "-f", "null", "-"] if jumps else []),
        ],
        check=False,
    )
    if r.returncode:
        raise RuntimeError("joining the segments failed")
    got = count_frames(tmp)
    if got != n:
        raise RuntimeError(f"{tmp}: {got} frames, expected {n} - left as .partial")
    os.replace(tmp, out)
    _remove_working_files(seg_dir, log)
    log(f"done: {out} ({n} frames, {(time.time() - t0) / 60:.1f} min this run)")
    return out
