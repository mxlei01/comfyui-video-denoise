"""Test the noise metrics and the review videos on small synthetic clips."""

import contextlib
import importlib.machinery
import io
import multiprocessing
import multiprocessing.context
import multiprocessing.spawn
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import types
import zipfile
from collections.abc import Callable, Collection, Generator
from concurrent.futures import CancelledError, Future, ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, NoReturn

import cv2
import numpy as np
import pytest
import torch
from conftest import (
    REC709,
    REC709_FRAME,
    colr_full_range,
    colr_tags,
    ffprobe_streams,
    frame_tags,
    needs_ffmpeg,
    needs_font,
    noisy_static,
    tag_srgb,
    tone_starts,
    two_recordings,
    with_tone,
)

from comfyui_video_denoise import config, metrics, review
from comfyui_video_denoise.metrics import (
    METRICS,
    Source,
    cache_name,
    check_sizes,
    default_workers,
    evaluate,
    report,
    rstd,
    table,
)
from comfyui_video_denoise.video import VideoInfo, probe, read_frames, write_prores

pytestmark = needs_ffmpeg


def _flat(path: Path, level: float, width: int, height: int) -> review.Panel:
    """Write four frames of flat grey ``level`` (0..1) at 25 fps; return them as a panel captioned by the file name."""
    write_prores(torch.full((4, height, width, 3), level), path, "25/1")
    return review.Panel(path, path.stem.upper())


def _gradient(path: Path, width: int, height: int) -> review.Panel:
    """Write four frames at 25 fps whose red rises from 0 to 1 left to right and whose green rises top to bottom."""
    yy, xx = torch.meshgrid(torch.linspace(0, 1, height), torch.linspace(0, 1, width), indexing="ij")
    pic = torch.stack([xx, yy, torch.full_like(xx, 0.5)], -1)
    write_prores(pic.expand(4, -1, -1, -1).contiguous(), path, "25/1")
    return review.Panel(path, "G")


def _level(t: int) -> float:
    """Return the grey level of frame ``t`` of a :func:`_ramp` clip."""
    return 0.1 + 0.8 * t / 9


def _ramp(path: Path, width: int, height: int) -> review.Panel:
    """Write ten frames of flat grey at 25 fps whose level tells the frame number (:func:`_level`); return a panel."""
    levels = torch.tensor([_level(t) for t in range(10)])
    write_prores(levels.view(10, 1, 1, 1).expand(10, height, width, 3).contiguous(), path, "25/1")
    return review.Panel(path, path.stem.upper())


def _noisy(path: Path, pic: torch.Tensor, sigma: float | torch.Tensor, seed: int, n: int) -> Source:
    """Write ``n`` frames of ``pic`` with new Gaussian noise of std ``sigma`` in each, at 25 fps; return a source."""
    g = torch.Generator().manual_seed(seed)
    write_prores((pic + sigma * torch.randn(n, *pic.shape, generator=g)).clamp(0, 1), path, "25/1")
    return Source(path)


def _with_late_tone(src: Path, dst: Path, start: float) -> Path:
    """Copy ``src``'s video to ``dst`` with PCM sound that is silent until ``start`` seconds, then a 440 Hz tone.

    Returns:
        ``dst``.

    """
    tone = ["-f", "lavfi", "-i", f"aevalsrc='if(gte(t,{start}),0.5*sin(2*PI*440*t),0)':s=48000:d=5"]
    remux = ["-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "pcm_s16le", "-shortest"]
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), *tone, *remux, str(dst)], check=True)
    return dst


def _pcm(path: Path) -> np.ndarray:
    """Return the sound of ``path`` as mono samples at 48 kHz, full scale being 1."""
    args = ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a", "-ac", "1", "-ar", "48000", "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(args, capture_output=True, check=True).stdout, np.float32)


def _sound_onset(path: Path) -> float:
    """Return the time in seconds at which the sound of ``path`` first gets louder than a tenth of full scale."""
    return int(np.argmax(np.abs(_pcm(path)) > 0.1)) / 48000


def _loudness(path: Path, start: float, end: float) -> float:
    """Return the RMS level of the sound of ``path`` between ``start`` and ``end`` seconds, full scale being 1."""
    part = _pcm(path)[round(start * 48000) : round(end * 48000)].astype(np.float64)
    return float(np.sqrt(np.mean(np.square(part))))


def _box_columns(frame: torch.Tensor, cols: slice) -> int:
    """Count the columns in ``cols`` darkened by a caption box: on a light picture, rows 6-11 are box above the text."""
    return int((frame[6:12, cols].mean(dim=(0, 2)) < 0.5).sum())


def test_rstd_matches_the_standard_deviation_of_gaussian_noise() -> None:
    """Check the robust standard deviation on Gaussian noise, which an offset leaves alone, and on too few samples."""
    x = np.random.default_rng(0).normal(0, 2.0, 100_000)
    assert abs(rstd(x) - 2.0) < 0.05
    assert rstd(x + 10.0) == pytest.approx(rstd(x))  # the spread around the median: a brightness step is no noise
    assert np.isnan(rstd(np.zeros(10)))


@pytest.mark.parametrize(
    ("usable", "cpus", "workers"),
    [(2, 200, 1), (16, 200, 4), (96, 200, 24), (200, 200, 48), (None, None, 1), (None, 16, 4), (None, 200, 48)],
)
def test_default_workers_is_a_quarter_of_the_usable_cpus_at_most_48(
    monkeypatch: pytest.MonkeyPatch, usable: int | None, cpus: int | None, workers: int
) -> None:
    """Check the default number of measuring processes for a few CPU affinities, and without one, on CPU counts."""
    monkeypatch.setattr(os, "cpu_count", lambda: cpus)
    if usable is None:  # a platform that cannot tell the CPUs a process may use (macOS, Windows)
        monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    else:  # a process pinned to ``usable`` of the machine's CPUs, as with taskset
        monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(usable)), raising=False)
    assert default_workers() == workers


def test_metric_workers_run_opencv_on_one_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check each worker requests one OpenCV thread, including on backends that ignore thread queries."""
    monkeypatch.setattr(metrics, "_G", {})
    thread_counts: list[int] = []
    monkeypatch.setattr(cv2, "setNumThreads", thread_counts.append)
    metrics._init({}, None, 64, 48, 0)
    assert thread_counts == [1]


def test_cache_name_changes_with_the_window_and_the_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that each window of a file gets its own luma cache, and so does a file with another inode, size or time.

    A cache format of another number gets a name of its own as well. The same file on a disk that was mounted again,
    which can have another device number then, does not.

    """
    clip = tmp_path / "clip.mov"
    clip.write_bytes(b"0" * 10)  # the cache name needs only file metadata
    names = {cache_name(Source(clip), 6), cache_name(Source(clip, 2), 6), cache_name(Source(clip), 4)}
    assert len(names) == 3
    assert cache_name(Source(clip, 2), 6) in names  # the same window again finds its cache
    with monkeypatch.context() as m:
        m.setattr(metrics, "_CACHE_FORMAT", metrics._CACHE_FORMAT + 1)
        assert cache_name(Source(clip), 6) not in names
    stat = Path.stat

    def mounted_again(path: Path, *, follow_symlinks: bool = True) -> types.SimpleNamespace:
        """Return the file's state with the device number that another mount of its disk could give it."""
        s = stat(path, follow_symlinks=follow_symlinks)
        same = {k: getattr(s, k) for k in ("st_mode", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")}
        return types.SimpleNamespace(st_dev=s.st_dev + 1, **same)

    with monkeypatch.context() as m:
        m.setattr(Path, "stat", mounted_again)
        assert cache_name(Source(clip), 6) in names
    other = tmp_path / "other.mov"
    shutil.copy2(clip, other)
    other.replace(clip)  # another file of the same size and time moved over it
    assert cache_name(Source(clip), 6) not in names
    names.add(cache_name(Source(clip), 6))
    os.utime(clip, ns=(0, 0))  # as an older video of the same size copied over it with its times
    assert cache_name(Source(clip), 6) not in names
    names.add(cache_name(Source(clip), 6))
    clip.write_bytes(b"0" * 11)
    os.utime(clip, ns=(0, 0))  # only the size is another
    assert cache_name(Source(clip), 6) not in names


def test_cache_name_takes_a_file_name_in_another_encoding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check a name that is not UTF-8, which Linux allows and macOS does not, so the file's state is a stand-in."""
    state = tmp_path.stat()
    monkeypatch.setattr(Path, "stat", lambda path, *, follow_symlinks=True: state)
    assert cache_name(Source(tmp_path / os.fsdecode(b"caf\xe9.mov")), 6).startswith(os.fsdecode(b"caf\xe9-"))


@pytest.mark.parametrize("move", [False, True], ids=["copied", "moved"])
def test_evaluate_redecodes_a_same_size_copy_with_an_old_timestamp(tmp_path: Path, move: bool) -> None:
    """Check that a video copied or moved over another of the same size and modification time is decoded again."""
    base, version = tmp_path / "base.avi", tmp_path / "version.avi"
    for path, colour in ((base, "black"), (version, "white")):
        video = ["-f", "lavfi", "-i", f"color=c={colour}:s=128x96:r=25", "-frames:v", "4"]
        subprocess.run(["ffmpeg", "-v", "error", *video, "-c:v", "rawvideo", str(path)], check=True)
    shutil.copystat(base, version)
    assert base.stat().st_size == version.stat().st_size
    sources = {"base": Source(base), "version": Source(version)}
    copy = Path(shutil.copy2(base, tmp_path / "copy.avi"))  # made before the caches

    def drift() -> float:
        """Measure the version against the base using the same cache directory on both runs."""
        res = evaluate(sources, n=4, width=128, height=96, cache_dir=tmp_path / "cache", workers=1)
        return res["summary"]["version"]["all"]["drift"]

    assert drift() > 200
    if move:
        copy.replace(version)
    else:
        shutil.copy2(copy, version)  # keep the original timestamp, older than the cache
    assert drift() == 0


def test_evaluate_leaves_unread_a_cache_of_another_format(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that evaluate does not read a cache under the name that another cache format's number gives it.

    A cache of another format may hold other luma. One planted there, newer than the video and of the window's shape
    and type, changes nothing: the results are those of a fresh cache, and the planted file stays as it was.

    """
    w, h, n = 128, 96, 4
    clip = tmp_path / "clip.mov"
    write_prores(noisy_static(n=n, h=h, w=w, sigma=0.03, seed=11)[1], clip, "25/1")
    fresh = evaluate({"base": Source(clip)}, n=n, width=w, height=h, cache_dir=tmp_path / "fresh", workers=2)
    with monkeypatch.context() as m:
        m.setattr(metrics, "_CACHE_FORMAT", metrics._CACHE_FORMAT - 1)
        planted = tmp_path / "planted" / cache_name(Source(clip), n)  # the name of a format numbered one lower
    planted.parent.mkdir()
    np.save(planted, np.random.default_rng(0).integers(64, 940, (n, h, w), np.uint16))
    later = clip.stat().st_mtime + 60
    os.utime(planted, (later, later))  # newer than the video, so it would be read as it is
    kept = planted.read_bytes()
    res = evaluate({"base": Source(clip)}, n=n, width=w, height=h, cache_dir=planted.parent, workers=2)
    np.testing.assert_equal(res, fresh)
    assert sorted(p.name for p in planted.parent.iterdir()) == sorted([planted.name, cache_name(Source(clip), n)])
    assert planted.read_bytes() == kept


def _count_kills(monkeypatch: pytest.MonkeyPatch) -> list[metrics._Process]:
    """Note each process of evaluate's that is killed, as it is killed; return the list they go on."""
    killed: list[metrics._Process] = []
    kill = metrics._Process.kill

    def counted(process: metrics._Process) -> None:
        """Note ``process``, then kill it."""
        killed.append(process)
        kill(process)

    monkeypatch.setattr(metrics._Process, "kill", counted)
    return killed


def test_evaluate_ranks_the_cleaner_version_lower(
    tmp_path: Path, two_versions: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that the version with less noise gets lower crawl and grain, and that the report lists it.

    The caller's main module stays in place, and no process is killed: each ends by itself.

    """
    main = types.ModuleType("__main__")
    monkeypatch.setitem(sys.modules, "__main__", main)
    killed = _count_kills(monkeypatch)
    res = evaluate(
        {"base": Source(two_versions["base"]), "clean": Source(two_versions["clean"])},
        n=6,
        width=256,
        height=192,
        cache_dir=tmp_path / "cache",
        workers=2,
    )
    assert (sys.modules["__main__"], killed) == (main, [])
    s = res["summary"]
    assert set(s["base"]) == {"all"}  # no region maps given
    assert set(s["base"]["all"]) == {*METRICS, "spikes"}
    assert s["clean"]["all"]["crawl"] < 0.5 * s["base"]["all"]["crawl"]
    assert s["clean"]["all"]["grain"] < 0.5 * s["base"]["all"]["grain"]
    assert res["frames"] == list(range(5))
    assert "| clean |" in report(s, "test")


def test_evaluate_measures_drift_in_8bit_levels_and_spikes_as_the_95th_percentile(tmp_path: Path) -> None:
    """Check drift in 8-bit luma levels on a copy 0.1 brighter, and crawl and spikes over the frame pairs."""
    _, frames = noisy_static(n=4, h=192, w=256, sigma=0.03, seed=2)
    frames = frames.clamp(max=0.9)  # so that the brighter copy is not clipped
    write_prores(frames, tmp_path / "base.mov", "25/1")
    write_prores(frames + 0.1, tmp_path / "brighter.mov", "25/1")
    res = evaluate(
        {"base": Source(tmp_path / "base.mov"), "brighter": Source(tmp_path / "brighter.mov")},
        n=4,
        width=256,
        height=192,
        cache_dir=tmp_path / "cache",
        workers=2,
    )
    s = res["summary"]
    assert s["base"]["all"]["drift"] == 0.0  # the base against itself
    # 0.1 more R, G and B is 0.1 more luma: 0.1 x 219 = 21.9 levels of limited-range 8-bit luma (21.88 measured)
    assert s["brighter"]["all"]["drift"] == pytest.approx(21.9, abs=0.3)
    assert s["brighter"]["all"]["crawl"] == pytest.approx(s["base"]["all"]["crawl"], rel=0.05)  # the same noise
    for v in ("base", "brighter"):
        per_pair = res["per_frame_crawl_all"][v]
        assert len(per_pair) == 3
        assert s[v]["all"]["crawl"] == pytest.approx(np.nanmean(per_pair))
        assert s[v]["all"]["spikes"] == pytest.approx(np.nanpercentile(per_pair, 95))
    assert res["per_frame_crawl_face"] == {}  # no region maps given


def test_evaluate_measures_full_range_video_like_the_same_picture_in_limited_range(tmp_path: Path) -> None:
    """Check one noisy picture stored in both ranges: a phone's full-range video against what `stabilize` writes of it.

    Measured as they are stored, the full-range one reads about 16 % more noise and detail, and a drift of 7 levels.

    """
    picture = "testsrc2=size=256x192:rate=10:duration=0.6,noise=alls=8:allf=t"
    sources = {}
    for label, levels, pixels in (("base", "tv", "yuv420p"), ("full", "pc", "yuvj420p")):
        clip = tmp_path / f"{label}.mp4"
        convert = ["-vf", f"scale=out_range={levels},format={pixels}", "-c:v", "libx264", "-crf", "8"]
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", picture, *convert, str(clip)], check=True)
        sources[label] = Source(clip)
    res = evaluate(sources, n=6, width=256, height=192, cache_dir=tmp_path / "cache", workers=1)["summary"]
    limited, full = res["base"]["all"], res["full"]["all"]
    assert full["drift"] < 0.5
    for metric in ("crawl", "crawl_lf", "grain", "texture"):
        assert full[metric] == pytest.approx(limited[metric], rel=0.04), metric


def test_evaluate_measures_each_source_from_its_own_first_frame(tmp_path: Path) -> None:
    """Check that each source is read from its own first frame: an excerpt of the base's window measures like it."""
    _, frames = noisy_static(n=8, h=192, w=256, sigma=0.03, seed=3)
    write_prores(frames, tmp_path / "full.mov", "25/1")
    write_prores(frames[2:], tmp_path / "excerpt.mov", "25/1")  # frames 2-7, so excerpt.mov@0 is full.mov@2
    res = evaluate(
        {"base": Source(tmp_path / "full.mov", 2), "excerpt": Source(tmp_path / "excerpt.mov")},
        n=4,
        width=256,
        height=192,
        cache_dir=tmp_path / "cache",
        workers=2,
    )
    s = res["summary"]
    assert s["excerpt"]["all"]["drift"] == 0.0  # the same pictures
    assert s["excerpt"]["all"] == pytest.approx(s["base"]["all"])
    np.testing.assert_array_equal(res["per_frame_crawl_all"]["excerpt"], res["per_frame_crawl_all"]["base"])


def test_evaluate_decodes_a_file_under_two_labels_once(tmp_path: Path) -> None:
    """Check a file measured against itself on a cold cache: one decode, which both labels read, and equal results."""
    _, frames = noisy_static(n=4, h=192, w=256, sigma=0.03, seed=4)
    write_prores(frames, tmp_path / "clip.mov", "25/1")
    sources = {"base": Source(tmp_path / "clip.mov"), "same": Source(tmp_path / "clip.mov")}
    cache = str(tmp_path / "cache" / cache_name(sources["base"], 4))
    jobs = metrics._decode_jobs(sources, {"base": cache, "same": cache}, 256, 192, 4)
    assert jobs == [(str(tmp_path / "clip.mov"), cache, 256, 192, 0, 4)]  # the decodes evaluate runs: one
    res = evaluate(sources, n=4, width=256, height=192, cache_dir=tmp_path / "cache", workers=2)
    assert [p.name for p in (tmp_path / "cache").iterdir()] == [cache_name(Source(tmp_path / "clip.mov"), 4)]
    assert res["summary"]["same"] == res["summary"]["base"]
    assert res["per_frame_crawl_all"]["same"] == res["per_frame_crawl_all"]["base"]


@pytest.mark.parametrize(
    ("wrong", "size"),
    [("version", (320, 240)), ("version", (128, 96)), ("version", (192, 256)), ("base", (320, 240))],
    ids=["larger", "smaller", "transposed", "base"],
)
def test_evaluate_refuses_a_video_of_another_frame_size(tmp_path: Path, wrong: str, size: tuple[int, int]) -> None:
    """Check that a video whose frames are not the given size is refused by name, before anything is decoded."""
    w, h = size
    good, odd = tmp_path / "good.mov", tmp_path / "odd.mov"
    write_prores(noisy_static(n=4, h=192, w=256, seed=5)[1], good, "25/1")
    write_prores(noisy_static(n=4, h=h, w=w, seed=6)[1], odd, "25/1")
    base, version = (odd, good) if wrong == "base" else (good, odd)
    with pytest.raises(ValueError, match=re.escape(f"{odd}: frames are {w}x{h}, expected 256x192")):
        evaluate(
            {"base": Source(base), "version": Source(version)},
            n=4,
            width=256,
            height=192,
            cache_dir=tmp_path / "cache",
            workers=2,
        )
    assert not (tmp_path / "cache").exists()


def test_check_sizes_checks_the_window_only_when_given_one() -> None:
    """Check that without a window only the frame sizes are checked, and that ``infos`` saves the probing."""
    clip = Path("clip.mov")  # no such file: with its probe given, it is not read
    infos = {clip: VideoInfo(64, 48, 6, "25/1")}
    check_sizes([Source(clip, 9)], 64, 48, infos=infos)
    with pytest.raises(ValueError, match=re.escape("clip.mov has 6 frames, too few for a window of 1 from frame 9")):
        check_sizes([Source(clip, 9)], 64, 48, 1, infos)
    with pytest.raises(ValueError, match=re.escape("clip.mov: frames are 64x48, expected 32x48")):
        check_sizes([Source(clip, 9)], 32, 48, 1, infos)  # the sizes first


def test_a_source_or_panel_refuses_a_window_that_starts_before_frame_0() -> None:
    """Check that a negative first frame is refused as a source and as a panel is made, and that frame 0 is taken.

    Without the check, ffmpeg would read such a window from frame 0: evaluate would measure frames other than those
    asked for, under a cache named for the window asked for, and its check of the file's length would let the window run
    one frame past the file's end.

    """
    clip = Path("clip.mov")  # not read
    refused = f"^{re.escape('clip.mov: the window cannot start at frame -1, before frame 0')}$"
    with pytest.raises(ValueError, match=refused):
        Source(clip, -1)
    with pytest.raises(ValueError, match=refused):
        review.Panel(clip, "CLIP", -1)
    assert (Source(clip, 0).first, review.Panel(clip, "CLIP", 0).first) == (0, 0)


def test_evaluate_gives_nan_without_a_warning_where_a_metric_has_no_sample(tmp_path: Path) -> None:
    """Check that clips too small for any metric give NaN for every one, without NumPy's warnings.

    The 24-pixel border leaves 16x16 pixels of a 64x64 frame, too few for each metric. NumPy warns where it averages
    values that are all NaN ("Mean of empty slice", "All-NaN slice encountered"), and the tests make a warning an
    error. Where some values are not NaN, the summary is what NumPy gives.

    """
    for name, seed in (("a", 1), ("b", 2)):
        frames = torch.rand(3, 64, 64, 3, generator=torch.Generator().manual_seed(seed))
        write_prores(frames, tmp_path / f"{name}.mov", "25/1")
    sources = {"base": Source(tmp_path / "a.mov"), "b": Source(tmp_path / "b.mov")}
    res = evaluate(sources, n=3, width=64, height=64, cache_dir=tmp_path / "cache", workers=1)
    for v in ("base", "b"):
        assert set(res["summary"][v]["all"]) == {*METRICS, "spikes"}
        assert np.isnan(list(res["summary"][v]["all"].values())).all()
    values = [1.5, float("nan"), 2.25, 7.0]
    assert metrics._summarize(values) == float(np.nanmean(values))
    assert metrics._summarize(values, 95) == float(np.nanpercentile(values, 95))


class Decoding(Exception):
    """Raised by a stand-in for the decoding, to show that evaluate got that far."""


def test_evaluate_refuses_a_window_it_cannot_measure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that a window shorter than a frame pair, past the end of a file or past the region maps is refused.

    Each is refused by name before anything is decoded, as are a negative ``region_first`` or ``workers``, and a
    region file that is not an ``.npz``, lacks the person maps or has an array that is not one map of numbers per
    frame; a window whose last frame pair has a map goes on to the decoding, also with ``workers`` 0 (the default
    count).

    """

    def no_decoding(*args: object) -> NoReturn:
        """Stop where the decoding would start."""
        raise Decoding

    monkeypatch.setattr(metrics, "_decode_jobs", no_decoding)
    clip, maps = tmp_path / "clip.mov", tmp_path / "maps.npz"
    write_prores(noisy_static(n=4, h=48, w=64, seed=7)[1], clip, "25/1")
    np.savez(maps, P=np.zeros((5, 12, 16), np.uint8), Hd=np.zeros((6, 12, 16), np.uint8))  # both have maps 0-4
    head_only, single, npy = tmp_path / "head.npz", tmp_path / "single.npz", tmp_path / "maps.npy"
    np.savez(head_only, Hd=np.zeros((6, 12, 16), np.uint8))  # as made for identity, which reads only Hd
    np.savez(single, P=np.array(0, np.uint8), Hd=np.zeros((6, 12, 16), np.uint8))
    empty = tmp_path / "empty.npz"
    np.savez(empty, P=np.zeros((6, 12, 0), np.uint8), Hd=np.zeros((6, 12, 16), np.uint8))
    np.save(npy, np.zeros((6, 12, 16), np.uint8))
    short_head, flat, objects = tmp_path / "short_head.npz", tmp_path / "flat.npz", tmp_path / "objects.npz"
    np.savez(short_head, P=np.zeros((6, 12, 16), np.uint8), Hd=np.zeros((5, 12, 16), np.uint8))
    np.savez(flat, P=np.zeros(6, np.uint8), Hd=np.zeros((6, 12, 16), np.uint8))  # a number per frame, not a map
    np.savez(objects, P=np.empty((6, 12, 16), object), Hd=np.zeros((6, 12, 16), np.uint8))
    deep, text = tmp_path / "deep.npz", tmp_path / "text.npz"
    np.savez(deep, P=np.zeros((6, 12, 16, 3), np.uint8), Hd=np.zeros((6, 12, 16), np.uint8))  # colour pictures
    np.savez(text, P=np.zeros((6, 12, 16), "U1"), Hd=np.zeros((6, 12, 16), np.uint8))
    not_array, bad_header = tmp_path / "not_array.npz", tmp_path / "bad_header.npz"
    with zipfile.ZipFile(not_array, "w") as archive:
        archive.writestr("P.npy", b"not an array")
    with zipfile.ZipFile(bad_header, "w") as archive:  # an array file whose header does not parse
        broken = b"{'descr': '|u1', 'fortran_order': False, 'shape': (6, 12, 16), 'x': [}"
        archive.writestr("P.npy", b"\x93NUMPY\x01\x00" + len(broken).to_bytes(2, "little") + broken)
    other_format = tmp_path / "other_format.npz"  # the newer header format, and a member without the .npy suffix
    with zipfile.ZipFile(other_format, "w") as archive:
        for name in ("P", "Hd.npy"):
            with archive.open(name, "w") as member:
                np.lib.format.write_array(member, np.zeros((5, 12, 16), np.uint8), version=(2, 0))
    kw: dict[str, Any] = {"width": 64, "height": 48, "cache_dir": tmp_path / "cache"}
    cases: list[tuple[Source, dict[str, Any], str]] = [
        (Source(clip), {"n": 1}, "n must be at least 2, as evaluate measures frame pairs; got 1"),
        (Source(clip), {"n": 5}, f"{clip} has 4 frames, too few for a window of 5 from frame 0"),
        (Source(clip, 3), {"n": 2}, f"{clip} has 4 frames, too few for a window of 2 from frame 3"),
        (Source(clip), {"n": 4, "region_first": -1}, "region_first must be at least 0, got -1"),
        (Source(clip), {"n": 4, "workers": -1}, "workers must be at least 0 (0 or None: the default count), got -1"),
        # one map per frame pair: clip frames 3-6 need maps 3-5
        (
            Source(clip),
            {"n": 4, "regions": maps, "region_first": 3},
            f"{maps} has 5 P maps, but the window needs map 5",
        ),
        (Source(clip), {"n": 4, "regions": head_only}, f"{head_only} has no P array"),
        (Source(clip), {"n": 4, "regions": single}, f"the P array in {single} is a single value, with no frame axis"),
        (Source(clip), {"n": 4, "regions": empty}, f"the P array in {empty} has shape (6, 12, 0)"),
        (Source(clip), {"n": 4, "regions": npy}, f"{npy} is not an .npz file"),
        # the head maps are the short array here, and the first array is long enough
        (
            Source(clip),
            {"n": 4, "regions": short_head, "region_first": 3},
            f"{short_head} has 5 Hd maps, but the window needs map 5",
        ),
        (
            Source(clip),
            {"n": 4, "regions": flat},
            f"the P array in {flat} has shape (6,), not one map (height, width) per frame",
        ),
        (
            Source(clip),
            {"n": 4, "regions": deep},
            f"the P array in {deep} has shape (6, 12, 16, 3), not one map (height, width) per frame",
        ),
        (Source(clip), {"n": 4, "regions": objects}, f"the P array in {objects} holds object, not numbers"),
        (Source(clip), {"n": 4, "regions": text}, f"the P array in {text} holds <U1, not numbers"),
        (Source(clip), {"n": 4, "regions": not_array}, f"the P array in {not_array} is not a NumPy array"),
        (Source(clip), {"n": 4, "regions": bad_header}, f"the P array in {bad_header} is not a NumPy array"),
    ]
    for version, change, message in cases:
        with pytest.raises(ValueError, match=re.escape(message)):
            evaluate({"base": Source(clip), "version": version}, **kw, **change)
    with pytest.raises(Decoding):  # clip frames 2-5 need maps 2-4
        evaluate({"base": Source(clip)}, n=4, regions=maps, region_first=2, workers=0, **kw)
    with pytest.raises(Decoding):  # as numpy.load reads it too
        evaluate({"base": Source(clip)}, n=4, regions=other_format, region_first=2, **kw)
    assert not (tmp_path / "cache").exists()


def test_evaluate_refuses_sources_without_a_base(tmp_path: Path) -> None:
    """Check that the sources must include the base, which every other source is measured against, before any work."""
    with pytest.raises(ValueError, match=re.escape("sources must include 'base'")):
        evaluate({"clean": Source(tmp_path / "clean.mov")}, n=4, width=64, height=48, cache_dir=tmp_path / "cache")
    assert list(tmp_path.iterdir()) == []


class TimedOut(Exception):
    """Raised by an alarm, so that a test that would wait for ever fails instead."""


@contextlib.contextmanager
def _time_limit(seconds: int) -> Generator[None]:
    """Raise TimedOut in the block once ``seconds`` have passed, so that a wait that never ends fails its test."""

    def time_out(signum: int, frame: object) -> NoReturn:
        """Stop the test."""
        raise TimedOut

    previous = signal.signal(signal.SIGALRM, time_out)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def _maps_cut_off(maps: Path) -> Path:
    """Write region maps to ``maps`` whose P array is cut off behind a header that reads; return ``maps``."""
    array = io.BytesIO()
    np.lib.format.write_array(array, np.zeros((4, 12, 16), np.uint8))
    with zipfile.ZipFile(maps, "w") as archive:
        archive.writestr("P.npy", array.getvalue()[:-100])  # the header and most of the maps: the end is missing
        archive.writestr("Hd.npy", array.getvalue())
    return maps


def test_evaluate_stops_when_a_measuring_process_cannot_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that region maps whose headers read but whose data is cut off stop evaluate with the error.

    Each measuring process loads the maps as it starts, and a process whose start failed could leave evaluate
    waiting for ever: an alarm after 30 seconds fails the test instead. Only one measuring process starts: the error
    stops the others from starting. No process is killed: each ends by itself.

    """
    killed = _count_kills(monkeypatch)
    started: list[metrics._Process] = []
    start = metrics._Process.start

    def counted(process: metrics._Process) -> None:
        """Start ``process`` and count it."""
        start(process)
        started.append(process)

    monkeypatch.setattr(metrics._Process, "start", counted)
    clip, maps = tmp_path / "clip.mov", _maps_cut_off(tmp_path / "maps.npz")
    write_prores(noisy_static(n=4, h=48, w=64, seed=8)[1], clip, "25/1")
    metrics.check_region_maps(maps, ("P", "Hd"), range(3))  # the headers read
    failed = f"a measuring process could not load the region maps in {maps}: ValueError: EOF: reading array data"
    with _time_limit(30), pytest.raises(RuntimeError, match=re.escape(failed)):
        evaluate(
            {"base": Source(clip)}, n=4, width=64, height=48, cache_dir=tmp_path / "cache", regions=maps, workers=2
        )
    assert len(started) == 2  # one decoding process and one measuring process, of the two the pool may start
    assert killed == []


def test_a_measuring_process_that_cannot_start_names_the_step_that_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that the setup of a measuring process keeps an error naming the step that failed, which _work raises.

    OpenCV's thread count is set before the region maps are loaded: an error there is not put down to the maps. The
    error's traceback is kept with it, as text.

    """
    monkeypatch.setattr(metrics, "_G", {})
    maps = tmp_path / "maps.npz"
    np.savez(maps, P=np.zeros((4, 12, 16), np.uint8), Hd=np.zeros((4, 12, 16), np.uint8))

    def no_threads(n: int) -> NoReturn:
        """Fail as an OpenCV that cannot set its thread count would."""
        raise RuntimeError("no threads")

    monkeypatch.setattr(cv2, "setNumThreads", no_threads)
    metrics._init({}, str(maps), 64, 48, 0)
    failed = metrics._start_error()
    assert failed is not None
    error, trace = failed
    assert error == "a measuring process could not start: RuntimeError: no threads"
    assert "\n    cv2.setNumThreads(1)\n" in trace
    assert trace.endswith("RuntimeError: no threads\n")
    with pytest.raises(RuntimeError, match=re.escape(error)) as raised:
        metrics._work(0)
    assert str(raised.value.__cause__) == f'\n"""\n{trace}"""'


# The line of _init that fails on maps cut off, as a traceback shows it.
_LOADING_THE_MAPS = 'in _init\n    _G["P"], _G["Hd"] = z["P"], z["Hd"]\n'


def test_a_measuring_process_that_cannot_start_shows_where_it_failed(tmp_path: Path) -> None:
    """Check that the error of a measuring process that cannot start has the process's traceback as its cause.

    The region maps' arrays are cut off behind headers that read, so the first measuring process fails to load them as
    it starts. evaluate raises a RuntimeError naming what failed, and its cause, the traceback in that process as text
    (as concurrent.futures gives a task's), names the line of _init that loads the maps. Without that cause, the error
    would not say where in the process it came from.

    """
    clip, maps = tmp_path / "clip.mov", _maps_cut_off(tmp_path / "maps.npz")
    write_prores(noisy_static(n=4, h=48, w=64, seed=8)[1], clip, "25/1")
    sources = {"base": Source(clip)}
    with pytest.raises(RuntimeError) as raised:
        evaluate(sources, n=4, width=64, height=48, cache_dir=tmp_path / "cache", regions=maps, workers=2)
    failed = f"a measuring process could not load the region maps in {maps}: ValueError: EOF: reading array data"
    assert type(raised.value) is RuntimeError
    assert str(raised.value).startswith(failed)
    cause = str(raised.value.__cause__)
    assert cause.startswith('\n"""\nTraceback (most recent call last):\n')
    assert str(raised.value).endswith(f": {cause.splitlines()[-2]}")  # the error at the end of the traceback
    assert _LOADING_THE_MAPS in cause


def _run_python(args: list[str], cwd: Path, stdin: Path | None = None) -> subprocess.CompletedProcess[str]:
    """Run this Python with ``args`` in ``cwd``, importing the package tested here, and return how it ended.

    After 30 seconds the program and every process it started (its session) are killed and the test fails, so that a
    program that waits for ever fails instead of hanging the suite.

    """
    env = {**os.environ, "PYTHONPATH": str(Path(metrics.__file__).parents[1])}
    with (
        open(stdin or os.devnull, "rb") as given,
        subprocess.Popen(
            [sys.executable, *args],
            cwd=cwd,
            env=env,
            stdin=given,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        ) as program,
    ):
        try:
            out, err = program.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(program.pid, signal.SIGKILL)
            program.communicate()
            pytest.fail(f"python {' '.join(args)} was still running after 30 seconds")
    return subprocess.CompletedProcess(program.args, program.returncode, out, err)


_UNGUARDED = """\
from enum import Enum
from pathlib import Path

from comfyui_video_denoise.metrics import Source, evaluate


class ClipPath(Path):
    \"\"\"A path of a class of this program's own.\"\"\"


class Text(str):
    \"\"\"A string of a class of this program's own.\"\"\"


class Count(int):
    \"\"\"A number of a class of this program's own.\"\"\"


class Kind(str, Enum):
    \"\"\"A label that is text, but does not read as its text: str(Kind.CLEAN) is \"Kind.CLEAN\".\"\"\"

    CLEAN = "clean"


with Path("runs.txt").open("a") as runs:  # a line for each time this runs
    runs.write("ran\\n")
sources = {"base": Source(ClipPath("clip.mov")), Text("later"): Source(Text("clip.mov"), Count(1))}
sources.update({Kind.CLEAN: Source("clip.mov"), "t": Source("clip.mov")})  # "t" is how a result names its frame
size = {"width": Count(128), "height": Count(96)}
res = evaluate(sources, n=Count(4), **size, cache_dir="cache", region_first=Count(0), workers=2)
kept = [type(v) for v in res["summary"]] == [type(v) for v in sources] and list(res["summary"]) == list(sources)
print(res["frames"], res["summary"]["base"]["all"]["crawl"] > 0, kept)
"""


@pytest.mark.parametrize("launch", ["file", "stdin", "module"])
def test_evaluate_runs_in_a_program_without_a_main_guard(tmp_path: Path, launch: str) -> None:
    """Check that evaluate's processes do not run the calling program again: a file, standard input or a module.

    multiprocessing runs the calling program again in each process it starts. A script without an
    ``if __name__ == "__main__":`` guard would start evaluate again there, and a program read from standard input,
    which has no file, could not be run again: either way each process would fail, and evaluate would wait for
    ever. The program's paths, labels and numbers are of classes of its own (of Path, str, int and a text
    enumeration), which its processes, without the program, could not read back; the results come under the
    program's own labels, also one that does not read as its text and one that reads as a result's name for its
    frame number.

    """
    write_prores(noisy_static(n=5, h=96, w=128, seed=9)[1], tmp_path / "clip.mov", "25/1")
    script = tmp_path / "unguarded.py"
    script.write_text(_UNGUARDED)
    args = {"file": [str(script)], "stdin": ["-"], "module": ["-m", "unguarded"]}[launch]
    ran = _run_python(args, tmp_path, script if launch == "stdin" else None)
    assert (ran.returncode, ran.stdout) == (0, "[0, 1, 2] True True\n"), ran.stderr
    assert (tmp_path / "runs.txt").read_text() == "ran\n"


_SLOW_B = '''\
"""A stand-in for decode_luma that waits two seconds before it decodes b.mov."""

import time

from comfyui_video_denoise import video


def decode_luma(path: str, *args: int | str) -> None:
    """Decode as video.decode_luma does, two seconds later for b.mov."""
    if path.endswith("b.mov"):
        time.sleep(2)
    video.decode_luma(path, *args)
'''

_TWO_THREADS = """\
import sys
import threading
from pathlib import Path

import slow_b
from comfyui_video_denoise import metrics

with Path("runs.txt").open("a") as runs:  # a line for each time this runs
    runs.write("ran\\n")
metrics.decode_luma = slow_b.decode_luma  # the evaluate of a.mov ends while that of b.mov still decodes
main, frames = sys.modules["__main__"], {}


def measure(name: str) -> None:
    \"\"\"Run evaluate on the video ``name`` alone, and keep the frames it measured.\"\"\"
    sources = {"base": metrics.Source(Path(name))}
    frames[name] = metrics.evaluate(sources, n=4, width=128, height=96, cache_dir="cache", workers=2)["frames"]


threads = [threading.Thread(target=measure, args=(name,)) for name in ("a.mov", "b.mov")]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
print(sorted(frames.items()), sys.modules["__main__"] is main)
"""


@pytest.mark.parametrize("from_stdin", [False, True], ids=["file", "stdin"])
def test_two_evaluate_calls_at_once_run_in_a_program_without_a_main_guard(tmp_path: Path, from_stdin: bool) -> None:
    """Check two evaluate calls in two threads of a program without a main guard, from a file or standard input.

    They start their processes at the same time, and the first ends before the second starts its measuring
    processes: none of those run the program again, and the program keeps its main module.

    """
    for seed, name in enumerate(("a.mov", "b.mov")):
        write_prores(noisy_static(n=4, h=96, w=128, seed=seed)[1], tmp_path / name, "25/1")
    (tmp_path / "slow_b.py").write_text(_SLOW_B)
    script = tmp_path / "two_threads.py"
    script.write_text(_TWO_THREADS)
    ran = _run_python(["-"] if from_stdin else [str(script)], tmp_path, script if from_stdin else None)
    assert (ran.returncode, ran.stdout) == (0, "[('a.mov', [0, 1, 2]), ('b.mov', [0, 1, 2])] True\n"), ran.stderr
    assert (tmp_path / "runs.txt").read_text() == "ran\n"


def _script_as_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """Make a main module run from the script ``tmp_path``/script.py, which writes script.ran when it runs; return it.

    The test's monkeypatch puts back the main module and ``multiprocessing.spawn.get_preparation_data`` afterwards, so
    that a test that fails leaves neither changed.

    """
    script = tmp_path / "script.py"
    script.write_text('from pathlib import Path\n\nPath(__file__).with_suffix(".ran").write_text("ran")\n')
    main = types.ModuleType("__main__")
    main.__file__ = str(script)
    monkeypatch.setitem(sys.modules, "__main__", main)
    monkeypatch.setattr(multiprocessing.spawn, "get_preparation_data", multiprocessing.spawn.get_preparation_data)
    return main


def _main_named(prepare: Callable[[str], dict[str, Any]]) -> dict[str, Any]:
    """Return what ``prepare``, a ``get_preparation_data``, gives a new process to name the main module it imports."""
    return {key: value for key, value in prepare("process").items() if key.startswith("init_main")}


def test_multiprocessing_names_the_main_module_as_evaluate_expects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check the private parts of multiprocessing evaluate relies on, so that a Python that changes them fails here.

    multiprocessing.context has the fork-server classes that evaluate's own stand on. ``multiprocessing.spawn``'s
    ``get_preparation_data`` gives a main module run from a file as init_main_from_path, one run with -m as
    init_main_from_name, and has no other key that a main module adds (a coverage run adds one of its own, whatever
    the main module); and a process from the fork server gets what that function returns: a plain one runs the
    script, and one of evaluate's does not.

    """
    assert issubclass(metrics._Process, multiprocessing.context.ForkServerProcess)
    assert issubclass(metrics._Context, multiprocessing.context.ForkServerContext)
    main = _script_as_main(tmp_path, monkeypatch)
    script = main.__file__
    from_file = multiprocessing.spawn.get_preparation_data("process")
    del main.__file__
    without = set(multiprocessing.spawn.get_preparation_data("process"))
    main.__spec__ = importlib.machinery.ModuleSpec("a_module", None)
    by_name = multiprocessing.spawn.get_preparation_data("process")
    main.__spec__, main.__file__ = None, script
    assert (set(from_file) - without, from_file["init_main_from_path"]) == ({"init_main_from_path"}, script)
    assert (set(by_name) - without, by_name["init_main_from_name"]) == ({"init_main_from_name"}, "a_module")
    ran = tmp_path / "script.ran"
    # As evaluate does: a fork server that this process starts must not run the script itself, or no process would
    multiprocessing.set_forkserver_preload([metrics.__name__])
    plain = multiprocessing.get_context("forkserver").Process(target=time.sleep, args=(0,))
    plain.start()
    plain.join(timeout=30)
    assert (plain.exitcode, ran.read_text()) == (0, "ran")
    ran.unlink()
    process = metrics._Context().Process(target=time.sleep, args=(0,))
    process.start()
    process.join(timeout=30)
    assert (process.exitcode, ran.exists()) == (0, False)


def test_processes_started_at_once_start_one_at_a_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that two threads that start processes at once start them one after the other, without the main module.

    While each starts, only its own thread is given no main module: another thread is given it as always, and the
    main module stays in place. Each start puts back the function it replaced. Had the second replaced it while the
    first started, the first would have put back the original under the second, whose process would have run the
    script, and the second would have left the first's function in place.

    """
    main = _script_as_main(tmp_path, monkeypatch)
    prepare = multiprocessing.spawn.get_preparation_data
    launch = metrics._Process._Popen
    seen: list[tuple[dict[str, Any], dict[str, Any], bool]] = []
    starting: list[int] = []
    most = [0]

    def slow(process: metrics._Process) -> object:
        """Note what this thread and another one are given, then start ``process`` a fifth of a second later."""
        starting.append(1)
        most[0] = max(most[0], len(starting))
        other: list[dict[str, Any]] = []
        named = multiprocessing.spawn.get_preparation_data
        elsewhere = threading.Thread(target=lambda: other.append(_main_named(named)))
        elsewhere.start()
        elsewhere.join(timeout=30)
        seen.append((_main_named(named), other[0], sys.modules["__main__"] is main))
        time.sleep(0.2)  # time for the other thread to start its process, if nothing stops it
        starting.pop()
        return launch(process)

    monkeypatch.setattr(metrics._Process, "_Popen", staticmethod(slow))
    processes = [metrics._Context().Process(target=time.sleep, args=(0,)) for _ in range(2)]
    together = threading.Barrier(2)

    def start(process: metrics._Process) -> None:
        """Start ``process`` when the other thread starts its own."""
        together.wait(timeout=30)
        process.start()

    threads = [threading.Thread(target=start, args=(process,)) for process in processes]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    for process in processes:
        process.join(timeout=30)
    assert (most[0], seen) == (1, [({}, {"init_main_from_path": main.__file__}, True)] * 2)
    assert (multiprocessing.spawn.get_preparation_data, sys.modules["__main__"]) == (prepare, main)
    assert ([process.exitcode for process in processes], (tmp_path / "script.ran").exists()) == ([0, 0], False)


def test_a_start_that_fails_puts_back_what_it_changed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that a process whose start fails leaves multiprocessing as it was.

    The function the start replaced is put back, and the one it put in its place, had anything kept it, leaves the
    main module out for no thread any more: that thread is no longer starting one of evaluate's processes.

    """
    main = _script_as_main(tmp_path, monkeypatch)
    prepare = multiprocessing.spawn.get_preparation_data
    during: list[Callable[[str], dict[str, Any]]] = []

    def fail(process: metrics._Process) -> NoReturn:
        """Keep the function in place while ``process`` starts, then fail, as a start that cannot fork would."""
        during.append(multiprocessing.spawn.get_preparation_data)
        raise OSError("no process")

    monkeypatch.setattr(metrics._Process, "_Popen", staticmethod(fail))
    with pytest.raises(OSError, match="no process"):
        metrics._Context().Process(target=time.sleep, args=(0,)).start()
    assert multiprocessing.spawn.get_preparation_data is prepare
    assert (during[0] is not prepare, _main_named(during[0])) == (True, {"init_main_from_path": main.__file__})
    assert sys.modules["__main__"] is main


def test_a_start_interrupted_before_it_marks_its_thread_puts_back_what_it_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that a start interrupted right after it replaced multiprocessing's function still puts it back."""
    _script_as_main(tmp_path, monkeypatch)  # which also puts multiprocessing's function back after the test
    prepare = multiprocessing.spawn.get_preparation_data

    class Interrupted(threading.local):
        """A thread's flags, where marking the thread as starting a process fails, as by an asynchronous error."""

        def __setattr__(self, name: str, value: object) -> None:
            """Raise KeyboardInterrupt in place of setting ``starting`` to True; set anything else."""
            if name == "starting" and value:
                raise KeyboardInterrupt
            super().__setattr__(name, value)

    monkeypatch.setattr(metrics, "_THIS_THREAD", Interrupted())
    with pytest.raises(KeyboardInterrupt):
        metrics._Context().Process(target=time.sleep, args=(0,)).start()
    assert multiprocessing.spawn.get_preparation_data is prepare


def test_a_start_leaves_alone_what_another_thread_put_in_its_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that a start puts its own function back only where it still is: another replacement stays."""
    _script_as_main(tmp_path, monkeypatch)  # which also puts multiprocessing's function back after the test

    def theirs(name: str) -> dict[str, Any]:
        """Stand in for a function that another thread puts in place while a process starts."""
        return {}

    def replace_and_fail(process: metrics._Process) -> NoReturn:
        """Put ``theirs`` in place, as another thread might in this moment, then fail the start."""
        monkeypatch.setattr(multiprocessing.spawn, "get_preparation_data", theirs)
        raise OSError("no process")

    monkeypatch.setattr(metrics._Process, "_Popen", staticmethod(replace_and_fail))
    with pytest.raises(OSError, match="no process"):
        metrics._Context().Process(target=time.sleep, args=(0,)).start()
    assert multiprocessing.spawn.get_preparation_data is theirs


_OTHER_THREADS = '''\
"""A program whose other threads use its main module, and start processes of their own, while evaluate runs."""

import collections
import itertools
import multiprocessing
import pickle
import sys
import threading
from pathlib import Path

from comfyui_video_denoise import metrics

FILE = __file__
done = threading.Event()
counts: collections.Counter[str] = collections.Counter()


def square(x: int) -> int:
    """Return ``x`` squared: a function of this program's own."""
    return x * x


def use_the_main_module(main: object) -> None:
    """Until evaluate has ended, check that ``main`` is the main module, with its file, and pickle ``square``."""
    while not done.is_set():
        counts["used"] += 1
        if sys.modules["__main__"] is not main or getattr(sys.modules["__main__"], "__file__", None) != FILE:
            counts["the main module was another"] += 1
        try:
            pickle.dumps(square)
        except Exception as error:
            counts[f"square could not be pickled: {error!r}"] += 1


def write_square(path: str) -> None:
    """Write the square of 3 to the file ``path``: what each of this program's own processes does."""
    Path(path).write_text(str(square(3)))


def start_processes() -> None:
    """Until evaluate has ended, start processes of this program's own, by spawn or fork server, and read their work.

    What each wrote is read, not its exit code: multiprocessing can lose that code when another thread starts a
    process just as this one ends (each start polls every process the program has started).

    """
    for n in itertools.count():
        if done.is_set():
            return
        for method in ("spawn", "forkserver"):
            result = Path(f"{method}-{n}.txt")
            process = multiprocessing.get_context(method).Process(target=write_square, args=(str(result),))
            try:
                process.start()
            except Exception as error:
                counts[f"a {method} process could not start: {error!r}"] += 1
                continue
            process.join(30)
            counts["started" if result.exists() and result.read_text() == "9" else f"no result from {method}"] += 1


if __name__ == "__main__":  # the program's own processes import it
    multiprocessing.set_forkserver_preload([metrics.__name__])  # as evaluate does, whichever starts it first
    threads = [
        threading.Thread(target=use_the_main_module, args=(sys.modules["__main__"],)),
        threading.Thread(target=start_processes),
    ]
    for thread in threads:
        thread.start()
    sources = {"base": metrics.Source(Path("clip.mov"))}
    res = metrics.evaluate(sources, n=4, width=128, height=96, cache_dir="cache", workers=2)
    done.set()
    for thread in threads:
        thread.join()
    failures = {key: count for key, count in counts.items() if key not in ("used", "started")}
    print(res["frames"], counts["used"] > 0, counts["started"] > 0, failures)
'''


def test_other_threads_keep_the_main_module_while_evaluate_runs(tmp_path: Path) -> None:
    """Check that while evaluate decodes and measures, the caller's other threads can still use its main module.

    One thread checks without a pause that the main module is the program's own, with its file, and pickles a
    function the program defines; another starts processes of the program's own, which run a function it defines.
    None of it fails, as some of it would if evaluate replaced the main module while each of its processes started.

    """
    write_prores(noisy_static(n=4, h=96, w=128, seed=11)[1], tmp_path / "clip.mov", "25/1")
    script = tmp_path / "other_threads.py"
    script.write_text(_OTHER_THREADS)
    ran = _run_python([str(script)], tmp_path)
    assert (ran.returncode, ran.stdout) == (0, "[0, 1, 2] True True {}\n"), ran.stderr


_NO_FORK_SERVER = """\
import multiprocessing.context
from pathlib import Path

del multiprocessing.context.ForkServerProcess, multiprocessing.context.ForkServerContext
del multiprocessing.context._concrete_contexts["forkserver"]  # what multiprocessing.get_context finds

from comfyui_video_denoise import identity, metrics

print("imported", identity.__name__)
metrics.evaluate({"base": metrics.Source(Path("clip.mov"))}, n=4, width=128, height=96, cache_dir="cache")
"""


def test_metrics_imports_where_there_is_no_fork_server(tmp_path: Path) -> None:
    """Check that metrics, and identity with it, import where multiprocessing has no fork server, as on Windows.

    There, evaluate fails as multiprocessing.get_context("forkserver") does, before anything is decoded. The import
    would fail if the classes evaluate's processes stand on were looked up on multiprocessing as it is imported.

    """
    write_prores(noisy_static(n=4, h=96, w=128, seed=12)[1], tmp_path / "clip.mov", "25/1")
    (tmp_path / "no_fork_server.py").write_text(_NO_FORK_SERVER)
    ran = _run_python([str(tmp_path / "no_fork_server.py")], tmp_path)
    assert (ran.returncode, ran.stdout) == (1, "imported comfyui_video_denoise.identity\n"), ran.stderr
    assert ran.stderr.splitlines()[-1] == "ValueError: cannot find context for 'forkserver'"
    assert not (tmp_path / "cache").exists()


_STAND_IN = '''\
"""Stand-ins for what evaluate's processes run, each of which kills its own process."""

import os
import signal

from comfyui_video_denoise import metrics

measure = metrics._work


def decode_luma(*args: object) -> None:
    """Kill this decoding process."""
    os.kill(os.getpid(), signal.SIGKILL)


def _init(*args: object) -> None:
    """Kill this measuring process as it starts."""
    os.kill(os.getpid(), signal.SIGKILL)


def _work(t: int) -> dict:
    """Measure frame pair ``t`` as metrics._work does, but kill this process at the second one."""
    if t == 1:  # the second frame pair, after the first has been measured
        os.kill(os.getpid(), signal.SIGKILL)
    return measure(t)
'''

_KILLED = """\
import sys
from pathlib import Path

import stand_in
from comfyui_video_denoise import metrics

setattr(metrics, sys.argv[1], getattr(stand_in, sys.argv[1]))  # the processes run the stand-in, which kills them
sources = {"base": metrics.Source(Path("clip.mov"))}
main = sys.modules["__main__"]
try:
    metrics.evaluate(sources, n=4, width=128, height=96, cache_dir="cache", workers=2)
finally:
    print("main module kept:", sys.modules["__main__"] is main)
"""


@pytest.mark.parametrize("killed", ["decode_luma", "_init", "_work"], ids=["decoding", "starting", "measuring"])
def test_evaluate_stops_when_one_of_its_processes_is_killed(tmp_path: Path, killed: str) -> None:
    """Check that a process of evaluate's that dies, as when it is killed for using too much memory, stops it.

    A multiprocessing.Pool would replace such a process and lose its task, and evaluate would wait for ever. The
    caller's main module is the same after the error.

    """
    write_prores(noisy_static(n=4, h=96, w=128, seed=10)[1], tmp_path / "clip.mov", "25/1")
    (tmp_path / "stand_in.py").write_text(_STAND_IN)
    (tmp_path / "killed.py").write_text(_KILLED)
    ran = _run_python([str(tmp_path / "killed.py"), killed], tmp_path)
    assert (ran.returncode, ran.stdout) == (1, "main module kept: True\n")
    assert ran.stderr.splitlines()[-1] == (
        "concurrent.futures.process.BrokenProcessPool: A process in the process pool was terminated abruptly while "
        "the future was running or pending."
    )


def test_results_raise_the_first_error_without_waiting_for_the_tasks_before_it() -> None:
    """Check that _results raises a task's error while an earlier task still runs, and gives the results in order."""
    running, failed, done = Future(), Future(), Future()
    failed.set_exception(ValueError("the second task failed"))
    ends = threading.Timer(10, running.set_result, (0,))  # ends a wait for the first task, if there is one
    ends.start()
    with pytest.raises(ValueError, match="the second task failed"):
        metrics._results([running, failed])
    assert not running.done()  # raised while the first task still ran
    ends.cancel()
    running.set_result(0)
    done.set_result(1)
    assert metrics._results([running, done]) == [0, 1]


class _WatchedFuture(Future):
    """A future that tells when something waits for it: ``watched`` is set once a done callback is added."""

    def __init__(self) -> None:
        """Make the future, not watched yet."""
        super().__init__()
        self.watched = threading.Event()

    def add_done_callback(self, fn: Callable[[Future], object]) -> None:
        """Add the callback as a future does, then tell."""
        super().add_done_callback(fn)
        self.watched.set()


def test_results_come_in_the_futures_order_whichever_ends_first() -> None:
    """Check that _results gives the results in the futures' order when they end in another, and raises cancellation.

    The futures end in the reverse of their order, in another thread, once _results waits for both: results taken in
    the order they come would be the wrong way round. A future cancelled before it ran, as a pool leaves it, raises
    CancelledError, as its result would.

    """
    first, second = _WatchedFuture(), _WatchedFuture()
    waited: list[bool] = []

    def end() -> None:
        """End the second future, then the first, once both are waited for (or after ten seconds, to end the test)."""
        waited.append(first.watched.wait(10) and second.watched.wait(10))
        second.set_result(2)
        first.set_result(1)

    ending = threading.Thread(target=end)
    ending.start()
    with _time_limit(30):  # an outcome that never came would leave _results waiting for ever
        assert metrics._results([first, second]) == [1, 2]
    ending.join()
    assert waited == [True]
    cancelled = Future()
    cancelled.cancel()
    cancelled.set_running_or_notify_cancel()  # what a pool calls on a future before it runs its task
    with _time_limit(10), pytest.raises(CancelledError):
        metrics._results([cancelled])


def _within(frame: types.FrameType | None, code: types.CodeType) -> bool:
    """Return whether ``frame``, or a frame that it was called from, runs ``code``."""
    while frame is not None:
        if frame.f_code is code:
            return True
        frame = frame.f_back
    return False


def test_results_leave_every_future_free_when_interrupted_anywhere() -> None:
    """Check that a KeyboardInterrupt anywhere in _results leaves no future's lock held, so the pool can end them.

    Ctrl-C raises KeyboardInterrupt in the main thread between two bytecodes, as a function starts, a loop goes round
    or a call returns, and one raised just after a lock was taken leaves that lock held for ever. Here it is raised in
    turn as each function starts, each call to a C function returns and each function returns, in _results and in what
    it calls in this thread, while one future has failed and the other runs, until _results raises the failure itself.
    Each time, another thread can still take every future's lock, as the pool's manager thread must to end the future.
    Were _results to wait with concurrent.futures.wait, which takes the lock of every future in the waiting thread, the
    interrupt just after it took one would leave it held.

    """
    running, failed = Future(), Future()
    failed.set_exception(ValueError("the second task failed"))
    ends = threading.Timer(60, running.set_result, (0,))  # ends a wait for the first task, if there is one
    ends.daemon = True  # were it blocked by a lock left held, it would keep the tests from ending
    ends.start()
    points: list[str] = []  # where each interrupt came
    try:
        while True:
            seen: list[str] = []

            def interrupt(frame: types.FrameType, event: str, arg: object) -> None:
                """Raise KeyboardInterrupt at the first point of _results that has not been interrupted yet."""
                if event in ("call", "return", "c_return") and _within(frame, metrics._results.__code__):
                    what = getattr(arg, "__qualname__", "?") if event == "c_return" else frame.f_code.co_qualname
                    seen.append(f"{event} {what}")
                    if len(seen) > len(points):
                        raise KeyboardInterrupt

            sys.setprofile(interrupt)  # in this thread only
            try:
                metrics._results([running, failed])
            except KeyboardInterrupt:
                points.append(seen[-1])
            except ValueError:  # _results ran to its end: it has been interrupted at every point
                break
            finally:
                sys.setprofile(None)
            taking = threading.Thread(target=lambda: [future.done() for future in (running, failed)], daemon=True)
            taking.start()
            taking.join(10)  # done() takes the future's lock, at once unless it is held
            assert not taking.is_alive(), f"a future's lock is held after KeyboardInterrupt at {points[-1]}"
    finally:
        ends.cancel()
    assert not running.done()  # every call ended by the interrupt or the failure, none by the first task
    assert points[0] == "call _results"


def test_evaluate_takes_no_futures_lock_in_the_thread_that_calls_it(
    tmp_path: Path, two_versions: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that the thread that calls evaluate never takes the lock of one of evaluate's futures.

    A KeyboardInterrupt raised just after that thread took such a lock would leave it held, and the pool could not end
    the future. The decoding, the start check and the frame pairs all wait through _results, which leaves the futures'
    locks to other threads. Here every future's lock notes whether the calling thread takes it; reading a result with
    Future.result, or waiting with concurrent.futures.wait, would take it there.

    """
    caller = threading.current_thread()
    taken_by_caller: list[bool] = []  # one entry each time a future's lock is taken

    class Noting(threading.Condition):
        """A future's lock that notes which thread takes it."""

        def __init__(self) -> None:
            """Make the lock; note the takings through ``acquire`` as well as through ``with``."""
            super().__init__()
            acquire = self.acquire

            def noting(*args: Any, **kwargs: Any) -> bool:
                """Note the thread, then take the lock."""
                taken_by_caller.append(threading.current_thread() is caller)
                return acquire(*args, **kwargs)

            setattr(self, "acquire", noting)  # threading sets it on the instance, so a method would not be called

        def __enter__(self) -> bool:
            """Note the thread, then take the lock."""
            taken_by_caller.append(threading.current_thread() is caller)
            return super().__enter__()

    make = Future.__init__

    def with_a_noting_lock(self: Future) -> None:
        """Make the future as usual, then give it a lock that notes who takes it."""
        make(self)
        setattr(self, "_condition", Noting())  # the lock every method of a future takes

    monkeypatch.setattr(Future, "__init__", with_a_noting_lock)
    sources = {"base": Source(two_versions["base"]), "clean": Source(two_versions["clean"])}
    evaluate(sources, n=6, width=256, height=192, cache_dir=tmp_path / "cache", workers=2)
    assert taken_by_caller  # the pool's own threads took the locks, so the noting works
    assert not any(taken_by_caller)


def test_a_pool_block_that_raises_kills_its_processes_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that an error in a pool's block kills the pool's processes instead of waiting for their tasks."""
    killed = _count_kills(monkeypatch)
    ctx = metrics._Context()
    tasks: list[Future] = []

    def stopped() -> NoReturn:
        """Give the pool a task of half a minute, then fail."""
        with ProcessPoolExecutor(1, mp_context=ctx) as pool, ctx.killed_on_error():
            tasks.append(pool.submit(time.sleep, 30))
            raise RuntimeError("stopped")

    started = time.monotonic()
    with pytest.raises(RuntimeError, match="stopped"):
        stopped()
    assert time.monotonic() - started < 10
    assert (tasks[0].done(), len(killed)) == (True, 1)


_LONG_TASKS = '''\
"""Stand-ins for evaluate's work: one task takes a minute; another fails once that one runs, if ./fail exists."""

import os
import subprocess
import time
from pathlib import Path

from comfyui_video_denoise import metrics

measure = metrics._work
FFMPEG = ["ffmpeg", "-v", "quiet", "-f", "lavfi", "-i", "testsrc=size=128x96:rate=25", "-f", "rawvideo", "-"]


def note(line: str) -> None:
    """Add ``line`` to log.txt."""
    with Path("log.txt").open("a") as log:
        log.write(line + "\\n")


def wait_for_the_long_task() -> None:
    """Return once log.txt says that the long task runs."""
    while "long" not in Path("log.txt").read_text():
        time.sleep(0.01)


def decode_luma(path: str, *args: int | str) -> None:
    """Fail for b.mov once the long task runs; for any other video, run ffmpeg and wait a minute."""
    if path.endswith("b.mov"):
        wait_for_the_long_task()
        raise RuntimeError("b.mov could not be decoded")
    ffmpeg = subprocess.Popen(FFMPEG, stdout=subprocess.PIPE)  # a decoder writing into a pipe, as in a decode
    note(f"long {os.getpid()} {os.getppid()} {ffmpeg.pid}")  # the process, the fork server, ffmpeg
    time.sleep(60)


def _work(t: int) -> dict:
    """Take a minute over frame pair 0; fail at pair 1 if ./fail exists, once pair 0 runs; else measure."""
    if t == 0:
        note(f"long {os.getpid()} {os.getppid()}")
        time.sleep(60)
    if t == 1 and Path("fail").exists():
        wait_for_the_long_task()
        raise RuntimeError("frame pair 1 could not be measured")
    result = measure(t)
    note(f"measured {os.getpid()}")
    return result
'''

_CALLER = """\
import multiprocessing.util
import os
import sys
from pathlib import Path

import long_tasks
from comfyui_video_denoise import metrics

setattr(metrics, sys.argv[1], getattr(long_tasks, sys.argv[1]))
sources = {"base": metrics.Source(Path("a.mov"))}
if Path("fail").exists() and sys.argv[1] == "decode_luma":
    sources["b"] = metrics.Source(Path("b.mov"))
Path("tempdir.txt").write_text(multiprocessing.util.get_temp_dir())  # which a killed caller cannot remove
long_tasks.note(f"caller {os.getpid()}")
metrics.evaluate(sources, n=4, width=128, height=96, cache_dir="cache", workers=2)
"""


def _start_caller(
    tmp_path: Path, task: str, fail: bool, program: str = _CALLER, args: Collection[str] = ()
) -> subprocess.Popen[bytes]:
    """Start ``program``, which runs evaluate with the stand-ins of :data:`_LONG_TASKS` for ``task``, in a new session.

    The program gets ``task`` and then ``args`` as its arguments. Its output goes to out.txt and err.txt: a pipe would
    stay open for as long as any process it started runs.

    """
    for seed, name in enumerate(("a.mov", "b.mov")):
        write_prores(noisy_static(n=4, h=96, w=128, seed=seed)[1], tmp_path / name, "25/1")
    (tmp_path / "long_tasks.py").write_text(_LONG_TASKS)
    (tmp_path / "caller.py").write_text(program)
    (tmp_path / "log.txt").write_text("")
    if fail:
        (tmp_path / "fail").write_text("")
    env = {**os.environ, "PYTHONPATH": str(Path(metrics.__file__).parents[1])}
    with open(tmp_path / "out.txt", "wb") as out, open(tmp_path / "err.txt", "wb") as err:
        return subprocess.Popen(
            [sys.executable, "caller.py", task, *args],
            cwd=tmp_path,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=err,
            start_new_session=True,
        )


def _log_once(tmp_path: Path, ready: Callable[[list[str]], bool], caller: subprocess.Popen[bytes]) -> list[str]:
    """Return the lines of log.txt once ``ready`` holds for them; fail if the caller ends first or 30 seconds pass."""
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        lines = (tmp_path / "log.txt").read_text().splitlines()
        if ready(lines):
            return lines
        if caller.poll() is not None:
            pytest.fail(f"the caller ended first: {(tmp_path / 'err.txt').read_text()}")
        time.sleep(0.02)
    pytest.fail(f"no such log after 30 seconds: {(tmp_path / 'log.txt').read_text()}")


def _found(send: Callable[[int, int], None], target: int) -> bool:
    """Return whether signal 0, which only checks, finds the process or process group ``target`` with ``send``."""
    try:
        send(target, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # found, but it cannot be signalled (on macOS, a group whose processes are exiting)
        pass
    return True


def _running_after(seconds: float, pids: Collection[int], group: int) -> tuple[list[int], bool]:
    """Wait until none of ``pids`` and nothing in the process group ``group`` runs, for at most ``seconds``.

    Returns:
        Those of ``pids`` that still run, and whether anything of ``group`` does.

    """
    deadline = time.monotonic() + seconds
    while True:
        running, in_group = [pid for pid in pids if _found(os.kill, pid)], _found(os.killpg, group)
        if (not running and not in_group) or time.monotonic() > deadline:
            return running, in_group
        time.sleep(0.02)


def _kill_group(caller: subprocess.Popen[bytes], tmp_path: Path) -> None:
    """Kill every process left in the caller's session, and remove the caller's multiprocessing folder.

    A caller that was killed cannot remove that folder (in the system's temporary folder) itself.

    """
    with contextlib.suppress(ProcessLookupError, PermissionError):  # none left, or only ones that are exiting
        os.killpg(caller.pid, signal.SIGKILL)
    caller.wait()
    record = tmp_path / "tempdir.txt"
    if record.exists() and Path(record.read_text()).name.startswith("pymp-"):
        shutil.rmtree(record.read_text(), ignore_errors=True)


@pytest.mark.parametrize(
    ("task", "stop"),
    [("decode_luma", "error"), ("_work", "error"), ("decode_luma", "Ctrl-C"), ("_work", "Ctrl-C")],
    ids=["decoding-error", "measuring-error", "decoding-ctrl-c", "measuring-ctrl-c"],
)
def test_evaluate_stops_at_once_on_an_error_or_an_interrupt(tmp_path: Path, task: str, stop: str) -> None:
    """Check that an error in one task or Ctrl-C stops evaluate at once, and that the process of a long task is killed.

    One decode or frame pair takes a minute; on an error in another one (raised once the long one runs), or on
    SIGINT to the caller alone, evaluate raises within seconds, and the long task's process and its ffmpeg are gone,
    as is everything else the caller started soon after.

    """
    caller = _start_caller(tmp_path, task, fail=stop == "error")
    try:
        lines = _log_once(tmp_path, lambda lines: any(line.startswith("long") for line in lines), caller)
        stopped = time.monotonic()  # the failing task raises now
        if stop == "Ctrl-C":
            os.kill(caller.pid, signal.SIGINT)
        caller.wait(timeout=30)
        took = time.monotonic() - stopped
        long = next(line for line in lines if line.startswith("long")).split()[1:]  # its process, the fork server...
        running, in_group = _running_after(10, [int(pid) for pid in long], caller.pid)
    finally:
        _kill_group(caller, tmp_path)
    errors = {"decode_luma": "b.mov could not be decoded", "_work": "frame pair 1 could not be measured"}
    expected = (1, f"RuntimeError: {errors[task]}") if stop == "error" else (-signal.SIGINT, "KeyboardInterrupt")
    assert (caller.returncode, (tmp_path / "err.txt").read_text().splitlines()[-1]) == expected
    assert took < 10, f"evaluate took {took:.1f} s to stop"
    assert (running, in_group) == ([], False)


@pytest.mark.parametrize("task", ["decode_luma", "_work"], ids=["decoding", "measuring"])
def test_evaluate_leaves_no_process_behind_when_its_caller_is_killed(tmp_path: Path, task: str) -> None:
    """Check that when the caller of evaluate is killed, all its processes end within seconds.

    Killed while one process decodes (with its ffmpeg running), or while one measures and the other waits for a task:
    the processes, the ffmpeg, the fork server and everything else the caller started (the resource tracker) end.
    Left alone, a process that waits for its next task would wait for ever, and keep the fork server and the
    resource tracker running.

    """
    caller = _start_caller(tmp_path, task, fail=False)
    try:
        # decoding: the decode runs; measuring: frame pair 0 runs, and the other process measured pairs 1 and 2
        ready = 1 if task == "decode_luma" else 3
        lines = _log_once(tmp_path, lambda lines: sum(not line.startswith("caller") for line in lines) >= ready, caller)
        pids = {int(pid) for line in lines for pid in line.split()[1:]}
        assert len(pids) == 4  # the caller, the fork server, a process, and ffmpeg or the other process
        caller.kill()  # SIGKILL to the caller alone, as the out-of-memory killer sends it
        caller.wait(timeout=30)
        running, in_group = _running_after(10, pids, caller.pid)
    finally:
        _kill_group(caller, tmp_path)
    assert (running, in_group) == ([], False)


_CTRL_C_AT_A_START = """\
import atexit
import multiprocessing.forkserver
import multiprocessing.util
import os
import signal
import sys
import threading
import time
from pathlib import Path

import long_tasks
from comfyui_video_denoise import metrics

task, chosen, moment, then = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
in_daemon = sys.argv[5:] == ["daemon"]  # evaluate in a daemon thread, while the main thread waits for it
setattr(metrics, task, getattr(long_tasks, task))
connect, read_signed = multiprocessing.forkserver.connect_to_new_process, multiprocessing.forkserver.read_signed
starts, made = [], []


def ctrl_c() -> None:
    \"\"\"Send SIGINT to the main thread, as Ctrl-C does; in another thread, go on only once evaluate has raised.

    In the main thread, the KeyboardInterrupt is raised here, at once. In another, this waits until evaluate has raised
    (30 seconds at most); with "ends", a second more, so that the program has begun to end.

    \"\"\"
    signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
    deadline = time.monotonic() + 30
    while "interrupted" not in Path("log.txt").read_text().splitlines() and time.monotonic() < deadline:
        time.sleep(0.01)
    if then == "ends":
        time.sleep(1)


def connect_to_new_process(fds: list[int]) -> tuple[int, int]:
    \"\"\"Ask the fork server for a new process, as multiprocessing does, but interrupt the start chosen.

    At that start (once the other measuring process runs its long task, at a measuring start): with "hangs", the start
    hangs before the fork server is asked; with "asked", Ctrl-C comes once the fork server has been asked, which makes
    the process; with "made", it comes as the new process's id is about to be read.

    \"\"\"
    starts.append(fds)
    if len(starts) != chosen:
        return connect(fds)
    if task == "_work":
        long_tasks.wait_for_the_long_task()
    if moment == "hangs":
        long_tasks.note("hanging")
        time.sleep(60)
    sentinel, w = connect(fds)
    if moment == "asked":
        ctrl_c()
    elif moment == "made":
        made.append(sentinel)  # the process's id is read from it first, then its exit code
    return sentinel, w


def read_after_ctrl_c(fd: int) -> int:
    \"\"\"Read a number from ``fd`` as multiprocessing does, after Ctrl-C if it is the id of the process chosen.

    Once the id of the chosen process is read, note "started".

    \"\"\"
    if fd not in made:
        return read_signed(fd)
    made.remove(fd)
    ctrl_c()
    pid = read_signed(fd)
    long_tasks.note("started")
    return pid


def evaluate() -> None:
    \"\"\"Measure a.mov.\"\"\"
    metrics.evaluate({"base": metrics.Source(Path("a.mov"))}, n=4, width=128, height=96, cache_dir="cache", workers=2)


# A start calls both as attributes of multiprocessing.forkserver; were that to change, no start would be interrupted,
# and the tests would fail as they wait for "interrupted" or "hanging".
multiprocessing.forkserver.connect_to_new_process = connect_to_new_process
multiprocessing.forkserver.read_signed = read_after_ctrl_c
Path("tempdir.txt").write_text(multiprocessing.util.get_temp_dir())  # which a killed caller cannot remove
long_tasks.note(f"caller {os.getpid()}")
atexit.register(long_tasks.note, "exit")  # run as the program ends, once it has waited for its non-daemon threads
try:
    if in_daemon:
        thread = threading.Thread(target=evaluate, daemon=True)
        thread.start()
        while thread.is_alive():
            time.sleep(0.01)
    else:
        evaluate()
except KeyboardInterrupt:
    long_tasks.note("interrupted")
    while then == "holds" and not Path("end").exists():  # until the test has looked at what still runs
        time.sleep(0.01)
    raise
"""


def _left_running(seconds: float, caller: int) -> list[int]:
    """Wait until nothing of the process group of ``caller`` runs but it and the processes it started itself.

    The caller leads its group. It starts the fork server and the resource tracker itself; the fork server starts
    evaluate's processes, which start ffmpeg. A zombie, a process that has ended but that its parent has not waited
    for yet, does not run.

    Returns:
        The other processes of the group that still run after ``seconds`` at most.

    """
    deadline = time.monotonic() + seconds
    while True:
        ps = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,pgid=,stat="], capture_output=True, text=True, check=True)
        left = [
            int(pid)
            for pid, ppid, pgid, stat in (line.split() for line in ps.stdout.splitlines())
            if int(pgid) == caller and caller not in (int(pid), int(ppid)) and not stat.startswith("Z")
        ]
        if not left or time.monotonic() > deadline:
            return left
        time.sleep(0.02)


@pytest.mark.parametrize("moment", ["asked", "made"])
@pytest.mark.parametrize(("task", "start"), [("decode_luma", 1), ("_work", 3)], ids=["first-start", "measuring"])
def test_ctrl_c_while_evaluate_starts_a_process_leaves_none_behind(
    tmp_path: Path, task: str, start: int, moment: str
) -> None:
    """Check that Ctrl-C while evaluate starts a process kills that process too, which the fork server has made.

    SIGINT comes once the fork server has been asked for the process, or as the process's id is about to be read; at
    the first start (of the decoding process, which also starts the fork server and the resource tracker), or at the
    start of the second measuring process, while the first runs a task of a minute. While the caller handles the
    KeyboardInterrupt, nothing runs but it and the two processes it started itself; then it ends by the interrupt
    within seconds, and so does everything else. Without a thread of its own for the start, the process just made
    would run on, unknown to the caller, for as long as the caller runs; and where the resource tracker waits at exit
    without a time limit (Python 3.12 from 3.12.10, 3.13.3 to 3.13.13, 3.14.0 to 3.14.4), the caller would never end:
    it would wait for the tracker, the tracker for that process, and the process for the caller.

    """
    caller = _start_caller(tmp_path, task, False, _CTRL_C_AT_A_START, [str(start), moment, "holds"])
    try:
        _log_once(tmp_path, lambda lines: "interrupted" in lines, caller)
        left = _left_running(10, caller.pid)
        assert left == [], f"still running while the caller handles the interrupt: {left}"
        (tmp_path / "end").write_text("")
        ending = time.monotonic()
        caller.wait(timeout=30)
        took = time.monotonic() - ending
        running, in_group = _running_after(10, [], caller.pid)
    finally:
        _kill_group(caller, tmp_path)
    last = (tmp_path / "err.txt").read_text().splitlines()[-1]
    assert (caller.returncode, last) == (-signal.SIGINT, "KeyboardInterrupt")
    assert took < 10, f"the caller took {took:.1f} s to end"
    assert (running, in_group) == ([], False)


def test_a_program_that_ctrl_c_ends_while_evaluate_starts_a_process_waits_for_the_start(tmp_path: Path) -> None:
    """Check that a program that Ctrl-C ends while evaluate starts a process waits for that start, then leaves nothing.

    The caller does not catch the KeyboardInterrupt, and the start of the second measuring process, interrupted as the
    process's id is about to be read, goes on only a second after evaluate has raised, once the program has begun to
    end. The program waits for it: the start reads the process's id before the program's exit handlers run. Then the
    program ends by the interrupt within seconds, leaving nothing it started running.

    """
    caller = _start_caller(tmp_path, "_work", False, _CTRL_C_AT_A_START, ["3", "made", "ends"])
    try:
        _log_once(tmp_path, lambda lines: "interrupted" in lines, caller)
        ending = time.monotonic()
        caller.wait(timeout=30)
        took = time.monotonic() - ending
        running, in_group = _running_after(10, [], caller.pid)
    finally:
        _kill_group(caller, tmp_path)
    last = (tmp_path / "err.txt").read_text().splitlines()[-1]
    assert (caller.returncode, last) == (-signal.SIGINT, "KeyboardInterrupt")
    lines = (tmp_path / "log.txt").read_text().splitlines()
    assert [line for line in lines if line in ("started", "exit")] == ["started", "exit"]
    assert took < 10, f"the caller took {took:.1f} s to end"
    assert (running, in_group) == ([], False)


def test_ctrl_c_ends_the_program_while_evaluate_in_a_daemon_thread_starts_a_process(tmp_path: Path) -> None:
    """Check that Ctrl-C ends a program at once while evaluate, in a daemon thread, starts a process that hangs.

    Ctrl-C interrupts the main thread only, so any other thread starts its processes itself; a daemon thread's start
    then does not keep the program from ending. Here evaluate's first start hangs before the fork
    server is asked for the process. At SIGINT to the caller, its main thread raises, and the program ends by the
    interrupt within seconds, leaving nothing it started running.

    """
    caller = _start_caller(tmp_path, "decode_luma", False, _CTRL_C_AT_A_START, ["1", "hangs", "ends", "daemon"])
    try:
        _log_once(tmp_path, lambda lines: "hanging" in lines, caller)
        os.kill(caller.pid, signal.SIGINT)
        ending = time.monotonic()
        caller.wait(timeout=30)
        took = time.monotonic() - ending
        running, in_group = _running_after(10, [], caller.pid)
    finally:
        _kill_group(caller, tmp_path)
    last = (tmp_path / "err.txt").read_text().splitlines()[-1]
    assert (caller.returncode, last) == (-signal.SIGINT, "KeyboardInterrupt")
    assert took < 10, f"the program took {took:.1f} s to end"
    assert (running, in_group) == ([], False)


def test_ctrl_c_stops_evaluate_while_a_start_hangs(tmp_path: Path) -> None:
    """Check that Ctrl-C stops evaluate at once while it starts a process that hangs, and a second ends the program.

    The start of the second measuring process hangs before the fork server is asked for it, as when the fork server
    does not answer. At SIGINT to the caller alone, evaluate raises within seconds. The program may then wait for that
    start as it ends; a second SIGINT ends it within seconds, and nothing it started is left running.

    """
    caller = _start_caller(tmp_path, "_work", False, _CTRL_C_AT_A_START, ["3", "hangs", "holds"])
    try:
        _log_once(tmp_path, lambda lines: "hanging" in lines, caller)
        os.kill(caller.pid, signal.SIGINT)
        stopped = time.monotonic()
        _log_once(tmp_path, lambda lines: "interrupted" in lines, caller)
        took = time.monotonic() - stopped
        (tmp_path / "end").write_text("")
        deadline = time.monotonic() + 30
        while (tmp_path / "err.txt").read_text().splitlines()[-1:] != ["KeyboardInterrupt"]:  # raised to the top
            assert time.monotonic() < deadline, (tmp_path / "err.txt").read_text()
            time.sleep(0.02)
        caller.send_signal(signal.SIGINT)
        ending = time.monotonic()
        caller.wait(timeout=30)
        ended = time.monotonic() - ending
        running, in_group = _running_after(10, [], caller.pid)
    finally:
        _kill_group(caller, tmp_path)
    assert caller.returncode == -signal.SIGINT
    assert took < 10, f"evaluate took {took:.1f} s to stop"
    assert ended < 10, f"the program took {ended:.1f} s to end after the second SIGINT"
    assert (running, in_group) == ([], False)


@pytest.mark.parametrize("reached", ["main", "starting"], ids=["main-thread", "starting-thread"])
def test_ctrl_c_while_a_process_starts_kills_it_once_it_has_started(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reached: str
) -> None:
    """Check that SIGINT while a process starts raises KeyboardInterrupt, and kills the process once it has started.

    The start runs in a thread of its own while the main thread waits for it, and Python raises the KeyboardInterrupt
    in the main thread. SIGINT to the main thread stops that wait at once, and the start, held until then, kills its
    process as it ends. SIGINT to the starting thread, half a second into the start, is seen in the main thread only
    once the wait ends, after the process has started: the main thread then kills it.

    """
    _script_as_main(tmp_path, monkeypatch)  # which also puts multiprocessing's function back after the test
    multiprocessing.set_forkserver_preload([metrics.__name__])  # as evaluate does: not the main module
    launch = metrics._Process._Popen
    raised = threading.Event()
    main = threading.get_ident()  # this test's thread, the main thread

    def interrupted(process: metrics._Process) -> object:
        """Send SIGINT to the main thread or to this one, as Ctrl-C might, then start ``process``."""
        if reached == "main":
            signal.pthread_kill(main, signal.SIGINT)
            raised.wait(timeout=10)  # until the main thread has stopped waiting for this start
        else:
            time.sleep(0.5)  # the main thread waits for this start by now
            signal.raise_signal(signal.SIGINT)
        return launch(process)

    monkeypatch.setattr(metrics._Process, "_Popen", staticmethod(interrupted))
    process = metrics._Context().Process(target=time.sleep, args=(30,))
    handler = signal.signal(signal.SIGINT, signal.default_int_handler)  # Python's own, which raises KeyboardInterrupt
    try:
        with pytest.raises(KeyboardInterrupt):
            process.start()
    finally:
        raised.set()
        signal.signal(signal.SIGINT, handler)
    deadline = time.monotonic() + 10
    while process.exitcode is None and time.monotonic() < deadline:  # the start may still end in another thread
        time.sleep(0.02)
    assert process.exitcode == -signal.SIGKILL


_CTRL_C_WHILE_WAITING = """\
import multiprocessing.util
import os
import signal
import sys
from pathlib import Path

import long_tasks
from comfyui_video_denoise import metrics

metrics._work = long_tasks._work
results, interrupted = metrics._results, []
TAKING = {"lock": ("acquire", "__enter__"), "RLock": ("acquire", "__enter__"), "SimpleQueue": ("get",)}


def interrupt(frame: object, event: str, arg: object) -> None:
    \"\"\"Send SIGINT once, right after a call returns that takes a lock or an item from a queue.\"\"\"
    taker, name = type(getattr(arg, "__self__", None)).__name__, getattr(arg, "__name__", "")
    if event == "c_return" and not interrupted and name in TAKING.get(taker, ()):
        interrupted.append(True)
        long_tasks.note(f"interrupted after {taker}.{name}")
        signal.raise_signal(signal.SIGINT)


def measuring_results(futures: list) -> list:
    \"\"\"Wait for the results of ``futures`` as evaluate does; for the frame pairs, with SIGINT forced in.\"\"\"
    if len(futures) == 3:  # the frame pairs, not the decoding or the first measuring process's start
        sys.setprofile(interrupt)  # in this thread, the main thread, only
    try:
        return results(futures)
    finally:
        sys.setprofile(None)


metrics._results = measuring_results
Path("tempdir.txt").write_text(multiprocessing.util.get_temp_dir())  # which a killed caller cannot remove
long_tasks.note(f"caller {os.getpid()}")
metrics.evaluate({"base": metrics.Source(Path("a.mov"))}, n=4, width=128, height=96, cache_dir="cache", workers=2)
"""


def test_ctrl_c_while_evaluate_waits_for_results_leaves_nothing_behind(tmp_path: Path) -> None:
    """Check that Ctrl-C forced into evaluate's wait for results ends the caller at once and leaves nothing running.

    SIGINT comes right after the wait for the frame pairs' results first takes a lock or an item from a queue in the
    caller's main thread, while one frame pair takes a minute. The caller ends by the interrupt within seconds, and
    nothing it started is left running. Were that wait concurrent.futures.wait, which takes every future's lock in the
    waiting thread, the interrupt would come with one of them held: the pool's manager thread would wait for that lock
    for ever to end the future, the pool's shutdown would wait for that thread, and the caller would not end.

    """
    caller = _start_caller(tmp_path, "_work", False, _CTRL_C_WHILE_WAITING)
    try:
        _log_once(tmp_path, lambda lines: any(line.startswith("interrupted") for line in lines), caller)
        ending = time.monotonic()
        caller.wait(timeout=30)
        took = time.monotonic() - ending
        running, in_group = _running_after(10, [], caller.pid)
    finally:
        _kill_group(caller, tmp_path)
    last = (tmp_path / "err.txt").read_text().splitlines()[-1]
    assert (caller.returncode, last) == (-signal.SIGINT, "KeyboardInterrupt")
    assert took < 10, f"the caller took {took:.1f} s to end"
    assert (running, in_group) == ([], False)


_START_FAILS = '''\
"""Stand-ins with which every measuring process but the first to start loads the maps of maps.npz, and fails."""

import os

import long_tasks
from comfyui_video_denoise import metrics


def _init(caches: dict[str, str], regions: str | None, *args: int) -> None:
    """Set up this process as metrics._init does; unless it is the first to start, with the maps of maps.npz."""
    try:
        os.close(os.open("first", os.O_CREAT | os.O_EXCL))  # made by the first process to start
    except FileExistsError:
        regions = "maps.npz"
    metrics._init(caches, regions, *args)


def _work(t: int) -> dict:
    """Work as long_tasks._work does; in a process that could not start, raise the error it kept, at once."""
    return long_tasks.measure(t) if metrics._G["error"] else long_tasks._work(t)
'''

_LATER_START_FAILS = """\
import multiprocessing.util
import os
from pathlib import Path

import long_tasks
import start_fails
from comfyui_video_denoise import metrics

metrics._init, metrics._work = start_fails._init, start_fails._work
Path("tempdir.txt").write_text(multiprocessing.util.get_temp_dir())  # which a killed caller cannot remove
long_tasks.note(f"caller {os.getpid()}")
metrics.evaluate({"base": metrics.Source(Path("a.mov"))}, n=4, width=128, height=96, cache_dir="cache", workers=2)
"""


def test_a_measuring_process_that_cannot_start_while_another_measures_shows_where_it_failed(tmp_path: Path) -> None:
    """Check that a measuring process that cannot start after another has started stops evaluate with its traceback.

    The first measuring process starts, and takes a frame pair of a minute. The second cannot load the region maps,
    whose arrays are cut off behind headers that read, and raises the error it kept as it takes a frame pair,
    whichever pair that is. The caller stops with that error, chained from the traceback of the failure in that
    process, which names the line of _init that loads the maps; nothing the caller started is left running. Without
    the traceback kept with the error, the caller's traceback would show only the line of _work that raises it.

    """
    _maps_cut_off(tmp_path / "maps.npz")
    (tmp_path / "start_fails.py").write_text(_START_FAILS)
    caller = _start_caller(tmp_path, "_work", False, _LATER_START_FAILS)
    try:
        caller.wait(timeout=30)
        running, in_group = _running_after(10, [], caller.pid)
    finally:
        _kill_group(caller, tmp_path)
    err = (tmp_path / "err.txt").read_text()
    failed = "a measuring process could not load the region maps in maps.npz: ValueError: EOF: reading array data"
    assert caller.returncode == 1, err
    assert err.splitlines()[-1].startswith(f"RuntimeError: {failed}")
    assert _LOADING_THE_MAPS in err
    assert (running, in_group) == ([], False)


def test_evaluate_texture_follows_edges_not_noise(tmp_path: Path) -> None:
    """Check texture on stripes beside a flat area: denoising keeps it, blurring the stripes lowers it."""
    x = np.arange(256)
    stripes = np.where(x < 128, np.where(x // 8 % 2 == 0, 0.35, 0.65), 0.5)  # 8-px stripes, then flat grey
    kernel = np.exp(-0.5 * (np.arange(-6, 7) / 1.5) ** 2)
    blurred = np.convolve(np.pad(stripes, 6, mode="edge"), kernel / kernel.sum(), mode="valid")  # sigma 1.5

    def grey(profile: np.ndarray) -> torch.Tensor:
        """Return a 256x192 grey picture whose columns follow ``profile``."""
        return torch.from_numpy(profile).float()[None, :, None].expand(192, 256, 3)

    res = evaluate(
        {
            "base": _noisy(tmp_path / "base.mov", grey(stripes), 0.03, seed=1, n=4),
            "denoised": _noisy(tmp_path / "denoised.mov", grey(stripes), 0.003, seed=2, n=4),
            "soft": _noisy(tmp_path / "soft.mov", grey(blurred), 0.003, seed=3, n=4),
        },
        n=4,
        width=256,
        height=192,
        cache_dir=tmp_path / "cache",
        workers=2,
    )
    s = {v: r["all"] for v, r in res["summary"].items()}
    assert s["denoised"]["grain"] < 0.5 * s["base"]["grain"]
    assert s["denoised"]["texture"] == pytest.approx(s["base"]["texture"], rel=0.05)  # the same edges, less noise
    assert s["soft"]["texture"] < 0.5 * s["base"]["texture"]  # softer edges


def test_evaluate_reads_region_maps_at_clip_frame_numbers(tmp_path: Path) -> None:
    """Check that region maps are read at clip frame numbers, and that each region is measured on its own pixels."""
    p = np.zeros((10, 48, 64), np.uint8)  # person and head maps for clip frames 0-9, at a quarter of 256x192
    hd = np.zeros_like(p)
    p[2:8, :, :32] = 255  # in clip frames 2-7, the compared window, a person fills the left half...
    hd[2:8, 4:22, 4:30] = 255  # ...with a 104x72-pixel head at its top
    np.savez(tmp_path / "regions.npz", P=p, Hd=hd)
    # Smooth random detail of +-0.1, which the optical flow can follow everywhere: on a smooth gradient alone it finds
    # motion of a pixel or more in some frame pairs, and those pairs lose most of their measured pixels.
    coarse = torch.rand(1, 1, 24, 32, generator=torch.Generator().manual_seed(0))
    detail = torch.nn.functional.interpolate(coarse, size=(192, 256), mode="bilinear", align_corners=False)
    pic = noisy_static(h=192, w=256)[0] + (0.2 * detail[0, 0] - 0.1)[..., None]
    person_columns = (torch.arange(256) < 128).float()[:, None]
    res = evaluate(
        {
            "base": _noisy(tmp_path / "base.mov", pic, 0.005, seed=1, n=6),
            "noisy_person": _noisy(tmp_path / "person.mov", pic, 0.005 + 0.03 * person_columns, seed=2, n=6),
        },
        n=6,
        width=256,
        height=192,
        cache_dir=tmp_path / "cache",
        regions=tmp_path / "regions.npz",
        region_first=2,  # the files hold clip frames 2-7
        workers=2,
    )
    s = res["summary"]
    assert res["frames"] == [2, 3, 4, 5, 6]
    assert list(s["base"]) == ["all", "bg", "body", "head", "face"]
    person, base = np.array(res["per_frame_crawl_face"]["noisy_person"]), np.array(res["per_frame_crawl_face"]["base"])
    assert person.shape == base.shape == (5,)
    assert (person > 2 * base).all()  # a frame pair whose maps showed no face would give NaN
    for k in ("body", "head", "face"):
        assert s["noisy_person"][k]["crawl"] > 2 * s["base"][k]["crawl"]
    assert s["noisy_person"]["bg"]["crawl"] == pytest.approx(s["base"]["bg"]["crawl"], rel=0.3)


def test_report_puts_each_metric_under_its_own_heading() -> None:
    """Check that each section tabulates its own metric, the base first, as a change except drift, which is absolute."""
    base = {"crawl": 1.0, "crawl_lf": 2.0, "grain": 3.0, "texture": 4.0, "drift": 5.0, "spikes": 6.0}
    summary = {"new": {"all": {m: x / 2 for m, x in base.items()}}, "base": {"all": base}}  # the base listed last
    headings = {
        "Crawl (frame-to-frame boiling)": "crawl",
        "Phone-scale crawl (blotchy, sigma 2.5)": "crawl_lf",
        "Grain within each frame": "grain",
        "Crawl spikes (95th percentile frame)": "spikes",
        "Edge/texture energy": "texture",
        "Drift from the original (absolute)": "drift",
    }
    sections = report(summary, "t").split("\n## ")[1:]
    assert [section.split("\n", 1)[0] for section in sections] == list(headings)
    for section, m in zip(sections, headings.values(), strict=True):
        new = "2.50" if m == "drift" else "-50%"
        assert f"| base | {base[m]:.2f} |\n| new | {new} |" in section


def test_table_writes_n_a_where_a_change_cannot_be_computed() -> None:
    """Check n/a for a change against a base of 0 or NaN or from a NaN value, and the value in every other cell."""
    nan = float("nan")
    base = {"all": 0.0, "bg": nan, "body": 2.0, "head": 2.0, "face": 0.0}
    new = {"all": 1.0, "bg": 1.0, "body": nan, "head": 1.0, "face": 0.0}
    summary = {v: {k: {"crawl": x} for k, x in values.items()} for v, values in (("base", base), ("new", new))}
    assert table(summary, ["base", "new"], "crawl") == (
        "| version | all | bg | body | head | face |\n"
        "|---|---|---|---|---|---|\n"
        "| base | 0.00 | nan | 2.00 | 2.00 | 0.00 |\n"
        "| new | n/a | n/a | n/a | -50% | n/a |\n"
    )
    assert table(summary, ["base", "new"], "crawl", ratio=False).endswith("| new | 1.00 | 1.00 | nan | 1.00 | 0.00 |\n")
    zeros = {v: {"all": dict.fromkeys((*METRICS, "spikes"), 0.0)} for v in ("base", "new")}
    assert "| new | n/a |" in report(zeros, "t")  # a base of 0 in every metric


@needs_font
def test_side_by_side_puts_the_panels_next_to_each_other(tmp_path: Path, two_versions: dict[str, Path]) -> None:
    """Check the size and length of a looped side-by-side review."""
    out = review.side_by_side(
        [review.Panel(two_versions["base"], "BASE"), review.Panel(two_versions["clean"], "NEW")],
        tmp_path / "sbs.mp4",
        width=256,
        height=192,
        n=6,
        loops=2,
    )
    info = probe(out)
    assert (info.width, info.height, info.frames) == (512, 192, 12)


@needs_font
def test_side_by_side_excerpt_shows_each_panels_window(tmp_path: Path) -> None:
    """Check a looped excerpt of a panel at @2 next to one at @0: each frame pairs the right frames, tagged BT.709."""
    ref = replace(_ramp(tmp_path / "ref.mov", 128, 192), first=2)
    new = _ramp(tmp_path / "new.mov", 128, 192)
    out = review.side_by_side([ref, new], tmp_path / "sbs.mp4", width=128, height=192, n=4, loops=2)
    assert probe(out).frames == 8
    below_captions = read_frames(out, 0, 8, 256, 192)[:, 120:]
    left = below_captions[:, :, 8:120].mean(dim=(1, 2, 3))  # clear of the white line at columns 126-129
    right = below_captions[:, :, 136:248].mean(dim=(1, 2, 3))
    # Frames are 0.089 apart in level, and the encode moves a grey by less than 0.01.
    assert left.tolist() == pytest.approx([_level(t) for t in (2, 3, 4, 5) * 2], abs=0.02)
    assert right.tolist() == pytest.approx([_level(t) for t in (0, 1, 2, 3) * 2], abs=0.02)
    assert ffprobe_streams(out, "color_range,color_space,color_transfer,color_primaries", select="v:0") == [
        {"color_range": "tv", "color_space": "bt709", "color_transfer": "bt709", "color_primaries": "bt709"}
    ]


@needs_font
def test_side_by_side_of_whole_clips_ends_with_the_shortest_clip(tmp_path: Path) -> None:
    """Check whole clips side by side: they play together until the shortest one ends, over the reference's sound."""
    ramp = _ramp(tmp_path / "ramp.mov", 64, 48)  # 10 frames
    ref = replace(ramp, path=with_tone(ramp.path, tmp_path / "ref.mov", "pcm_s16le"))  # the same, with sound
    short = _flat(tmp_path / "short.mov", 0.7, 64, 48)  # 4 frames, no sound, like a render of the start only
    info = probe(review.side_by_side([ref, short], tmp_path / "sbs.mp4", width=64, height=48))
    assert (info.width, info.height, info.frames) == (128, 48, 4)  # not 10, with the short clip's last frame held
    [audio] = ffprobe_streams(tmp_path / "sbs.mp4", "codec_name,duration", select="a")
    assert (audio["codec_name"], float(audio["duration"])) == ("aac", pytest.approx(0.16, abs=1e-6))  # 4 frames


@needs_font
def test_ab_split_and_grid_layouts(tmp_path: Path, two_versions: dict[str, Path]) -> None:
    """Check the size and length of the one-after-the-other, split-screen and grid reviews."""
    base, new = review.Panel(two_versions["base"], "BASE"), review.Panel(two_versions["clean"], "NEW")
    ab = probe(review.ab(base, new, tmp_path / "ab.mp4", n=6, loops=2))
    assert (ab.width, ab.height, ab.frames) == (256, 192, 24)  # each version looped twice, one after the other
    split = probe(review.split(base, new, tmp_path / "split.mp4", width=256, height=192, x=100, n=6, loops=1))
    assert (split.width, split.height, split.frames) == (256, 192, 6)
    grid = probe(review.grid([base, new, base], tmp_path / "grid.mp4", crop=(64, 48, 10, 20), n=6, loops=1))
    assert (grid.width, grid.height, grid.frames) == (128, 96, 6)  # 2 columns, the empty fourth cell is black


@needs_font
def test_ab_excerpt_starts_each_input_at_its_first_frame(tmp_path: Path) -> None:
    """Check that an A/B excerpt plays frames FIRST..FIRST+n-1 of the reference, then those of the version."""
    ref = replace(_ramp(tmp_path / "ref.mov", 256, 192), first=2)
    new = replace(_ramp(tmp_path / "new.mov", 256, 192), first=6)
    out = review.ab(ref, new, tmp_path / "ab.mp4", n=3, loops=1)
    assert probe(out).frames == 6
    levels = read_frames(out, 0, 6, 256, 192)[:, 120:].mean(dim=(1, 2, 3))  # below the captions
    # Frames are 0.089 apart in level, and the encode moves a grey by less than 0.01.
    assert levels.tolist() == pytest.approx([_level(t) for t in (2, 3, 4, 6, 7, 8)], abs=0.02)


@needs_font
def test_side_by_side_and_ab_excerpts_at_frame_0_play_only_their_window(tmp_path: Path) -> None:
    """Check looped excerpts of 10-frame clips at @0 side by side and A/B: frames 0..n-1 only, ``loops`` times."""
    a, b = _ramp(tmp_path / "a.mov", 128, 192), _ramp(tmp_path / "b.mov", 128, 192)
    sbs = review.side_by_side([a, b], tmp_path / "sbs.mp4", width=128, height=192, n=4, loops=2)
    ab = review.ab(a, b, tmp_path / "ab.mp4", n=3, loops=2)
    assert [probe(out).frames for out in (sbs, ab)] == [8, 12]
    pairs = read_frames(sbs, 0, 8, 256, 192)[:, 120:]  # below the captions, clear of the white line at the join
    for cols in (slice(8, 120), slice(136, 248)):
        levels = pairs[:, :, cols].mean(dim=(1, 2, 3))
        # Frames are 0.089 apart in level, and the encode moves a grey by less than 0.01.
        assert levels.tolist() == pytest.approx([_level(t) for t in (0, 1, 2, 3) * 2], abs=0.02)
    levels = read_frames(ab, 0, 12, 128, 192)[:, 120:].mean(dim=(1, 2, 3))
    assert levels.tolist() == pytest.approx([_level(t) for t in (0, 1, 2) * 4], abs=0.02)


@needs_font
def test_split_and_grid_excerpts_at_frame_0_play_only_their_window(tmp_path: Path) -> None:
    """Check excerpts of 10-frame clips at @0 split and in a grid: frames 0..n-1 only."""
    a, b = _ramp(tmp_path / "a.mov", 128, 192), _ramp(tmp_path / "b.mov", 128, 192)
    split = review.split(a, b, tmp_path / "split.mp4", width=128, height=192, n=4, loops=1)
    grid = review.grid([a, b], tmp_path / "grid.mp4", n=4, loops=1)
    assert [probe(out).frames for out in (split, grid)] == [4, 4]
    for out, height in ((split, 192), (grid, 96)):  # the left half, below the caption and clear of the split line
        levels = read_frames(out, 0, 4, 128, height)[:, height // 2 + 24 :, 8:56].mean(dim=(1, 2, 3))
        assert levels.tolist() == pytest.approx([_level(t) for t in range(4)], abs=0.02)


@needs_font
def test_ab_of_whole_clips_plays_the_reference_audio_under_both(tmp_path: Path) -> None:
    """Check a whole-clip A/B whose version has no sound: both clips play, and the reference's sound under each."""
    flat = _flat(tmp_path / "flat.mov", 0.2, 64, 48)  # 4 frames, 0.16 s
    ref = replace(flat, path=with_tone(flat.path, tmp_path / "ref.mov", "pcm_s16le"))  # the same, with sound
    new = _flat(tmp_path / "new.mov", 0.7, 64, 48)  # no audio, like most renders from ComfyUI
    out = review.ab(ref, new, tmp_path / "ab.mp4")
    assert probe(out).frames == 8
    [ref_audio] = ffprobe_streams(ref.path, "duration", select="a")
    [out_audio] = ffprobe_streams(out, "codec_name,duration", select="a")
    assert out_audio["codec_name"] == "aac"
    # The reference's sound (0.139 s, cut to whole audio frames) starts again with the second clip, at 0.16 s, so the
    # track lasts about 0.30 s; under the first clip only it would stop at 0.139 s.
    assert float(out_audio["duration"]) > 1.5 * float(ref_audio["duration"])


@needs_font
def test_side_by_side_of_whole_clips_starts_at_each_panels_first_frame_with_the_sound_in_step(tmp_path: Path) -> None:
    """Check whole clips at @3 and @5 side by side: each starts at its own first frame, the sound with the first one."""
    ramp = _ramp(tmp_path / "ramp.mov", 128, 192)  # 10 frames at 25 fps
    ref = replace(ramp, path=_with_late_tone(ramp.path, tmp_path / "ref.mov", 0.12))  # the tone starts with frame 3
    new = replace(_ramp(tmp_path / "new.mov", 128, 192), first=5)
    sbs = review.side_by_side([replace(ref, first=3), new], tmp_path / "sbs.mp4", width=128, height=192)
    at_0 = review.side_by_side([ref, new], tmp_path / "at_0.mp4", width=128, height=192)
    assert [probe(out).frames for out in (sbs, at_0)] == [5, 5]  # until new.mov ends (its frames 5-9)
    first = read_frames(sbs, 0, 1, 256, 192)[0, 120:]
    assert first[:, 8:120].mean().item() == pytest.approx(_level(3), abs=0.02)
    assert first[:, 136:248].mean().item() == pytest.approx(_level(5), abs=0.02)
    # The tone starts with frame 3: at once under the reference from frame 3 on, 0.12 s in under it from frame 0.
    assert _sound_onset(sbs) < 0.01
    assert _sound_onset(at_0) == pytest.approx(0.12, abs=0.01)


@needs_font
def test_ab_of_whole_clips_starts_each_at_its_first_frame_with_the_sound_in_step(tmp_path: Path) -> None:
    """Check a whole-clip A/B of clips at @3 and @5: each plays from its own first frame, the sound with the first."""
    ramp = _ramp(tmp_path / "ramp.mov", 128, 192)  # 10 frames at 25 fps
    ref = replace(ramp, path=_with_late_tone(ramp.path, tmp_path / "ref.mov", 0.12), first=3)  # the tone: frame 3 on
    new = replace(_ramp(tmp_path / "new.mov", 128, 192), first=5)
    out = review.ab(ref, new, tmp_path / "ab.mp4")
    assert probe(out).frames == 12
    levels = read_frames(out, 0, 12, 128, 192)[:, 120:].mean(dim=(1, 2, 3))
    assert levels.tolist() == pytest.approx([_level(t) for t in (*range(3, 10), *range(5, 10))], abs=0.02)
    assert _sound_onset(out) < 0.01


@needs_font
def test_reviews_refuse_a_first_frame_past_the_end_of_the_file(tmp_path: Path) -> None:
    """Check that a whole clip or an excerpt from past its file's last frame raises, and one from that frame plays."""
    ramp = _ramp(tmp_path / "ramp.mov", 64, 48)  # frames 0-9
    ref = replace(ramp, path=with_tone(ramp.path, tmp_path / "ref.mov", "pcm_s16le"))  # the same, with sound
    with pytest.raises(ValueError, match="first frame 10 is past its last frame, 9"):
        review.side_by_side([ref, replace(ramp, first=10)], tmp_path / "sbs.mp4", width=64, height=48)
    with pytest.raises(ValueError, match="first frame 10 is past its last frame, 9"):
        review.ab(replace(ramp, first=10), ramp, tmp_path / "ab.mp4", n=4)
    assert list(tmp_path.glob("*.mp4")) == []
    last = review.side_by_side([ramp, replace(ramp, first=9)], tmp_path / "last.mp4", width=64, height=48)
    assert probe(last).frames == 1


@needs_font
@pytest.mark.parametrize("layout", ["side_by_side", "ab", "split", "grid"])
def test_whole_clip_review_whose_reference_has_no_sound_is_silent(tmp_path: Path, layout: str) -> None:
    """Check each layout of whole clips whose reference has no sound: written without sound, the version's ignored."""
    ref = _flat(tmp_path / "ref.mov", 0.2, 64, 48)  # no sound, like every render from ComfyUI
    flat = _flat(tmp_path / "flat.mov", 0.7, 64, 48)
    new = replace(flat, path=with_tone(flat.path, tmp_path / "new.mov", "pcm_s16le"))
    out = tmp_path / "review.mp4"
    if layout == "side_by_side":
        review.side_by_side([ref, new], out, width=64, height=48)
    elif layout == "ab":
        review.ab(ref, new, out)
    elif layout == "split":
        review.split(ref, new, out, width=64, height=48)
    else:
        review.grid([ref, new], out)
    assert probe(out).frames == (8 if layout == "ab" else 4)
    assert ffprobe_streams(out, "codec_type") == [{"codec_type": "video"}]


def _review(
    layout: str, ref: review.Panel, new: review.Panel, out: Path, size: tuple[int, int] = (64, 48), n: int | None = None
) -> Path:
    """Write a review of the reference ``ref`` and the version ``new``; return ``out``.

    Args:
        layout: the review function: "side_by_side", "ab", "split" or "grid".
        ref: the reference.
        new: the version.
        out: the .mp4 to write.
        size: the frame width and height of both.
        n: an excerpt length, played once; None for whole clips.

    """
    width, height = size
    if layout == "side_by_side":
        return review.side_by_side([ref, new], out, width=width, height=height, n=n, loops=1)
    if layout == "ab":
        return review.ab(ref, new, out, n=n, loops=1)
    if layout == "split":
        return review.split(ref, new, out, width=width, height=height, n=n, loops=1)
    return review.grid([ref, new], out, n=n, loops=1)


def _with_sound(src: Path, dst: Path, seconds: float) -> Path:
    """Copy ``src``'s video to ``dst`` with ``seconds`` of a 440 Hz tone (48 kHz PCM), whatever the video's length.

    Returns:
        ``dst``.

    """
    tone = ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={seconds}"]
    remux = ["-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "pcm_s16le"]
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), *tone, *remux, str(dst)], check=True)
    return dst


@needs_font
@pytest.mark.parametrize(
    ("layout", "first", "frames", "longer", "shorter", "clips_end"),
    [
        # The reference from its frame 1 (9 frames, 0.36 s) and the version from its frame 2 (8 frames, 0.32 s).
        ("side_by_side", 1, 8, 0.32, 0.16, (0.32,)),  # until the version, the shorter clip, ends
        ("grid", 1, 8, 0.32, 0.16, (0.32,)),
        ("split", 1, 9, 0.36, 0.16, (0.36,)),  # until the reference, the longer clip, ends
        # One clip after the other, each with the sound up to the end of its own picture (0.36 s, then 0.32 s); a
        # sound that ends sooner is followed by silence until the version starts.
        ("ab", 1, 17, 0.68, 0.52, (0.36, 0.68)),
        # The reference from its start (10 frames, 0.4 s), as without an @FIRST: its sound has no cut at its start.
        ("side_by_side", 0, 8, 0.32, 0.2, (0.32,)),
        ("grid", 0, 8, 0.32, 0.2, (0.32,)),
        ("split", 0, 10, 0.4, 0.2, (0.4,)),
        ("ab", 0, 18, 0.72, 0.6, (0.4, 0.72)),
    ],
    ids=lambda value: str(value) if isinstance(value, str) else None,
)
@pytest.mark.parametrize("sound", ["longer", "shorter"])
def test_whole_clip_review_sound_ends_where_its_picture_ends(
    tmp_path: Path,
    layout: str,
    first: int,
    frames: int,
    longer: float,
    shorter: float,
    clips_end: tuple[float, ...],
    sound: str,
) -> None:
    """Check the picture and the sound of whole clips whose reference's sound is longer or shorter than its picture.

    The reference plays from its frame ``first`` to its frame 9 and the version its frames 2-9 (0.32 s at 25 fps).
    The sound starts with the reference's first frame (``first`` / 25 seconds into it), so that much less of a
    one-second tone is left, or of a 0.2 s one. The picture is never cut to the sound; the sound is cut to the
    picture. Encoded as AAC, the sound comes in frames of 1024 samples, but ffprobe reads the stream's duration from
    the MP4's edit list, which keeps the samples the encoder was given, in whole milliseconds: exact for these lengths.

    A longer sound is still heard under the last frame of each clip, at ``clips_end`` seconds. In A/B the length alone
    would not show a first sound cut too soon: the version follows only when the reference's picture ends, after
    silence.

    """
    ramp = _ramp(tmp_path / "ramp.mov", 64, 48)  # 10 frames at 25 fps
    tone = _with_sound(ramp.path, tmp_path / "ref.mov", 1.0 if sound == "longer" else 0.2)
    out = _review(layout, review.Panel(tone, "REF", first), replace(ramp, first=2), tmp_path / "review.mp4")
    assert probe(out).frames == frames
    [audio] = ffprobe_streams(out, "codec_name,duration", select="a")
    assert audio["codec_name"] == "aac"
    assert float(audio["duration"]) == pytest.approx(longer if sound == "longer" else shorter, abs=1e-6)
    if sound == "longer":  # the tone, an eighth of full scale (an RMS of 0.088), in the last frame of each clip
        assert [_loudness(out, end - 0.035, end - 0.005) > 0.05 for end in clips_end] == [True] * len(clips_end)


@needs_font
@pytest.mark.parametrize(
    ("layout", "frames", "heard"),
    [("side_by_side", 4, 0.16), ("grid", 4, 0.16), ("split", 10, 0.4), ("ab", 14, 0.56)],
)
def test_whole_clip_review_cuts_the_sound_to_panels_of_different_lengths(
    tmp_path: Path, layout: str, frames: int, heard: float
) -> None:
    """Check the sound's length when the panels' files differ in length: each panel counts with its own frames.

    The reference has 10 frames (0.4 s) and a one-second tone, the version 4 frames (0.16 s): side by side and in the
    grid the sound ends with the version, in the split picture with the reference, and in A/B under each in turn.

    """
    ramp = _ramp(tmp_path / "ramp.mov", 64, 48)
    ref = review.Panel(_with_sound(ramp.path, tmp_path / "ref.mov", 1.0), "REF")
    out = _review(layout, ref, _flat(tmp_path / "short.mov", 0.7, 64, 48), tmp_path / "review.mp4")
    assert probe(out).frames == frames
    [audio] = ffprobe_streams(out, "duration", select="a")
    assert float(audio["duration"]) == pytest.approx(heard, abs=1e-6)


@needs_font
@pytest.mark.parametrize(("layout", "heard"), [("side_by_side", 1.0), ("ab", 2.0), ("split", 1.0), ("grid", 1.0)])
@pytest.mark.parametrize("count", [-1, 0], ids=["uncounted", "no-frames"])
@pytest.mark.parametrize("which", ["reference", "version"])
def test_whole_clip_review_keeps_the_sound_whole_when_a_frame_count_is_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str, heard: float, count: int, which: str
) -> None:
    """Check that the sound is left whole when ffprobe cannot count a file's frames (in A/B, under each clip).

    A count that is not positive says so: -1 from a file ffprobe cannot count, and 0 as some containers report. It
    may be the reference's or the version's.

    """
    ramp = _ramp(tmp_path / "ramp.mov", 64, 48)  # 10 frames, 0.4 s
    ref = review.Panel(_with_sound(ramp.path, tmp_path / "ref.mov", 1.0), "REF")
    unknown = ref.path if which == "reference" else ramp.path

    def uncounted(path: str | os.PathLike) -> VideoInfo:
        """Probe ``path``, but give ``count`` as the frame count of the file whose frames are to be unknown."""
        info = probe(path)
        return replace(info, frames=count) if Path(path) == unknown else info

    monkeypatch.setattr(review, "probe", uncounted)
    out = _review(layout, ref, ramp, tmp_path / "review.mp4")
    [audio] = ffprobe_streams(out, "duration", select="a")
    assert float(audio["duration"]) == pytest.approx(heard, abs=1e-6)


@needs_font
def test_review_takes_an_excerpt_before_damaged_frames(tmp_path: Path) -> None:
    """Check that frames damaged after the excerpt do not stop a review, although ffmpeg tries to decode them too."""
    good, bad = tmp_path / "good.mov", tmp_path / "bad.mov"
    source = ["-f", "lavfi", "-i", "testsrc2=size=128x96:rate=25:duration=4"]
    subprocess.run(["ffmpeg", "-v", "error", *source, "-c:v", "png", str(good)], check=True)
    packets = ["-select_streams", "v", "-show_entries", "packet=pos", "-of", "csv=p=0"]
    listed = subprocess.run(["ffprobe", "-v", "error", *packets, str(good)], capture_output=True, text=True, check=True)
    start = int(listed.stdout.split()[12].strip(","))
    data = bytearray(good.read_bytes())
    data[start : data.index(b"moov") - 4] = bytes(data.index(b"moov") - 4 - start)
    bad.write_bytes(data)
    out = tmp_path / "out.mp4"
    review.ab(review.Panel(good, "GOOD"), review.Panel(bad, "BAD"), out, n=12, loops=1)
    assert probe(out).frames == 24


@needs_font
@pytest.mark.parametrize(("late", "first"), [("sound", 0), ("sound", 5), ("picture", 0), ("picture", 5)])
def test_whole_clip_review_keeps_the_sound_in_step_where_refs_picture_and_sound_start_apart(
    tmp_path: Path, late: str, first: int
) -> None:
    """Check that the sound keeps its place under REF's picture where one of them starts 0.4 seconds after the other.

    The sound is quiet for its first second. A whole-clip review from frame ``first`` on plays its tone that much
    sooner, and as much sooner or later as REF does.

    """
    ref, out = tmp_path / "ref.mp4", tmp_path / "out.mp4"
    picture = ["-f", "lavfi", "-i", "testsrc2=size=128x96:rate=25:duration=3"]
    sound = ["-f", "lavfi", "-i", "aevalsrc=0.5*sin(2*PI*440*t)*gte(t\\,1):sample_rate=48000:duration=3"]
    delay = ["-itsoffset", "0.4"]
    inputs = [*delay, *picture, *sound] if late == "picture" else [*picture, *delay, *sound]
    encode = ["-fps_mode", "passthrough", "-c:v", "libx264", "-c:a", "aac"]  # no frames repeated for the late start
    subprocess.run(["ffmpeg", "-v", "error", *inputs, *encode, str(ref)], check=True)
    review.split(review.Panel(ref, "REF", first), review.Panel(ref, "SAME", first), out, width=128, height=96)
    assert tone_starts(out) == [pytest.approx(1 + (0.4 if late == "sound" else -0.4) - first / 25, abs=0.01)]


@needs_font
@pytest.mark.parametrize("layout", ["split", "ab"])
def test_whole_clip_review_keeps_the_sounds_of_two_recordings_with_their_pictures(tmp_path: Path, layout: str) -> None:
    """Check a reference of two short recordings joined in one transport stream, whose packets are mixed there."""
    ref, out = tmp_path / "ref.ts", tmp_path / "out.mp4"
    two_recordings(ref, "ac3")
    panels = review.Panel(ref, "REF"), review.Panel(ref, "SAME")
    if layout == "ab":
        review.ab(*panels, out)
    else:
        review.split(*panels, out, width=64, height=48)
    starts = [1, 5] if layout == "split" else [1, 5, 9, 13]
    assert tone_starts(out) == [pytest.approx(start, abs=0.05) for start in starts]


@needs_font
def test_review_of_whole_clips_plays_them_once_whatever_loops_says(tmp_path: Path) -> None:
    """Check that ``loops`` counts only for an excerpt: a whole clip is written with 0 as well."""
    ramp = _ramp(tmp_path / "ramp.mov", 64, 48)  # 10 frames
    out = tmp_path / "out.mp4"
    review.split(review.Panel(ramp.path, "REF"), ramp, out, width=64, height=48, loops=0)
    assert probe(out).frames == 10


@pytest.mark.parametrize("loops", [0, -1])
def test_review_refuses_nonpositive_excerpt_plays(tmp_path: Path, loops: int) -> None:
    """Refuse zero plays before starting ffmpeg, where a repeat count of -1 would loop forever."""
    panel = review.Panel(tmp_path / "missing.mov", "REF")
    out = tmp_path / "out.mp4"
    reason = f"loops must be at least 1 for an excerpt, got {loops}"
    with pytest.raises(ValueError, match=reason):
        review.side_by_side([panel, panel], out, width=64, height=48, n=2, loops=loops, fps="25")
    with pytest.raises(ValueError, match=reason):
        review.ab(panel, panel, out, n=2, loops=loops, fps="25")
    with pytest.raises(ValueError, match=reason):
        review.split(panel, panel, out, width=64, height=48, n=2, loops=loops, fps="25")
    with pytest.raises(ValueError, match=reason):
        review.grid([panel], out, crop=(32, 24, 16, 12), n=2, loops=loops, fps="25")
    assert not out.exists()


def test_side_by_side_and_grid_refuse_too_few_panels(tmp_path: Path) -> None:
    """Check that side_by_side refuses fewer than two panels and grid none, before any file is read or written.

    The panel names a file that does not exist: reading it with ffprobe would raise another ValueError instead
    ("ffprobe cannot read ...").

    """
    missing = review.Panel(tmp_path / "missing.mov", "MISSING")
    for panels in ([], [missing]):
        reason = f"side_by_side takes at least two panels, the reference and a version; got {len(panels)}"
        with pytest.raises(ValueError, match=f"^{reason}$"):
            review.side_by_side(panels, tmp_path / "sbs.mp4", width=64, height=48)
    with pytest.raises(ValueError, match="^grid takes at least one panel, the reference; got 0$"):
        review.grid([], tmp_path / "grid.mp4")
    assert list(tmp_path.iterdir()) == []


@needs_font
@pytest.mark.parametrize("layout", ["side_by_side", "ab", "split", "grid"])
def test_every_layout_reads_and_writes_files_whose_names_ffmpeg_would_misread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    """Check that panels in ``-a.mov`` and ``b:1.mov``, into ``-r.mp4`` or ``r:1.mp4``, give the review of the clips.

    The clips are ``a.mov`` and ``b.mov``, under the same captions; whole clips, so the first panel's sound is looked
    for too. Without ``./``, ffprobe would take ``-a.mov`` for an option, ffmpeg and ffprobe ``b:1.mov`` and
    ``r:1.mp4`` for the protocols "b" and "r", and ffmpeg ``-r.mp4`` for an option.

    """
    monkeypatch.chdir(tmp_path)
    a, b = _flat(Path("a.mov"), 0.2, 64, 48), _flat(Path("b.mov"), 0.7, 64, 48)
    shutil.copyfile(a.path, Path("-a.mov"))
    shutil.copyfile(b.path, Path("b:1.mov"))
    odd_a, odd_b = review.Panel(Path("-a.mov"), a.label), review.Panel(Path("b:1.mov"), b.label)

    def frames(out: Path) -> torch.Tensor:
        """Return every frame of the review ``out``."""
        info = probe(out)
        return read_frames(out, 0, info.frames, info.width, info.height)

    expected = frames(_review(layout, a, b, Path("r.mp4")))
    for out in (Path("-r.mp4"), Path("r:1.mp4")):
        assert _review(layout, odd_a, odd_b, out) == out
        assert torch.equal(frames(out), expected)
    files = ["a.mov", "b.mov", "-a.mov", "b:1.mov", "r.mp4", "-r.mp4", "r:1.mp4"]
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(files)


def _no_ffmpeg(args: list[str], out: str | os.PathLike) -> NoReturn:
    """Stand in for ``review._ff`` where the review must stop before ffmpeg runs."""
    raise AssertionError(f"ran ffmpeg to write {out}")


@pytest.mark.parametrize("layout", ["side_by_side", "ab", "split", "grid"])
def test_every_layout_refuses_a_caption_font_that_is_not_a_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    """Check that a font that does not exist, or a folder, raises FileNotFoundError naming it, before ffmpeg runs."""
    a, b = _flat(tmp_path / "a.mov", 0.2, 64, 48), _flat(tmp_path / "b.mov", 0.7, 64, 48)
    monkeypatch.setattr(review, "_ff", _no_ffmpeg)
    out = tmp_path / "review.mp4"
    for font in (tmp_path / "no such font.ttf", tmp_path):
        monkeypatch.setenv("COMFYUI_VIDEO_DENOISE_FONT", str(font))
        for n in (None, 2):  # whole clips and an excerpt
            with pytest.raises(FileNotFoundError) as refused:
                _review(layout, a, b, out, n=n)
            assert (
                str(refused.value) == f"no caption font file at {font}: set COMFYUI_VIDEO_DENOISE_FONT to a font file"
            )
    assert not out.exists()


@pytest.mark.parametrize("layout", ["side_by_side", "ab", "split", "grid"])
def test_every_layout_refuses_an_out_that_is_one_of_its_panels_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    """Check that an ``out`` that names the reference's or the version's file otherwise raises before either is read.

    Without the check, ffmpeg would write the review over the file it reads. Nothing is captioned before the check, so
    it needs neither the caption font nor ffmpeg's drawtext filter.

    """
    a, b = _flat(tmp_path / "a.mov", 0.2, 64, 48), _flat(tmp_path / "b.mov", 0.7, 64, 48)
    files = {p: p.read_bytes() for p in (a.path, b.path)}
    monkeypatch.setattr(review, "_ff", _no_ffmpeg)
    monkeypatch.setattr(review, "probe", _no_probe)
    monkeypatch.chdir(tmp_path)
    write: dict[str, Callable[[str], Path]] = {
        "side_by_side": lambda out: review.side_by_side([a, b], out, width=64, height=48),
        "ab": lambda out: review.ab(a, b, out),
        "split": lambda out: review.split(a, b, out, width=64, height=48),
        "grid": lambda out: review.grid([a, b], out),
    }
    for out in ("./a.mov", "./b.mov"):
        with pytest.raises(ValueError, match=f"^{re.escape(f'{out} is one of the inputs, which it would replace')}$"):
            write[layout](out)
    assert {p: p.read_bytes() for p in files} == files
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.mov", "b.mov"]


@needs_font
def test_caption_draws_labels_with_colons_in_full(tmp_path: Path) -> None:
    """Check that a label with colons is drawn whole: its box is as wide as with dots in the colons' place."""
    pic = _flat(tmp_path / "pic.mov", 0.7, 256, 192)
    panels = [replace(pic, label="AB:CD:EF"), replace(pic, label="AB.CD.EF")]
    out = review.side_by_side(panels, tmp_path / "sbs.mp4", width=256, height=192, n=1, loops=1)
    frame = read_frames(out, 0, 1, 512, 192)[0]
    colons, dots = _box_columns(frame, slice(0, 250)), _box_columns(frame, slice(258, 512))
    assert dots > 100
    assert abs(colons - dots) <= 4


def _drawn(filtergraph: str) -> bytes:
    """Return the RGB bytes of a grey 640x120 frame drawn on by ``filtergraph``; check that ffmpeg printed nothing."""
    args = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=gray:s=640x120:d=0.04:r=25", "-vf", filtergraph]
    r = subprocess.run(
        [*args, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=False
    )
    assert (r.returncode, r.stderr) == (0, b"")
    return r.stdout


@needs_font
@pytest.mark.parametrize(
    "label",
    ["NR 50%", "%{n} %%{eif:n:d}", "it's a \\ b\\", 'a:b,c;[d]=e "q" 100%', " both ends ", "\ttab and newline\n"],
    ids=["percent", "expansions", "quote-backslash", "separators", "spaces", "tab-newline"],
)
def test_caption_draws_the_label_as_written(tmp_path: Path, label: str) -> None:
    """Check that a caption looks exactly like the label drawn from a file with drawtext's text expansion off."""
    (tmp_path / "label.txt").write_text(label + "\n")  # drawtext drops the last line break of a text file
    literal = review.caption("").replace("text=''", f"textfile={tmp_path / 'label.txt'}:expansion=none")
    assert _drawn(review.caption(label)) == _drawn(literal)


# Characters that the filter's option parser or the filter-graph parser read, end a filter or one of its options, or
# that drawtext's text expansion reads (which the font's path does not pass).
_ODD = " \\':,;[]%="


@needs_font
@pytest.mark.parametrize(
    "where",
    [*(f"d{c}x/f{c}g.ttf" for c in _ODD), " lead and trail /  font.ttf  "],
    ids=["space", "backslash", "quote", "colon", "comma", "semicolon", "open", "close", "percent", "equals", "ends"],
)
def test_caption_draws_with_a_font_at_a_path_with_characters_ffmpeg_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    """Check that a caption looks the same with a copy of the font at ``where`` (relative) as at the font's own path.

    The last path starts and ends with spaces, which the option parser would drop. A path that ffmpeg misread would
    stop it, or make drawtext fall back on fontconfig's default face, whose pixels differ.

    """
    font = config.caption_font().absolute()
    monkeypatch.setenv("COMFYUI_VIDEO_DENOISE_FONT", str(font))
    monkeypatch.chdir(tmp_path)
    Path(where).parent.mkdir()
    shutil.copyfile(font, where)
    plain = _drawn(review.caption("Ag Wy"))
    monkeypatch.setenv("COMFYUI_VIDEO_DENOISE_FONT", where)
    assert _drawn(review.caption("Ag Wy")) == plain


def _pixels(path: Path) -> bytes:
    """Return the RGB bytes of every frame of the video ``path``."""
    args = ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    return subprocess.run(args, capture_output=True, check=True).stdout


@needs_font
@pytest.mark.parametrize("layout", ["side_by_side", "ab", "split", "grid"])
def test_every_layout_draws_its_captions_with_a_font_at_a_path_of_odd_characters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    """Check that captions drawn with a copy of the font at a path full of odd characters match those of the font.

    Every character in ``_ODD`` is in the folder's name and the file's, each of which starts and ends with a space.
    A path that ffmpeg misread would stop it, or make drawtext fall back on fontconfig's default face, whose pixels
    differ unless that face is the font itself (with Ubuntu's DejaVu fonts, it is DejaVu Sans, not the bold face).

    """
    font = config.caption_font()
    odd = tmp_path / f" {_ODD} fonts {_ODD} " / f" {_ODD} {font.name} "
    odd.parent.mkdir()
    shutil.copyfile(font, odd)
    a = replace(_flat(tmp_path / "a.mov", 0.2, 128, 96), label="Ag")
    b = replace(_flat(tmp_path / "b.mov", 0.7, 128, 96), label="Wy")
    plain = _pixels(_review(layout, a, b, tmp_path / "plain.mp4", (128, 96), n=1))
    monkeypatch.setenv("COMFYUI_VIDEO_DENOISE_FONT", str(odd))
    assert _pixels(_review(layout, a, b, tmp_path / "odd.mp4", (128, 96), n=1)) == plain


def _no_probe(path: object) -> None:
    """Stand in for ``probe`` where the review must not read the input's properties."""
    raise AssertionError(f"probed {path} although the caller gave every value")


@needs_font
def test_split_defaults_to_the_middle_and_the_references_frame_rate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check the split point and frame rate taken from the input, and that given values are used as they are."""
    dark, light = _flat(tmp_path / "dark.mov", 0.2, 256, 192), _flat(tmp_path / "light.mov", 0.7, 256, 192)
    default = review.split(dark, light, tmp_path / "default.mp4", width=256, height=192, n=4, loops=1)
    monkeypatch.setattr(review, "probe", _no_probe)
    given = review.split(dark, light, tmp_path / "given.mp4", width=256, height=192, x=64, n=4, loops=1, fps="25/1")
    monkeypatch.undo()
    for out, x in ((default, 128), (given, 64)):
        info = probe(out)
        assert (info.width, info.height, info.frames, info.fps) == (256, 192, 4, "25/1")
        below_captions = read_frames(out, 0, 1, 256, 192)[0, 120:]
        assert below_captions[:, : x - 8].mean() < 0.3  # the reference left of the split
        assert below_captions[:, x + 8 :].mean() > 0.6  # the version right of it
        assert below_captions[:, x - 1 : x + 1].mean() > 0.85  # the white line on the split


@needs_font
def test_default_split_keeps_every_column_when_half_the_width_is_odd(tmp_path: Path) -> None:
    """Check that an 854-pixel-wide clip, whose half (427) is odd, splits at 426 and keeps all 854 columns."""
    dark, light = _flat(tmp_path / "dark.mov", 0.2, 854, 480), _flat(tmp_path / "light.mov", 0.7, 854, 480)
    out = review.split(dark, light, tmp_path / "split.mp4", width=854, height=480, n=2, loops=1)
    info = probe(out)
    assert (info.width, info.height) == (854, 480)
    below_captions = read_frames(out, 0, 1, 854, 480)[0, 300:]
    assert below_captions[:, : 426 - 8].mean() < 0.3
    assert below_captions[:, 426 + 8 :].mean() > 0.6


@needs_font
def test_split_lines_up_both_sides_of_the_picture(tmp_path: Path) -> None:
    """Check that each side of a split shows its own columns: a picture split with itself comes back whole."""
    pic = _gradient(tmp_path / "gradient.mov", 256, 192)
    out = review.split(pic, pic, tmp_path / "split.mp4", width=256, height=192, n=4, loops=1)
    got, want = read_frames(out, 0, 1, 256, 192)[0, 120:], read_frames(pic.path, 0, 1, 256, 192)[0, 120:]
    for cols in (slice(8, 120), slice(136, 248)):  # each side below the captions, clear of the line at the split
        # The H.264 encode and its half-resolution colour cost about 0.007 on average.
        assert (got[:, cols] - want[:, cols]).abs().mean().item() < 0.015


@needs_font
def test_split_captions_each_side_with_its_own_label(tmp_path: Path) -> None:
    """Check that the reference's caption is on the left and the version's on the right: a short and a long label."""
    ref = replace(_flat(tmp_path / "ref.mov", 0.7, 256, 192), label="A")
    new = replace(_flat(tmp_path / "new.mov", 0.8, 256, 192), label="WW")
    out = review.split(ref, new, tmp_path / "split.mp4", width=256, height=192, n=1, loops=1)
    frame = read_frames(out, 0, 1, 256, 192)[0]
    left, right = _box_columns(frame, slice(0, 126)), _box_columns(frame, slice(130, 256))
    assert 0 < left < right - 25  # "A" is about 47 pixels wide with its box, "WW" about 95


@needs_font
def test_grid_defaults_to_a_centred_crop_of_half_the_frame(tmp_path: Path) -> None:
    """Check the default grid crop: half the frame's width and height, centred, at the first input's frame rate."""
    pic = _gradient(tmp_path / "gradient.mov", 256, 192)
    out = review.grid([pic, pic], tmp_path / "grid.mp4", n=4, loops=1)
    info = probe(out)
    assert (info.width, info.height, info.frames, info.fps) == (256, 96, 4, "25/1")  # two 128x96 crops
    # The crop covers x 64..191 and y 48..143 of the frame, so over the bottom half of a cell (clear of its caption)
    # red averages 127.5 / 255 and green 119.5 / 191.
    cell = read_frames(out, 0, 1, 256, 96)[0, 48:, :128]
    assert cell[..., 0].mean().item() == pytest.approx(0.5, abs=0.03)
    assert cell[..., 1].mean().item() == pytest.approx(0.626, abs=0.03)


@needs_font
def test_grid_puts_up_to_four_panels_in_two_columns(tmp_path: Path) -> None:
    """Check the default columns of a grid: four panels make 2 x 2 cells, five make 3 x 2."""
    pic = _flat(tmp_path / "pic.mov", 0.5, 64, 48)
    four = probe(review.grid([pic] * 4, tmp_path / "four.mp4", crop=(32, 24, 0, 0), n=4, loops=1))
    five = probe(review.grid([pic] * 5, tmp_path / "five.mp4", crop=(32, 24, 0, 0), n=4, loops=1))
    assert ((four.width, four.height), (five.width, five.height)) == ((64, 48), (96, 48))


@needs_font
def test_every_layout_works_on_small_frames(tmp_path: Path) -> None:
    """Check all four layouts on 64x48 clips at 25 fps with no frame rate, split point or crop given."""
    a, b = _flat(tmp_path / "a.mov", 0.2, 64, 48), _flat(tmp_path / "b.mov", 0.7, 64, 48)
    outs = {
        "sbs": review.side_by_side([a, b], tmp_path / "sbs.mp4", width=64, height=48, n=4, loops=1),
        "ab": review.ab(a, b, tmp_path / "ab.mp4", n=4, loops=1),
        "split": review.split(a, b, tmp_path / "split.mp4", width=64, height=48, n=4, loops=1),
        "grid": review.grid([a, b, a], tmp_path / "grid.mp4", n=4, loops=1),
    }
    infos = {kind: probe(path) for kind, path in outs.items()}
    assert {kind: (i.width, i.height, i.frames, i.fps) for kind, i in infos.items()} == {
        "sbs": (128, 48, 4, "25/1"),
        "ab": (64, 48, 8, "25/1"),
        "split": (64, 48, 4, "25/1"),
        "grid": (64, 48, 4, "25/1"),  # 2 x 2 cells of 32x24; the fourth one is black
    }


@needs_font
def test_every_layout_is_tagged_rec709_whatever_its_inputs_are_tagged(tmp_path: Path) -> None:
    """Check the Rec.709 tags of the decoded frames and of the container of every layout made from inputs tagged sRGB.

    ComfyUI tags its ProRes files with the sRGB transfer; their review is Rec.709 video all the same. A/B is made
    twice: as an excerpt, and from whole clips with the reference's sound, which takes another filter graph.

    """
    a = review.Panel(tag_srgb(_flat(tmp_path / "a.mov", 0.2, 64, 48).path, tmp_path / "a_srgb.mov"), "A")
    b = review.Panel(tag_srgb(_flat(tmp_path / "b.mov", 0.7, 64, 48).path, tmp_path / "b_srgb.mov"), "B")
    with_sound = review.Panel(with_tone(a.path, tmp_path / "a_tone.mov", "aac"), "A")
    outs = [
        review.side_by_side([a, b], tmp_path / "sbs.mp4", width=64, height=48, n=4, loops=1),
        review.ab(a, b, tmp_path / "ab.mp4", n=4, loops=1),
        review.ab(with_sound, b, tmp_path / "ab_sound.mp4"),
        review.split(a, b, tmp_path / "split.mp4", width=64, height=48, n=4, loops=1),
        review.grid([a, b, a], tmp_path / "grid.mp4", n=4, loops=1),
    ]
    assert colr_tags(with_sound.path) == (1, 13, 1)  # the inputs say sRGB
    assert [(frame_tags(out), colr_tags(out)) for out in outs] == [(REC709_FRAME, REC709)] * len(outs)


def _full_range(src: Path, dst: Path) -> Path:
    """Copy the video ``src`` to ``dst`` as lossless full-range Rec.709 H.264, tagged so in the stream and container.

    Returns:
        ``dst``.

    """
    tags = "range=pc:color_primaries=bt709:color_trc=bt709:colorspace=bt709"
    video = ["-vf", f"scale=out_range=pc:out_color_matrix=bt709,setparams={tags}", "-pix_fmt", "yuv420p"]
    container = ["-color_range", "pc", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
    encode = ["-c:v", "libx264", "-qp", "0", *container]  # lossless
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), *video, *encode, str(dst)], check=True)
    return dst


@needs_font
def test_every_layout_of_a_full_range_reference_is_limited_range_rec709(tmp_path: Path) -> None:
    """Check that a review whose reference is full-range video is limited range, per frame and in the container.

    The container's nclx atom stores the range as a flag of its own, next to the three codes.

    """
    a = review.Panel(_full_range(_flat(tmp_path / "a.mov", 0.2, 64, 48).path, tmp_path / "a_full.mp4"), "A")
    b = _flat(tmp_path / "b.mov", 0.7, 64, 48)
    assert (frame_tags(a.path)["color_range"], colr_full_range(a.path)) == ("pc", True)  # the input is full range
    outs = [
        review.side_by_side([a, b], tmp_path / "sbs.mp4", width=64, height=48, n=4, loops=1),
        review.ab(a, b, tmp_path / "ab.mp4", n=4, loops=1),
        review.split(a, b, tmp_path / "split.mp4", width=64, height=48, n=4, loops=1),
        review.grid([a, b], tmp_path / "grid.mp4", n=4, loops=1),
    ]
    tags = [(frame_tags(out), colr_tags(out), colr_full_range(out)) for out in outs]
    assert tags == [(REC709_FRAME, REC709, False)] * len(outs)


@pytest.mark.parametrize(
    ("size", "crop"),
    [
        ((1080, 1920), (540, 960, 270, 480)),
        ((1920, 1080), (960, 540, 480, 270)),
        ((854, 480), (426, 240, 214, 120)),  # half of 854 is odd: rounded down to an even width
        ((255, 191), (126, 94, 64, 48)),
        ((64, 48), (32, 24, 16, 12)),
        ((2, 2), (2, 2, 0, 0)),
    ],
)
def test_default_grid_crop(size: tuple[int, int], crop: tuple[int, int, int, int]) -> None:
    """Check that the default grid crop is half the frame, centred, with even sides of at least 2 pixels."""
    assert review._centred_half(*size) == crop
