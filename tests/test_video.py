"""Test the ffmpeg video I/O and the resumable whole-file stabilizer on small synthetic clips."""

import errno
import hashlib
import io
import itertools
import json
import math
import ntpath
import os
import re
import shutil
import struct
import subprocess
from collections.abc import Buffer
from fractions import Fraction
from pathlib import Path
from typing import Any, NoReturn

import numpy as np
import pytest
import torch
from conftest import (
    REC709,
    REC709_FRAME,
    ZeroFlowRaft,
    colr_tags,
    cover_first,
    ffprobe_streams,
    field_coded_h264,
    frame_tags,
    needs_ffmpeg,
    noisy_static,
    prores_tags,
    tag_srgb,
    with_tone,
)

import comfyui_video_denoise.stabilize_video as stabilize_video_module
from comfyui_video_denoise import video
from comfyui_video_denoise.stabilize_video import _fingerprint, segment_chain, stabilize_video
from comfyui_video_denoise.video import (
    BT709_TAGS,
    X265_MAIN10,
    SegmentWriter,
    StreamFrames,
    VideoInfo,
    count_frames,
    decode_luma,
    probe,
    read_frames,
    read_rgb8,
    retag_bt709,
    write_prores,
)

pytestmark = needs_ffmpeg


@pytest.fixture
def clip(tmp_path: Path) -> tuple[Path, torch.Tensor]:
    """Write a 20-frame 64x48 ProRes clip of a static noisy picture; return its path and its frames."""
    _, noisy = noisy_static(n=20, h=48, w=64)
    path = tmp_path / "clip.mov"
    write_prores(noisy, path, "60000/1001")
    return path, noisy


def test_probe_and_read(clip: tuple[Path, torch.Tensor]) -> None:
    """Check the probed size, length and rate, and that a window reads the right frames or fails past the end."""
    path, noisy = clip
    info = probe(path)
    assert (info.width, info.height, info.frames, info.fps) == (64, 48, 20, "60000/1001")
    frames = read_frames(path, 5, 4, 64, 48)
    assert frames.shape == (4, 48, 64, 3)
    # ProRes 4:2:2 is not lossless, so check the frames are the right ones: each is closest to its own input
    for k in range(4):
        dist = (noisy - frames[k]).abs().mean(dim=(1, 2, 3))
        assert int(dist.argmin()) == 5 + k
    with pytest.raises(RuntimeError, match="got 2 frames from 18, expected 4"):
        read_frames(path, 18, 4, 64, 48)  # frames 18-21 of a 20-frame clip


def test_probe_counts_the_frames_of_a_file_without_a_frame_count(
    tmp_path: Path, clip: tuple[Path, torch.Tensor]
) -> None:
    """Check that the frames are counted when the container stores no frame count (Matroska)."""
    _, noisy = clip
    mkv = tmp_path / "clip.mkv"
    write_prores(noisy, mkv, "60000/1001")
    info = probe(mkv)
    assert (info.width, info.height, info.frames) == (64, 48, 20)


def _late_ts(path: Path, third: list[str], maps: list[str]) -> None:
    """Write a transport stream whose picture and sound start 0.6 seconds after a ``third`` input that begins it."""
    late = ["-itsoffset", "0.6", "-f", "lavfi", "-i"]
    picture, sound = "testsrc2=size=128x96:rate=25:duration=2", "sine=sample_rate=48000:duration=2"
    encode = ["-fps_mode", "passthrough", "-c:v", "libx264", "-bf", "0", "-c:a", "aac"]
    args = ["ffmpeg", "-v", "error", *late, picture, *late, sound, "-f", "lavfi", "-i", *third, *maps, *encode]
    subprocess.run([*args, str(path)], check=True)


def test_the_sound_starts_with_the_tracks_that_are_used(tmp_path: Path) -> None:
    """Check transport streams with another video or audio track, which starts first: ffmpeg does not start there.

    A copy of all sound uses the second audio track too, and then ffmpeg does.

    """
    maps = ["-map", "0:v", "-map", "1:a", "-map", "2"]
    camera, dub = tmp_path / "camera.ts", tmp_path / "dub.ts"
    _late_ts(camera, ["testsrc=size=64x48:rate=25:duration=2"], maps)
    _late_ts(dub, ["sine=frequency=880:sample_rate=48000:duration=2"], maps)
    assert video._sound_input(camera)[1] == pytest.approx(0, abs=0.05)
    assert video._sound_input(dub, tracks=1)[1] == pytest.approx(0, abs=0.05)
    assert video._sound_input(dub)[1] == pytest.approx(-0.6, abs=0.05)


def test_the_sound_starts_with_its_own_recording(tmp_path: Path) -> None:
    """Check three recordings joined in a transport stream: one without sound, and two whose sounds are two tracks.

    ffprobe reads the last 250 kB of the file early, so it numbers the last sound first, unless it reads all before.

    """
    clip = tmp_path / "clip.ts"
    silent = ["-f", "lavfi", "-i", "testsrc2=size=320x192:rate=10:duration=8"]
    large = ["-f", "lavfi", "-i", "testsrc2=size=320x192:rate=10:duration=1,noise=alls=60:allf=t"]
    sound = ["-f", "lavfi", "-i", "sine=sample_rate=48000:duration=1", "-c:a", "ac3", "-streamid"]
    with clip.open("wb") as joined:
        for source in (silent, [*large, *sound, "1:257"], [*large, *sound, "1:300"]):
            command = ["ffmpeg", "-v", "error", *source, "-c:v", "libx264", "-f", "mpegts", "-"]
            joined.write(subprocess.run(command, stdout=subprocess.PIPE, check=True).stdout)
    assert video._sound_input(clip, tracks=1)[1] == pytest.approx(8, abs=0.1)


@pytest.mark.parametrize(("picture", "seconds", "times"), [("testsrc2=size=64x48:rate=30", 0.5, 12), ("still", 13, 1)])
def test_the_sound_starts_with_the_picture_whatever_comes_next(
    tmp_path: Path, picture: str, seconds: float, times: int
) -> None:
    """Check a transport stream of short clips, and one that begins with a still picture of 12 seconds.

    The first clip's sound is stored behind its picture, near the next clip. The still is to be decoded 12 seconds
    before it is shown, as the frames after it are reordered.

    """
    if picture == "still":
        picture = "testsrc2=size=64x48:rate=25:duration=1,setpts='if(N,PTS+12/TB,0)'"
    clip, once = tmp_path / "clip.ts", tmp_path / "once.ts"
    source = ["-f", "lavfi", "-i", picture, "-f", "lavfi", "-i", "sine=sample_rate=48000"]
    encode = ["-fps_mode", "passthrough", "-c:v", "libx264", "-c:a", "aac", "-t", str(seconds)]
    subprocess.run(["ffmpeg", "-v", "error", *source, *encode, str(once)], check=True)
    clip.write_bytes(times * once.read_bytes())
    assert video._sound_input(clip) == (["-i", str(clip)], pytest.approx(0, abs=0.05))


def _crc32_mpeg(data: bytes) -> int:
    """Return the checksum that ends a table in a transport stream."""
    crc = 0xFFFFFFFF
    for byte in data:
        crc ^= byte << 24
        for _ in range(8):
            crc = (crc << 1 ^ 0x04C11DB7 * (crc >> 31)) & 0xFFFFFFFF
    return crc


def test_the_sound_of_a_recording_with_a_stream_of_unknown_kind(tmp_path: Path) -> None:
    """Check a transport stream whose program lists a table of applications, as TV recordings do.

    ffprobe names no kind for such a stream. Make it of a subtitle track, by the stream's type in the program map.

    """
    text, clip = tmp_path / "text.srt", tmp_path / "clip.ts"
    text.write_text("1\n00:00:00,000 --> 00:00:01,000\nHello\n")
    source = ["-f", "lavfi", "-i", "testsrc2=size=128x96:rate=25:duration=2"]
    source += ["-f", "lavfi", "-i", "sine=sample_rate=48000:duration=2", "-i", str(text)]
    encode = ["-map", "0", "-map", "1", "-map", "2", "-c:v", "libx264", "-c:a", "aac", "-c:s", "copy"]
    subprocess.run(["ffmpeg", "-v", "error", *source, *encode, str(clip)], check=True)
    data = bytearray(clip.read_bytes())
    for at in range(0, len(data), 188):  # in each packet
        pid = int.from_bytes(data[at + 1 : at + 3], "big") & 0x1FFF
        if pid == 0x1000:  # the program map
            section = at + 5
            end = section + 3 + (int.from_bytes(data[section + 1 : section + 3], "big") & 0x0FFF) - 4
            data[data.index(b"\x06\xe1\x02", section, end)] = 0x05
            data[end : end + 4] = _crc32_mpeg(bytes(data[section:end])).to_bytes(4, "big")
        elif pid == 0x102:  # the subtitles
            data[at + 4 : at + 188] = b"\0" + b"\xff" * 183
    clip.write_bytes(data)
    assert None in [stream.get("codec_type") for stream in ffprobe_streams(clip, "codec_type")]
    assert video._sound_input(clip) == (["-i", str(clip)], pytest.approx(0, abs=0.05))


@pytest.mark.parametrize("name", ["broken.flv", "broken.mkv"])
def test_probe_counts_the_frames_before_the_point_where_a_file_broke_off(tmp_path: Path, name: str) -> None:
    """Check a file cut in the middle of a packet, whose frames before that are all counted.

    With several threads, ffprobe leaves out some of them too, as it meets the damaged one while it empties the decoder.

    """
    whole, clip = tmp_path / f"whole-{name}", tmp_path / name
    source = ["-f", "lavfi", "-i", "testsrc2=size=128x96:rate=25:duration=2"]
    encode = ["-c:v", "libx264", "-bf", "2", "-flush_packets", "1"]
    subprocess.run(["ffmpeg", "-v", "error", *source, *encode, str(whole)], check=True)
    data = whole.read_bytes()
    clip.write_bytes(data[: len(data) // 2])
    assert probe(clip).frames == _decoded(clip)


def test_probe_decodes_nothing_to_count_a_video_of_keyframes(
    tmp_path: Path, clip: tuple[Path, torch.Tensor], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check ProRes in Matroska, which stores no count: each packet is a frame, and decoding large ones takes long."""
    mkv = tmp_path / "clip.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(clip[0]), "-c", "copy", str(mkv)], check=True)
    monkeypatch.setattr(video, "_lost", lambda path, *_args: pytest.fail(f"probe decodes frames of {path}"))
    assert probe(mkv).frames == 20


def test_count_frames_ignores_the_program_listing_in_a_transport_stream(tmp_path: Path) -> None:
    """Count the frames once although ffprobe lists the video both in its program and as a stream."""
    clip = tmp_path / "clip.ts"
    source = ["-f", "lavfi", "-i", "testsrc2=size=128x96:rate=25:duration=2"]
    subprocess.run(["ffmpeg", "-v", "error", *source, "-c:v", "mpeg2video", str(clip)], check=True)
    assert count_frames(clip) == probe(clip).frames == 50


def test_probe_omits_preroll_of_a_cut_between_keyframes(tmp_path: Path) -> None:
    """Check a stream copy whose first second is kept for decoding but never shown."""
    original, cut = tmp_path / "original.mp4", tmp_path / "cut.mp4"
    source = ["-f", "lavfi", "-i", "testsrc2=size=128x96:rate=25:duration=4"]
    encode = ["-c:v", "libx264", "-g", "50", "-sc_threshold", "0"]
    subprocess.run(["ffmpeg", "-v", "error", *source, *encode, str(original)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-ss", "1", "-i", str(original), "-c", "copy", str(cut)], check=True)
    assert count_frames(cut) == probe(cut).frames == 75
    assert torch.equal(read_frames(cut, 0, 75, 128, 96), read_frames(original, 25, 75, 128, 96))


def _decoded(path: Path) -> int:
    """Return how many frames ffmpeg decodes from the first video stream of ``path``."""
    args = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-fps_mode",
        "passthrough",
        "-f",
        "framemd5",
        "-",
    ]
    listed = subprocess.run(args, capture_output=True, text=True, check=True).stdout
    return sum(not line.startswith("#") for line in listed.splitlines())


def _packets(path: Path) -> list[dict[str, Any]]:
    """Return the flags of each packet of the first video stream of ``path``."""
    entries = ["-show_entries", "packet=flags:packet_side_data=", "-of", "json"]
    args = ["ffprobe", "-v", "error", "-select_streams", "v:0", *entries, str(path)]
    return json.loads(subprocess.run(args, capture_output=True, check=True).stdout)["packets"]


@pytest.mark.parametrize(("container", "start"), [("mkv", "2.02"), ("ts", "2.02"), ("mp4", "1")])
@pytest.mark.parametrize(
    ("codec", "options"),
    [("libx265", ["-x265-params", "log-level=error:keyint=25"]), ("mpeg2video", ["-g", "12", "-bf", "2"])],
)
def test_probe_leaves_out_the_frames_that_a_cut_parted_from_their_references(
    tmp_path: Path, codec: str, options: list[str], container: str, start: str
) -> None:
    """Check a stream copy that starts in an open group of pictures: frames that need the part before are not counted.

    An MP4 marks them for discard, and they are not taken off twice. Every reader gives all the frames probe counts.

    """
    original, cut = tmp_path / "original.mkv", tmp_path / f"cut.{container}"
    source = ["-f", "lavfi", "-i", "testsrc2=size=128x96:rate=25:duration=4,noise=alls=20:allf=t"]
    subprocess.run(["ffmpeg", "-v", "error", *source, "-c:v", codec, *options, str(original)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-ss", start, "-i", str(original), "-c", "copy", str(cut)], check=True)
    n = probe(cut).frames
    assert n == _decoded(cut)
    assert count_frames(cut) == n if container == "mp4" else count_frames(cut) > n
    assert len(read_frames(cut, 0, n, 128, 96)) == n
    assert len(read_rgb8(cut, range(n), 128, 96)) == n
    decode_luma(cut, tmp_path / "luma.npy", 128, 96, 0, n)


@pytest.mark.parametrize("name", ["cut.mp4", "cut.mov"])
def test_probe_leaves_out_the_hidden_frames_after_the_first_keyframe(tmp_path: Path, name: str) -> None:
    """Check a cut from open groups of pictures whose first packet is shown, and whose next ones are not."""
    original, cut = tmp_path / "original.mp4", tmp_path / name
    source = ["-f", "lavfi", "-i", "testsrc2=size=128x96:rate=24:duration=5"]
    encode = ["-c:v", "libx264", "-g", "24", "-bf", "3", "-sc_threshold", "0", "-x264-params", "open-gop=1:b-adapt=0"]
    subprocess.run(["ffmpeg", "-v", "error", *source, *encode, str(original)], check=True)
    copy = ["-ss", "2", "-i", str(original), "-t", "1.5", "-c", "copy"]
    subprocess.run(["ffmpeg", "-v", "error", *copy, str(cut)], check=True)
    flags = [packet["flags"] for packet in _packets(cut)]
    assert "D" not in flags[0]
    assert "D" in flags[1]
    n = probe(cut).frames
    assert n == _decoded(cut) < len(flags)
    assert len(read_frames(cut, n - 1, 1, 128, 96)) == 1


def test_probe_leaves_out_the_lost_frames_that_an_mp4_does_not_mark(tmp_path: Path) -> None:
    """Check an MP4 that ffmpeg cut from an AVI: it knows no display time for the frames after the first keyframe."""
    original, cut = tmp_path / "original.avi", tmp_path / "cut.mp4"
    source = ["-f", "lavfi", "-i", "testsrc2=size=128x96:rate=25:duration=6"]
    subprocess.run(
        ["ffmpeg", "-v", "error", *source, "-c:v", "mpeg4", "-g", "50", "-bf", "2", str(original)], check=True
    )
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(original), "-ss", "2.4", "-c", "copy", str(cut)], check=True)
    assert probe(cut).frames == _decoded(cut) == count_frames(cut) - 2


def test_probe_leaves_out_the_frames_before_the_first_keyframe(tmp_path: Path) -> None:
    """Check a transport stream that begins between two keyframes, as a recording can, and an MP4 with all of it."""
    whole, late = tmp_path / "whole.ts", tmp_path / "late.ts"
    source = ["-f", "lavfi", "-i", "testsrc2=size=128x96:rate=25:duration=4"]
    subprocess.run(["ffmpeg", "-v", "error", *source, "-c:v", "mpeg2video", "-g", "40", str(whole)], check=True)
    data = whole.read_bytes()
    late.write_bytes(data[188 * (len(data) // 188 // 5) :])  # a transport stream is made of packets of 188 bytes
    assert probe(whole).frames == count_frames(whole) == 100
    assert probe(late).frames == _decoded(late) < count_frames(late) < 100
    copy = tmp_path / "copy.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(late), "-c", "copy", "-copyinkf", str(copy)], check=True)
    assert probe(copy).frames == _decoded(copy) < count_frames(copy)


def test_probe_leaves_out_the_frames_that_an_avi_dropped(tmp_path: Path) -> None:
    """Check an AVI, which stores a dropped frame as an empty chunk and counts it, as capture programs write them."""
    clip = tmp_path / "dropped.avi"
    source = ["-f", "lavfi", "-i", "testsrc2=size=128x96:rate=25:duration=2", "-vf", "select='not(between(n,10,15))'"]
    subprocess.run(
        ["ffmpeg", "-v", "error", *source, "-fps_mode", "passthrough", "-c:v", "ffv1", str(clip)], check=True
    )
    assert probe(clip).frames == _decoded(clip) == 44
    assert len(read_frames(clip, 43, 1, 128, 96)) == 1


@pytest.mark.parametrize("name", ["clip.ts", "clip.mp4", "clip.mkv"])
def test_probe_takes_two_fields_for_a_frame(tmp_path: Path, name: str) -> None:
    """Check H.264 coded in fields, with a packet for each field, copied into several containers: its count and rate."""
    raw, clip = tmp_path / "clip.h264", tmp_path / name
    raw.write_bytes(field_coded_h264(60))
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(raw), "-c", "copy", str(clip)], check=True)
    assert count_frames(clip) == 120
    assert _decoded(clip) == 60
    assert probe(clip) == VideoInfo(32, 32, 60, "25/1")


def test_probe_leaves_out_the_hidden_frames_of_vp8(tmp_path: Path) -> None:
    """Check a VP8 video with frames that only later frames refer to: each has a packet, and is never shown.

    Every fifth of its other frames was dropped, so that its rate is their average, and not that of the packets.

    """
    clip = tmp_path / "hidden.webm"
    source = ["-f", "lavfi", "-i", "testsrc2=size=128x96:rate=30:duration=5", "-vf", "select='mod(n,5)'"]
    hide = ["-auto-alt-ref", "1", "-lag-in-frames", "16", "-arnr-maxframes", "7"]
    encode = ["-fps_mode", "passthrough", "-c:v", "libvpx", "-b:v", "200k", *hide]
    for step in ("1", "2"):
        passes = ["-pass", step, "-passlogfile", str(tmp_path / "log")]
        subprocess.run(["ffmpeg", "-v", "error", "-y", *source, *encode, *passes, str(clip)], check=True)
    info = probe(clip)
    assert count_frames(clip) > info.frames == _decoded(clip) == 120
    assert float(Fraction(info.fps)) == pytest.approx(24, rel=0.005)


def test_probe_judges_the_rate_of_an_uneven_vp8_video_by_the_frames_it_gives(tmp_path: Path) -> None:
    """Check a VP8 video that begins between two keyframes: its first 100 packets, at a third of the pace, are lost."""
    whole, clip = tmp_path / "whole.webm", tmp_path / "clip.webm"
    uneven = "select='mod(n*n,7)-2',setpts='if(lt(N,200),3*PTS,PTS+560/30/TB)'"  # 5 frames of 7
    source = ["-f", "lavfi", "-i", f"testsrc2=size=64x48:rate=30,{uneven}", "-frames:v", "400"]
    encode = ["-fps_mode", "passthrough", "-c:v", "libvpx", "-deadline", "realtime", "-cpu-used", "8"]
    keyframes = ["-g", "200", "-keyint_min", "200"]
    subprocess.run(["ffmpeg", "-v", "error", *source, *encode, *keyframes, str(whole)], check=True)
    cut = ["-c", "copy", "-copyinkf", "-bsf:v", "noise=amount=0:drop='lt(n,100)'"]
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(whole), *cut, str(clip)], check=True)
    info = probe(clip)
    assert info.frames == _decoded(clip) == 200
    assert float(Fraction(info.fps)) == pytest.approx(30 * 5 / 7, rel=0.01)


@pytest.mark.parametrize("packets_of_a_frame", [1, 2])
def test_probe_decodes_the_whole_file_only_where_packets_go_on_giving_no_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, packets_of_a_frame: int
) -> None:
    """Check with a stand-in for H.264 coded in fields, where each frame has two packets, how much probe decodes."""
    clip = tmp_path / "clip.mkv"
    source = ["-f", "lavfi", "-i", "testsrc2=size=128x96:rate=25:duration=4"]
    subprocess.run(["ffmpeg", "-v", "error", *source, "-c:v", "libx264", str(clip)], check=True)
    asked: list[int | str] = []

    def lost(_path: str | os.PathLike, packets: int) -> int:
        """Return how many of the first packets another one of the same frame precedes, and record the number."""
        asked.append(packets)
        return packets - packets // packets_of_a_frame

    def decoded_frames(_path: str | os.PathLike) -> int:
        """Return how many frames 100 packets make, and record that all are decoded."""
        asked.append("all")
        return 100 // packets_of_a_frame

    monkeypatch.setattr(video, "_lost", lost)
    monkeypatch.setattr(video, "_decoded_frames", decoded_frames)
    assert probe(clip).frames == 100 // packets_of_a_frame
    assert asked == ([64] if packets_of_a_frame == 1 else [64, 32, "all"])


def test_probe_leaves_out_a_last_frame_without_a_duration(tmp_path: Path) -> None:
    """Check an MP4 whose last frame has no duration, as ffmpeg 7.1 writes one after some filters: it is never shown.

    The count and the timing that the file states agree all the same. Write a longer last frame, so that its duration
    has an entry of its own, and then set that to 0 and end the edit and the track before the frame.

    """
    plain, clip = tmp_path / "plain.mp4", tmp_path / "clip.mp4"
    source = ["-f", "lavfi", "-i", "testsrc2=size=128x96:rate=25:duration=2"]
    subprocess.run(["ffmpeg", "-v", "error", *source, "-c:v", "libx264", "-bf", "0", str(plain)], check=True)
    longer = ["-c", "copy", "-bsf:v", "setts=duration='if(eq(N,49),2*DURATION,DURATION)'"]
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(plain), *longer, str(clip)], check=True)
    data = bytearray(clip.read_bytes())
    stts, elst, mdhd, mvhd = (data.index(name) + 8 for name in (b"stts", b"elst", b"mdhd", b"mvhd"))
    (movie_units,) = struct.unpack_from(">I", data, mvhd + 8)  # to a second: 1000, or the track's own in ffmpeg 9.0
    assert struct.unpack_from(">5I", data, stts) == (2, 49, 512, 1, 1024)
    struct.pack_into(">I", data, stts + 16, 0)
    struct.pack_into(">I", data, elst + 4, movie_units * 49 // 25)
    struct.pack_into(">I", data, mdhd + 12, 49 * 512)
    clip.write_bytes(data)
    assert ffprobe_streams(clip, "nb_frames", select="v") == [{"nb_frames": "50"}]
    assert probe(clip).frames == _decoded(clip) == 49


@pytest.mark.parametrize("name", ["uneven.mp4", "uneven.ts", "uneven.avi"])
def test_probe_gives_the_average_rate_of_frames_that_come_unevenly(tmp_path: Path, name: str) -> None:
    """Check a clip like a phone's, of 30 uneven frames a second: its base rate is its clock's, up to 90000 a second.

    ffprobe knows no average for the transport stream, and takes the clock's rate for that of the AVI.

    """
    first, clip = tmp_path / "first.mp4", tmp_path / name
    source = ["-f", "lavfi", "-i", "testsrc2=size=128x96:rate=30:duration=3"]
    uneven = ["-vf", "settb=1/90000,setpts='PTS+random(1)*1170'", "-fps_mode", "vfr", "-enc_time_base", "1/90000"]
    encode = ["-c:v", "libx264", "-bf", "0", "-video_track_timescale", "90000"]
    subprocess.run(["ffmpeg", "-v", "error", *source, *uneven, *encode, str(first)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(first), "-c", "copy", str(clip)], check=True)
    (base,) = ffprobe_streams(clip, "r_frame_rate", select="v")
    assert Fraction(base["r_frame_rate"]) >= 600
    assert probe(clip).frames == 90
    assert float(Fraction(probe(clip).fps)) == pytest.approx(30, rel=0.03)


def test_probe_passes_over_the_empty_lines_of_ffprobe_5(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check a transport stream with an ffprobe that ends each packet's side data with an empty line, as 5.1 does."""
    clip, ffprobe = tmp_path / "clip.ts", tmp_path / "bin" / "ffprobe"
    source = ["-f", "lavfi", "-i", "testsrc2=size=128x96:rate=30:duration=2", "-vf", "select='mod(n,5)'"]
    encode = ["-fps_mode", "passthrough", "-c:v", "libx264"]
    subprocess.run(["ffmpeg", "-v", "error", *source, *encode, str(clip)], check=True)
    info = probe(clip)
    assert float(Fraction(info.fps)) == pytest.approx(24, rel=0.02)
    ffprobe.parent.mkdir()
    ffprobe.write_text(f"""#!/bin/sh\n'{shutil.which("ffprobe")}' "$@" | awk '{{print}} /,/ {{print ""}}'\n""")
    ffprobe.chmod(0o755)
    monkeypatch.setenv("PATH", f"{ffprobe.parent}{os.pathsep}{os.environ['PATH']}")
    assert probe(clip) == info


def test_probe_judges_the_rate_by_the_whole_video(tmp_path: Path) -> None:
    """Check a clip like a recording of a screen, with 25 seconds at a sixth of its rate near the start.

    Those frames are steady too, and are all that is read of a long video at first.

    """
    clip = tmp_path / "slow-start.mp4"
    source = ["-f", "lavfi", "-i", "testsrc2=size=128x96:rate=60", "-frames:v", "1200"]
    times = "settb=1/90000,setpts='1500*(N+5*clip(N-5,0,250))'"
    encode = ["-c:v", "libx264", "-preset", "ultrafast", "-video_track_timescale", "90000"]
    keep = ["-vf", times, "-fps_mode", "passthrough", "-enc_time_base", "1/90000"]
    subprocess.run(["ffmpeg", "-v", "error", *source, *keep, *encode, str(clip)], check=True)
    info = probe(clip)
    assert info.frames == 1200
    assert float(info.frames / Fraction(info.fps)) == pytest.approx((1200 + 5 * 250) / 60, rel=0.01)


@pytest.mark.parametrize("rates", [(30, 24), (24, 30)])
@pytest.mark.parametrize("suffix", ["mp4", "mkv"])
def test_probe_gives_the_average_rate_where_a_phone_changes_its_own(
    tmp_path: Path, rates: tuple[int, int], suffix: str
) -> None:
    """Check ten seconds at each of two rates, as from a phone in changing light, of which ffprobe gives only one.

    The frames of both are about one step of that rate apart, so there are no gaps.

    """
    clip, (first, then) = tmp_path / f"clip.{suffix}", rates
    source = ["-f", "lavfi", "-i", "testsrc2=size=64x48:rate=30", "-frames:v", str(10 * (first + then))]
    times = f"settb=1/600,setpts='600*if(lt(N,{10 * first}),N/{first},10+(N-{10 * first})/{then})'"
    encode = ["-fps_mode", "passthrough", "-enc_time_base", "1/600", "-c:v", "libx264", "-preset", "ultrafast"]
    subprocess.run(["ffmpeg", "-v", "error", *source, "-vf", times, *encode, str(clip)], check=True)
    info = probe(clip)
    assert info.frames == 540
    assert float(Fraction(info.fps)) == pytest.approx(27, rel=0.002)


def test_probe_gives_the_average_rate_of_a_clip_with_dropped_frames(tmp_path: Path) -> None:
    """Check a clip at 30 frames a second of which every fifth is missing: it lasts as long as before."""
    clip = tmp_path / "dropped.mp4"
    source = ["-f", "lavfi", "-i", "testsrc2=size=128x96:rate=30:duration=5", "-vf", "select='mod(n,5)'"]
    encode = ["-fps_mode", "passthrough", "-c:v", "libx264"]
    subprocess.run(["ffmpeg", "-v", "error", *source, *encode, str(clip)], check=True)
    assert ffprobe_streams(clip, "r_frame_rate", select="v") == [{"r_frame_rate": "30/1"}]
    info = probe(clip)
    assert info.frames == 120
    assert float(Fraction(info.fps)) == pytest.approx(24, rel=0.01)


@pytest.mark.parametrize("name", ["film.mp4", "film.ts"])
def test_probe_gives_film_shown_for_two_and_three_fields_its_own_rate(tmp_path: Path, name: str) -> None:
    """Check frames that come two and three steps of 60000/1001 a second apart in turn, as on an NTSC DVD of a film."""
    clip = tmp_path / name
    source = ["-f", "lavfi", "-i", "testsrc2=size=128x96:rate=24000/1001:duration=4"]
    times = ["-vf", "settb=1001/60000,setpts='floor(N*5/2)'", "-fps_mode", "passthrough"]
    encode = ["-enc_time_base", "1001/60000", "-c:v", "libx264", "-bf", "0", "-video_track_timescale", "60000"]
    subprocess.run(["ffmpeg", "-v", "error", *source, *times, *encode, str(clip)], check=True)
    assert probe(clip).fps == "24000/1001"


def test_probe_gives_the_base_rate_of_a_steady_clip_with_a_long_last_frame(tmp_path: Path) -> None:
    """Check a clip at 25 frames a second whose last frame stays for 20 seconds: it is not slowed to the average."""
    plain, clip = tmp_path / "plain.mp4", tmp_path / "clip.mp4"
    source = ["-f", "lavfi", "-i", "testsrc2=size=128x96:rate=25:duration=2"]
    subprocess.run(["ffmpeg", "-v", "error", *source, "-c:v", "libx264", "-bf", "0", str(plain)], check=True)
    longer = ["-c", "copy", "-bsf:v", "setts=duration='if(eq(N,49),500*DURATION,DURATION)'"]
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(plain), *longer, str(clip)], check=True)
    (rates,) = ffprobe_streams(clip, "r_frame_rate,avg_frame_rate", select="v")
    assert Fraction(rates["avg_frame_rate"]) < 3
    assert rates["r_frame_rate"] == probe(clip).fps == "25/1"


@pytest.mark.parametrize(
    ("base", "average", "seconds", "steps", "rate"),
    [
        ("25/1", "25/1", 4, None, "25/1"),
        ("30/1", "500/17", 3.4, None, "30/1"),  # two frames dropped: less than a tenth of a second
        ("30/1", "0/0", 2, [1], "30/1"),  # an IVF, which can state a length that is too short
        ("0/0", "25/1", 4, None, "0/0"),
        ("50/1", "25/1", 0, [2], "25/1"),  # an unfinished file, which states no length
        ("50/1", "25/1", 0, [], "25/1"),
        ("50/1", "0/0", 0, [], "50/1"),
        ("25/1", "0/0", 0, [1], "25/1"),
        ("25/1", "10/1", 10, [*[1] * 60, 150], "25/1"),  # a gap
        ("25/1", "10/1", 60, [1], "25/1"),  # a long last frame, or a sound that is longer
        ("60000/1001", "30/1", 4.17, [2, 3], "24000/1001"),  # film on a DVD, whose average ffprobe gets wrong
        ("30/1", "25/1", 4, [1, 1, 1, 1, 2] * 5, "25/1"),  # every sixth frame dropped
        ("90000/1", "2997/100", 3.34, [2980, 3005, 3015] * 5, "30/1"),  # a phone's clock
        ("60/1", "20/1", 5, [1] * 50 + [5] * 50, "20/1"),  # two rates
        ("30/1", "80/3", 3.75, [1] * 25 + [1.25] * 25, "80/3"),  # a phone that goes from 30 frames a second to 24
        ("24/1", "24/1", 3.75, [1] * 25 + [0.8] * 25, "80/3"),  # and from 24 to 30, in an MKV
        ("15/1", "1/20", 2000, [*[1] * 30, 9000] * 5, "15/1"),  # a camera that records only when something moves
        ("50/1", "1/1", 100, [*[2] * 49, -98] * 5, "25/1"),  # recordings joined, each with times from 0 on
        ("1/12", "1/60", 12, [5], "1/60"),  # a slow transport stream, whose length ffprobe gets wrong
        ("25/1", "25/1", 4.5, [*[1] * 38, *[4, 0, 0, 0] * 3], "25/1"),  # a live recording: some frames came together
        ("1/1", "0/0", 300000, [1000, 5000, 2000, 4500, 2500], "1/3000"),  # a picture about every hour
        ("25/1", "0/0", 0, [0, 0, 375] * 5, "1/5"),  # a camera that sends three pictures together, every 15 seconds
        ("25/1", "10/1", 10, [0], "10/1"),  # all frames at one time
        (
            "25/1",
            "25/1",
            3.6,
            [*[1] * 8, -1, 3] * 3,
            "25/1",
        ),  # a program stream, some of whose times ffprobe gets wrong
    ],
)
def test_frame_rate_looks_at_the_frames_only_where_it_has_to(  # noqa: PLR0913 (one argument for each column)
    monkeypatch: pytest.MonkeyPatch, base: str, average: str, seconds: float, steps: list[float] | None, rate: str
) -> None:
    """Check the rate of 100 frames from ffprobe's two rates, their length and their distances in steps of the base."""
    asked: list[str | os.PathLike] = []

    def packet_times(path: str | os.PathLike, *, matroska: bool) -> tuple[list[float], list[float], list[float]]:
        """Return the times of frames that are ``steps`` apart, twice over, and record the call."""
        assert not matroska
        asked.append(path)
        times = [float(tick / Fraction(base)) for tick in itertools.accumulate((steps or []) * 2, initial=0)]
        return times, times, []

    monkeypatch.setattr(video, "_packet_times", packet_times)
    stream = {"r_frame_rate": base, "avg_frame_rate": average}
    assert video._frame_rate("clip.mp4", stream, 100, Fraction(str(seconds))) == rate
    assert asked == ([] if steps is None else ["clip.mp4"])


@pytest.mark.parametrize("rate", ["10/1", "24000/1001", "60000/1001"])
@pytest.mark.parametrize("kind", ["h264", "hevc", "fields"])
def test_probe_gives_a_raw_stream_the_rate_in_its_header(tmp_path: Path, kind: str, rate: str) -> None:
    """Check streams without a container: they have no times, and ffprobe 6.1 and later give each an average of 25.

    The rate in the header of H.264 is that of the fields, also where it is coded in whole frames.

    """
    clip = tmp_path / ("clip.hevc" if kind == "hevc" else "clip.h264")
    if kind == "fields":
        first, ticks = tmp_path / "first.h264", 2 * Fraction(rate)
        first.write_bytes(field_coded_h264(30))
        change = ["-c", "copy", "-bsf:v", f"h264_metadata=tick_rate={ticks.numerator}/{ticks.denominator}"]
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(first), *change, str(clip)], check=True)
    else:
        source = ["-f", "lavfi", "-i", f"testsrc2=size=128x96:rate={rate}", "-frames:v", "30"]
        encode = ["libx265", "-x265-params", "log-level=error"] if kind == "hevc" else ["libx264"]
        subprocess.run(["ffmpeg", "-v", "error", *source, "-c:v", *encode, str(clip)], check=True)
    assert (probe(clip).frames, probe(clip).fps) == (30, rate)


@pytest.mark.parametrize("kind", ["h264", "hevc"])
def test_probe_gives_a_raw_stream_that_begins_between_two_keyframes_its_rate(tmp_path: Path, kind: str) -> None:
    """Check the dump of a stream whose first 40 packets come before a header: ffprobe lets some last too long."""
    whole, clip = tmp_path / "whole.mp4", tmp_path / f"clip.{kind}"
    source = ["-f", "lavfi", "-i", "testsrc2=size=128x96:rate=50", "-frames:v", "200", "-g", "100"]
    x265 = ["libx265", "-x265-params", "log-level=error:min-keyint=100:scenecut=0"]
    encoder = x265 if kind == "hevc" else ["libx264", "-keyint_min", "100", "-sc_threshold", "0"]
    subprocess.run(["ffmpeg", "-v", "error", *source, "-c:v", *encoder, str(whole)], check=True)
    cut = ["-c", "copy", "-bsf:v", f"{kind}_mp4toannexb,noise=drop='lt(n,60)'"]
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(whole), *cut, str(clip)], check=True)
    assert count_frames(clip) == 140
    assert probe(clip).fps == "50/1"  # not the count: ffmpeg 6.1 gives frames for the HEVC packets, 8.1 does not


def test_probe_decodes_no_frames_for_the_rate_of_interlaced_frames_in_one_packet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check interlaced H.264 with both fields of a frame in one packet, whose times are then those of the frames."""
    clip = tmp_path / "interlaced.mov"
    source = ["-f", "lavfi", "-i", "testsrc2=size=128x96:rate=25:duration=2"]
    encode = ["-c:v", "libx264", "-flags", "+ildct+ilme"]
    subprocess.run(["ffmpeg", "-v", "error", *source, *encode, str(clip)], check=True)
    assert ffprobe_streams(clip, "field_order", select="v") != [{"field_order": "progressive"}]
    monkeypatch.setattr(video, "_first_times", lambda path: pytest.fail(f"probe decodes frames of {path}"))
    assert probe(clip) == VideoInfo(128, 96, 50, "25/1")


@pytest.mark.parametrize(("name", "frames", "times"), [("clip.ts", 15, 12), ("clip.ts", 5, 3), ("clip.mkv", 120, 2)])
def test_probe_gives_a_clip_that_was_written_again_and_again_its_rate(
    tmp_path: Path, name: str, frames: int, times: int
) -> None:
    """Check a clip with B-frames, some times over in one file, as ``cat`` joins them: its clock starts again each time.

    A transport stream says when each packet is decoded. An MKV does not, and ffprobe takes when it is shown for that,
    which falls back at every B-frame.

    """
    once, clip = tmp_path / f"once{Path(name).suffix}", tmp_path / name
    source = ["-f", "lavfi", "-i", "testsrc2=size=128x96:rate=30", "-frames:v", str(frames)]
    encode = ["-c:v", "libx264", "-bf", "3", "-b_strategy", "0"]
    subprocess.run(["ffmpeg", "-v", "error", *source, *encode, str(once)], check=True)
    clip.write_bytes(times * once.read_bytes())
    assert probe(clip) == VideoInfo(128, 96, times * frames, "30/1")


@pytest.mark.parametrize("options", [["-bf", "8", "-b_strategy", "0"], ["-bf", "3", "-crf", "45"]])
def test_probe_counts_the_frames_without_a_time_in_an_mpeg_program_stream(tmp_path: Path, options: list[str]) -> None:
    """Check H.264 in a VOB, where a packet has a time only if a block of the stream begins with it."""
    clip = tmp_path / "clip.vob"
    source = ["-f", "lavfi", "-i", "testsrc2=size=96x64:rate=25:duration=3", "-c:v", "libx264", *options]
    subprocess.run(["ffmpeg", "-v", "error", *source, str(clip)], check=True)
    entries = ["-select_streams", "v:0", "-show_entries", "packet=pts_time,dts_time", "-of", "csv=p=0"]
    listed = subprocess.run(["ffprobe", "-v", "error", *entries, str(clip)], capture_output=True, text=True, check=True)
    assert listed.stdout.count("N/A,N/A") > 50
    assert probe(clip) == VideoInfo(96, 64, 75, "25/1")


def test_unknown_times_lie_evenly_between_known_ones() -> None:
    """Check times with unknown ones at both ends, in a steady stretch, in a pause and where the clock falls back."""
    unknown = float("nan")
    times = [unknown, 0, unknown, 2, 3, unknown, 9, 10, unknown, 5, unknown]
    assert video._evenly(times) == [0, 1, 2, 3, 4, 9, 10, 11, 5]
    assert video._evenly([unknown]) == []


def test_probe_sees_a_pause_and_a_join_between_frames_without_a_time(tmp_path: Path) -> None:
    """Check H.264 in a VOB with a pause of 20 seconds, and two such recordings joined in one file."""
    paused, joined = tmp_path / "paused.vob", tmp_path / "joined.vob"
    encode = ["-fps_mode", "passthrough", "-c:v", "libx264", "-bf", "0"]
    source = ["-f", "lavfi", "-i", "testsrc2=size=96x64:rate=30,setpts='PTS+gte(N,100)*20/TB'", "-frames:v", "200"]
    subprocess.run(["ffmpeg", "-v", "error", *source, *encode, str(paused)], check=True)
    with joined.open("wb") as file:
        for frames in (20, 75):
            source = ["-f", "lavfi", "-i", "testsrc2=size=96x64:rate=25", "-frames:v", str(frames)]
            run = subprocess.run(
                ["ffmpeg", "-v", "error", *source, *encode, "-f", "vob", "-"], stdout=subprocess.PIPE, check=True
            )
            file.write(run.stdout)
    assert probe(paused) == VideoInfo(96, 64, 200, "30/1")
    assert probe(joined) == VideoInfo(96, 64, 95, "25/1")


def test_probe_counts_a_recording_whose_clock_is_behind_that_of_the_one_before(tmp_path: Path) -> None:
    """Check two recordings joined in one transport stream, the second at twice the rate and from an earlier time on."""
    clip = tmp_path / "clip.ts"
    with clip.open("wb") as joined:
        for rate, starts in ((15, 20), (30, 0)):
            part = tmp_path / f"{rate}.ts"
            source = ["-f", "lavfi", "-i", f"testsrc2=size=128x96:rate={rate}:duration=4", "-c:v", "libx264"]
            subprocess.run(["ffmpeg", "-v", "error", *source, "-output_ts_offset", str(starts), str(part)], check=True)
            joined.write(part.read_bytes())
    info = probe(clip)
    assert info.frames == 60 + 120
    assert float(Fraction(info.fps)) == pytest.approx(180 / 8, rel=0.01)


def test_frames_without_times_do_not_tell_a_rate() -> None:
    """Check two packets with a time, one of which holds no frame to show, as in VP8."""
    assert video._rate_of([0, 1], [0, 1], Fraction(25), 1) is None


def test_probe_gives_an_mkv_that_begins_before_zero_its_rate(tmp_path: Path) -> None:
    """Check a cut that keeps the times before its start: ffprobe gives none for them, nor for the first keyframe."""
    full, cut = tmp_path / "full.mp4", tmp_path / "cut.mkv"
    source = ["-f", "lavfi", "-i", "testsrc2=size=128x96:rate=25:duration=4", "-c:v", "libx264", "-g", "25"]
    subprocess.run(["ffmpeg", "-v", "error", *source, str(full)], check=True)
    copy = ["-ss", "1.37", "-i", str(full), "-c", "copy", "-avoid_negative_ts", "disabled", str(cut)]
    subprocess.run(["ffmpeg", "-v", "error", *copy], check=True)
    assert probe(cut) == VideoInfo(128, 96, 75, "25/1")


def test_probe_judges_the_rate_of_a_cut_by_the_frames_it_gives(tmp_path: Path) -> None:
    """Check an MKV cut whose first six packets need the part before it: ffmpeg stores most of them under one time."""
    full, cut = tmp_path / "full.mkv", tmp_path / "cut.mkv"
    source = ["-f", "lavfi", "-i", "testsrc2=size=128x96:rate=25:duration=3", "-f", "lavfi", "-i", "sine=duration=3"]
    groups = "log-level=error:keyint=25:min-keyint=25:scenecut=0:bframes=8:b-adapt=0"
    encode = ["-c:v", "libx265", "-x265-params", groups, "-c:a", "aac"]
    subprocess.run(["ffmpeg", "-v", "error", *source, *encode, str(full)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-ss", "1.2", "-i", str(full), "-c", "copy", str(cut)], check=True)
    info = probe(cut)
    assert info.frames == _decoded(cut) == count_frames(cut) - 6
    assert info.fps == "25/1"


def test_probe_gives_an_mkv_whose_frames_share_a_time_their_average_rate(tmp_path: Path) -> None:
    """Check 100 reordered frames of which 30 came at one time: none of them starts another recording."""
    clip = tmp_path / "clip.mkv"
    source = ["-f", "lavfi", "-i", "testsrc2=size=128x96:rate=25,setpts='if(lt(N,70),min(N,40),N-20)'"]
    encode = ["-frames:v", "100", "-fps_mode", "passthrough", "-c:v", "libx264", "-bf", "3", "-b_strategy", "0"]
    subprocess.run(["ffmpeg", "-v", "error", *source, *encode, str(clip)], check=True)
    assert probe(clip) == VideoInfo(128, 96, 100, "2475/79")  # 99 frames in 79 steps


@pytest.mark.parametrize("name", ["slides.mkv", "slides.ts"])
def test_probe_gives_slides_with_sound_their_rate_and_size(tmp_path: Path, name: str) -> None:
    """Check frames that are 10 seconds apart, of which ffprobe reads too few at first.

    It gets the decoding times of the MKV wrong: they fall back again and again. It gives the transport stream no size.

    """
    clip = tmp_path / name
    slides = ["-f", "lavfi", "-i", "testsrc2=size=128x96:rate=1/10:duration=240"]
    talk = ["-f", "lavfi", "-i", "sine=sample_rate=8000:duration=240"]
    subprocess.run(["ffmpeg", "-v", "error", *slides, *talk, "-c:v", "libx264", "-c:a", "aac", str(clip)], check=True)
    assert probe(clip) == VideoInfo(128, 96, 24, "1/10")


def test_probe_gives_the_rate_of_the_frames_and_not_of_the_fields(tmp_path: Path) -> None:
    """Check H.264 at one frame a second in an MKV, whose base rate ffprobe gives as two: the rate of its fields."""
    clip = tmp_path / "slow.mkv"
    source = ["-f", "lavfi", "-i", "testsrc2=size=128x96:rate=1:duration=20"]
    subprocess.run(["ffmpeg", "-v", "error", *source, "-c:v", "libx264", str(clip)], check=True)
    assert probe(clip) == VideoInfo(128, 96, 20, "1/1")


def test_readers_take_the_video_and_not_a_cover_stored_before_it(tmp_path: Path) -> None:
    """Check an MP4 whose cover picture, of the video's own size, comes first: it is not taken for the video."""
    clip, cover, cache = tmp_path / "clip.mp4", tmp_path / "cover.png", tmp_path / "luma.npy"
    grey = ["-f", "lavfi", "-i", "color=gray:size=128x96:rate=25:duration=0.4"]
    white = ["-f", "lavfi", "-i", "color=white:size=128x96", "-frames:v", "1"]
    subprocess.run(["ffmpeg", "-v", "error", *grey, "-c:v", "libx264", str(clip)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", *white, str(cover)], check=True)
    cover_first(clip, cover)
    assert [s["codec_name"] for s in ffprobe_streams(clip, "codec_name", select="v")] == ["png", "h264"]
    assert probe(clip) == VideoInfo(128, 96, 10, "25/1")
    assert count_frames(clip) == 10
    assert read_frames(clip, 0, 10, 128, 96).max() < 0.6
    assert read_rgb8(clip, [0, 9], 128, 96).max() < 150
    decode_luma(clip, cache, 128, 96, 0, 10)
    assert np.load(cache).max() < 600
    with StreamFrames(clip, 10, 128, 96) as frames:
        assert frames[0].max() < 0.6


@pytest.mark.parametrize(("name", "encoder"), [("clip.mp4", ["libx264", "-bf", "3"]), ("clip.mov", ["prores_ks"])])
def test_probe_does_not_read_the_whole_of_an_ordinary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, encoder: list[str]
) -> None:
    """Check that probe takes the frame count that the container of an ordinary file stores: a long file is not read."""
    clip = tmp_path / name
    source = ["-f", "lavfi", "-i", "testsrc2=size=128x96:rate=30000/1001", "-frames:v", "50"]
    subprocess.run(["ffmpeg", "-v", "error", *source, "-c:v", *encoder, str(clip)], check=True)

    def refuse(*args: Any) -> NoReturn:
        """Fail: the file's packets are being read."""
        pytest.fail(f"probe reads all of {name}")

    monkeypatch.setattr(video, "_shown_packets", refuse)
    assert probe(clip).frames == 50


def test_probe_counts_only_displayed_frames_when_an_edit_ends_early(tmp_path: Path) -> None:
    """Check a one-second edit that starts at the first keyframe and keeps four seconds of samples."""
    clip = tmp_path / "edit.mp4"
    source = ["-f", "lavfi", "-i", "testsrc2=size=128x96:rate=25:duration=4"]
    encode = ["-c:v", "libx264", "-use_editlist", "1", "-movie_timescale", "1000"]
    subprocess.run(["ffmpeg", "-v", "error", *source, *encode, str(clip)], check=True)
    data = bytearray(clip.read_bytes())
    # First segment duration after the version/flags and entry count in the version 0 edit list.
    start = data.index(b"elst") + 12
    assert int.from_bytes(data[start : start + 4]) == 4000
    data[start : start + 4] = (1000).to_bytes(4)
    clip.write_bytes(data)
    assert count_frames(clip) == probe(clip).frames == 25


def test_readers_follow_the_probed_track_when_another_is_default(tmp_path: Path) -> None:
    """Read the black first track everywhere, even though ffmpeg would select the default white track."""
    clip, cache = tmp_path / "tracks.mp4", tmp_path / "luma.npy"
    black = ["-f", "lavfi", "-i", "color=black:size=128x96:rate=4:duration=1"]
    white = ["-f", "lavfi", "-i", "color=white:size=128x96:rate=4:duration=1"]
    tracks = ["-map", "0:v", "-map", "1:v", "-disposition:v:0", "0", "-disposition:v:1", "default"]
    subprocess.run(["ffmpeg", "-v", "error", *black, *white, *tracks, "-c:v", "libx264", str(clip)], check=True)
    info = probe(clip)
    w, h = info.width, info.height
    with StreamFrames(clip, 1, w, h) as stream:
        frame = stream[0]
    assert frame.max() < 0.01
    assert torch.equal(read_frames(clip, 1, 1, w, h)[0], frame)
    assert read_rgb8(clip, [1, 3], w, h).max() < 3
    decode_luma(clip, cache, w, h, 1, 2)
    assert np.all(np.load(cache) == 64)  # limited-range black in ten bits


@pytest.mark.parametrize(("degrees", "turns"), [(90, 1), (-90, 3), (180, 2)])
def test_probe_gives_the_size_a_rotated_video_is_decoded_at(
    tmp_path: Path, clip: tuple[Path, torch.Tensor], degrees: int, turns: int
) -> None:
    """Check that a video with rotation metadata gives the size ffmpeg turns its frames upright to, and reads at it."""
    path, _ = clip
    rotated = tmp_path / "rotated.mov"
    command = ["ffmpeg", "-v", "error", "-display_rotation", str(degrees), "-i", str(path), "-c", "copy", str(rotated)]
    subprocess.run(command, check=True)
    upright = torch.rot90(read_frames(path, 0, 2, 64, 48), turns, dims=(1, 2))  # what a viewer shows
    info = probe(rotated)
    assert count_frames(rotated) == info.frames == 20
    assert (info.width, info.height) == (upright.shape[2], upright.shape[1])
    assert torch.equal(read_frames(rotated, 0, 2, info.width, info.height), upright)


@pytest.mark.parametrize("degrees", [0, 90])
@pytest.mark.parametrize(("width", "height"), [(120, 88), (127, 96), (128, 95)])
def test_probe_gives_the_size_that_ffmpeg_crops_a_clean_aperture_to(
    tmp_path: Path, width: int, height: int, degrees: int
) -> None:
    """Check a MOV that shows only a part of its 128x96 pixels: ffmpeg crops its frames so from 7.1 on, not before.

    It rounds an odd size down to whole samples of colour, and turns the frames after that.

    """
    whole, clip = tmp_path / "whole.mov", tmp_path / "aperture.mov"
    source = ["-f", "lavfi", "-i", "testsrc2=size=128x96:rate=25:duration=1"]
    subprocess.run(["ffmpeg", "-v", "error", *source, "-c:v", "libx264", "-pix_fmt", "yuv420p", str(whole)], check=True)
    turned = ["-display_rotation", str(degrees), "-i", str(whole), "-c", "copy", str(clip)]
    subprocess.run(["ffmpeg", "-v", "error", *turned], check=True)
    data = clip.read_bytes()
    # the part's width and height, and how far its middle is from the picture's: it begins at the top left corner
    middle = (width - 128, 2, height - 96, 2)
    aperture = struct.pack(">I4s4IiIiI", 40, b"clap", width, 1, height, 1, *middle)
    end = data.index(b"avc1", data.index(b"stsd")) - 4
    end += int.from_bytes(data[end : end + 4], "big")  # the end of the sample description
    for box in (b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stsd", b"avc1"):  # each holds the next; moov is last
        size = data.index(box, data.index(b"moov")) - 4
        longer = int.from_bytes(data[size : size + 4], "big") + len(aperture)
        data = data[:size] + longer.to_bytes(4, "big") + data[size + 4 :]
    clip.write_bytes(data[:end] + aperture + data[end:])
    info = probe(clip)
    raw = ["-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    decoded = subprocess.run(["ffmpeg", "-v", "error", "-i", str(clip), *raw], capture_output=True, check=True).stdout
    assert len(decoded) == info.width * info.height * info.frames
    assert read_frames(clip, 0, 5, info.width, info.height).shape == (5, info.height, info.width, 3)


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("missing.mov", "No such file or directory"),
        ("folder.mov", "Is a directory"),
        ("empty.mov", None),  # ffprobe's own words, which may differ between its versions
        ("text.mov", None),
    ],
)
def test_probe_names_a_file_it_cannot_read_and_ffprobes_reason(tmp_path: Path, name: str, reason: str | None) -> None:
    """Check that a file ffprobe cannot read raises ValueError naming it, with ffprobe's reason after the name.

    Without the check, such a file would be reported as having no video stream, and ffprobe's reason would be lost.

    """
    (tmp_path / "folder.mov").mkdir()
    (tmp_path / "empty.mov").touch()
    (tmp_path / "text.mov").write_text("not a video\n")
    path = tmp_path / name
    with pytest.raises(ValueError, match=f"^ffprobe cannot read {re.escape(str(path))}: ") as refused:
        probe(path)
    message = str(refused.value).removeprefix(f"ffprobe cannot read {path}: ")
    if reason:
        assert message == reason
    else:  # a reason, without the path again
        assert message
        assert str(path) not in message


def test_probe_names_a_file_ffmpeg_would_misread_as_it_is_given_with_ffprobes_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check probe's ValueError for a file named ``-NAME`` or ``NAME:1``: the name as given, then ffprobe's reason.

    ffprobe gets ``./NAME`` and gives its reason after that name, which is left out. Without ``./``, ffprobe would
    take ``-folder.mov`` for an option and ``folder:1.mov`` for the protocol "folder", and give no reason about it.

    """
    monkeypatch.chdir(tmp_path)
    for name in ("-folder.mov", "folder:1.mov"):
        Path(name).mkdir()
    for name in ("-text.mov", "text:1.mov"):
        Path(name).write_text("not a video\n")
    for name, reason in [
        ("-folder.mov", "Is a directory"),
        ("folder:1.mov", "Is a directory"),
        ("-text.mov", None),  # ffprobe's own words, which may differ between its versions
        ("text:1.mov", None),
    ]:
        with pytest.raises(ValueError, match=f"^ffprobe cannot read {re.escape(name)}: ") as refused:
            probe(name)
        message = str(refused.value).removeprefix(f"ffprobe cannot read {name}: ")
        if reason:
            assert message == reason
        else:  # a reason, without the name again
            assert message
            assert name not in message


def test_probe_of_a_missing_file_named_as_an_option_hands_ffprobe_no_option(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that a missing ``-report`` is a missing file to ffprobe, which writes nothing, and to count_frames.

    Without ``./``, ffprobe would take it for its option -report and write a log file into the working folder,
    which SECURITY.md calls worth reporting.

    """
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="^ffprobe cannot read -report: No such file or directory$"):
        probe("-report")
    assert count_frames("-report") == -1
    assert list(tmp_path.iterdir()) == []


def test_probe_and_read_frames_take_file_colon_name_for_the_entry_of_that_name_where_there_is_one(
    tmp_path: Path, clip: tuple[Path, torch.Tensor], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that ``file:NAME`` is the entry named so, beside a video NAME, and NAME only where there is none.

    A file named ``file:a.mov`` (a 5-frame cut of the 20-frame ``a.mov``) is read, also as a ``Path``; a folder named
    so is reported as ``Is a directory``, and a link named so to a missing file as ``No such file or directory``.
    Without ``./``, ffmpeg's file protocol would open NAME for each.

    """
    path, _ = clip
    monkeypatch.chdir(tmp_path)
    for name in ("a.mov", "b.mov", "c.mov", "d.mov"):
        shutil.copyfile(path, name)
    cut = ["ffmpeg", "-v", "error", "-i", "a.mov", "-frames:v", "5", "-c", "copy", "-f", "mov", "./file:a.mov"]
    subprocess.run(cut, check=True)
    Path("file:b.mov").mkdir()
    Path("file:c.mov").symlink_to("missing.mov")
    for given in ("file:a.mov", Path("file:a.mov")):
        assert (probe(given).frames, count_frames(given)) == (5, 5)
        assert torch.equal(read_frames(given, 0, 5, 64, 48), read_frames("a.mov", 0, 5, 64, 48))
    for name, reason in [("file:b.mov", "Is a directory"), ("file:c.mov", "No such file or directory")]:
        with pytest.raises(ValueError, match=f"^{re.escape(f'ffprobe cannot read {name}: {reason}')}$"):
            probe(name)
    assert probe("file:d.mov").frames == 20  # ffmpeg's spelling of d.mov


def test_probe_of_a_file_without_a_video_stream_says_so(tmp_path: Path) -> None:
    """Check that a file without a video stream, a sound file here, raises ValueError that says so; not IndexError."""
    sound = tmp_path / "tone.m4a"
    tone = ["-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-c:a", "aac"]
    subprocess.run(["ffmpeg", "-v", "error", *tone, str(sound)], check=True)
    with pytest.raises(ValueError, match=f"^{re.escape(str(sound))} has no video stream$"):
        probe(sound)


def test_ffmpeg_has_finds_filters_and_encoders_by_their_whole_name() -> None:
    """Check that ffmpeg_has finds a filter and an encoder that every ffmpeg the tests run on lists, and not others.

    Every such ffmpeg lists the drawbox filter and the libx265 encoder, which the tests write with; a name is found
    only whole, not as the start of another's.

    """
    assert video.ffmpeg_has("filters", "drawbox")
    assert video.ffmpeg_has("encoders", "libx265")
    assert not video.ffmpeg_has("filters", "drawbo")
    assert not video.ffmpeg_has("encoders", "libx26")
    assert not video.ffmpeg_has("filters", "libx265")  # an encoder, not a filter
    assert not video.ffmpeg_has("encoders", "no_such_encoder")


def test_check_output_refuses_an_input_under_any_spelling_and_another_suffix(tmp_path: Path) -> None:
    """Check that an output is refused when it is an input's file, however it is named, or lacks its suffix.

    ``file:NAME``, as ffmpeg opens it, is the file NAME, as an input and as the output. An input that is not a file
    here, such as a URL, is not compared, nor is an output that does not exist yet. The suffix may be in any letter
    case.

    """
    ref = tmp_path / "ref.mp4"
    ref.write_text("the reference")
    (tmp_path / "link.mp4").symlink_to(ref)
    same = [ref, f"{tmp_path}/./ref.mp4", tmp_path / "link.mp4", f"{tmp_path}/../{tmp_path.name}/ref.mp4"]
    for out in [*same, f"file:{ref}"]:
        for inputs in ([tmp_path / "src.mov", ref], [f"file:{ref}"]):
            message = f"^{re.escape(str(out))} is one of the inputs, which it would replace$"
            with pytest.raises(ValueError, match=message):
                video.check_output(out, inputs, suffix=".mp4")
    others = [ref, tmp_path / "missing.mov", f"file:{tmp_path}/missing.mov", "https://example.com/ref.mp4"]
    video.check_output(tmp_path / "new.mp4", others, suffix=".mp4")
    video.check_output(f"file:{tmp_path}/new.mp4", others, suffix=".mp4")
    video.check_output(tmp_path / "NEW.MP4", [ref], suffix=".mp4")
    video.check_output(tmp_path / "res.json", [ref])
    for out in ("out.mov", "out", "out.mp4.partial"):
        with pytest.raises(ValueError, match=f"^{re.escape(out)} does not end in .mp4$"):
            video.check_output(out, [], suffix=".mp4")


def test_check_output_compares_a_file_named_file_colon_name_as_that_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that a file literally named ``file:x.mp4``, beside ``x.mp4``, is compared as that file, as ffmpeg opens it.

    So it is not ``x.mp4``, as an output or as an input: neither replaces the other. Under any spelling it is itself,
    and is refused as an output that is also an input. A folder or a link named so is that entry too. Without the rule
    that an entry named so is that entry, the output ``file:x.mp4`` would be compared as ``x.mp4``.

    """
    monkeypatch.chdir(tmp_path)
    Path("x.mp4").write_text("x")
    Path("file:x.mp4").write_text("the file named file:x.mp4")
    video.check_output("file:x.mp4", ["x.mp4"], suffix=".mp4")
    video.check_output("x.mp4", ["file:x.mp4", Path("file:x.mp4")], suffix=".mp4")
    for name in ("d.mp4", "l.mp4"):
        Path(name).write_text(name)
    Path("file:d.mp4").mkdir()
    Path("file:l.mp4").symlink_to("gone.mp4")  # ffmpeg writes gone.mp4 through it
    video.check_output("file:d.mp4", ["d.mp4"], suffix=".mp4")
    video.check_output("file:l.mp4", ["l.mp4"], suffix=".mp4")
    for out, given in [
        ("file:x.mp4", tmp_path / "file:x.mp4"),
        ("file:x.mp4", "./file:x.mp4"),
        (Path("file:x.mp4"), "file:x.mp4"),
        (tmp_path / "file:x.mp4", "file:x.mp4"),
    ]:
        with pytest.raises(ValueError, match=f"^{re.escape(str(out))} is one of the inputs, which it would replace$"):
            video.check_output(out, ["x.mp4", given], suffix=".mp4")


class _BytesPath:
    """A path whose ``os.fspath`` is bytes, as ``os.PathLike`` allows."""

    def __init__(self, name: bytes) -> None:
        self.name = name

    def __fspath__(self) -> bytes:
        """Return the name."""
        return self.name


# A name as a caller gives it, whether ffmpeg writes it (else it reads it), the entries made here first (copies of a
# clip; a name that ends in "/" is a folder), and the name ffmpeg and ffprobe are to get.
_SPELLINGS: list[tuple[str | os.PathLike, bool, list[str], str]] = [
    ("clip.mov", False, ["clip.mov"], "clip.mov"),
    ("dir/clip.mov", False, ["dir/clip.mov"], "dir/clip.mov"),
    ("./clip.mov", False, ["clip.mov"], "./clip.mov"),
    ("/abs/clip.mov", False, [], "/abs/clip.mov"),
    ("../clip.mov", False, [], "../clip.mov"),
    ("my clip.mov", False, ["my clip.mov"], "my clip.mov"),
    ("my clip.mov", True, [], "my clip.mov"),
    ("-clip.mov", False, ["-clip.mov"], "./-clip.mov"),
    ("-clip.mov", False, [], "./-clip.mov"),  # no such file, and still no option
    ("-report", False, [], "./-report"),  # an option with which ffprobe writes a log file
    ("-clip.mov", True, [], "./-clip.mov"),
    ("./-clip.mov", False, ["-clip.mov"], "./-clip.mov"),
    ("-", False, ["-"], "./-"),  # ffmpeg's standard input, but here a file of that name
    ("-", False, [], "./-"),
    ("-", True, [], "./-"),
    ("clip:1.mov", False, ["clip:1.mov"], "./clip:1.mov"),
    ("clip:1.mov", False, [], "clip:1.mov"),
    ("clip:1.mov", True, [], "./clip:1.mov"),
    ("./clip:1.mov", False, ["clip:1.mov"], "./clip:1.mov"),
    (":clip.mov", False, [":clip.mov"], "./:clip.mov"),  # the protocol "", which ffmpeg does not have either
    ("x.y+z-1:clip.mov", False, ["x.y+z-1:clip.mov"], "./x.y+z-1:clip.mov"),
    ("subfile,x:clip.mov", False, ["subfile,x:clip.mov"], "./subfile,x:clip.mov"),
    ("subfile,a\nb:clip.mov", False, ["subfile,a\nb:clip.mov"], "./subfile,a\nb:clip.mov"),  # also over a line break
    ("clip_1:x.mov", False, ["clip_1:x.mov"], "clip_1:x.mov"),  # "_" ends the protocol's characters
    ("my clip:1.mov", False, ["my clip:1.mov"], "my clip:1.mov"),  # and so does " "
    ("C:clip.mov", False, ["C:clip.mov"], "./C:clip.mov"),  # only looks like a Windows drive here
    ("C:clip.mov", False, [], "C:clip.mov"),
    ("dir/clip:1.mov", False, ["dir/clip:1.mov"], "dir/clip:1.mov"),  # a colon after a slash
    ("clip:1/x.mov", False, ["clip:1/x.mov"], "./clip:1/x.mov"),  # in a folder that looks like a protocol
    ("clip:1/x.mov", True, ["clip:1/"], "./clip:1/x.mov"),
    ("http://host/x.mp4", False, [], "http://host/x.mp4"),
    ("http://host/x.mp4", True, ["http://host/"], "./http://host/x.mp4"),  # an output is a file here
    ("concat:a.mov|b.mov", False, ["a.mov", "b.mov"], "concat:a.mov|b.mov"),
    ("file:clip.mov", False, ["clip.mov"], "file:clip.mov"),  # ffmpeg's spelling of clip.mov
    ("file:clip.mov", False, ["clip.mov", "file:clip.mov"], "./file:clip.mov"),  # a file named so is that file
    ("file:clip.mov", True, ["clip.mov"], "file:clip.mov"),
    ("file:clip.mov", True, ["clip.mov", "file:clip.mov"], "./file:clip.mov"),
    ("file:new.mov", True, [], "file:new.mov"),
    ("file:-clip.mov", False, ["-clip.mov"], "file:-clip.mov"),
    ("file:dir", False, ["file:dir/"], "./file:dir"),  # a folder named so
    ("file:dir/clip.mov", False, ["file:dir/clip.mov"], "./file:dir/clip.mov"),
    (Path("clip.mov"), False, ["clip.mov"], "clip.mov"),
    (Path("./-clip.mov"), False, ["-clip.mov"], "./-clip.mov"),
    (Path("clip:1.mov"), True, [], "./clip:1.mov"),
    (_BytesPath(b"clip:1.mov"), False, ["clip:1.mov"], "./clip:1.mov"),
    (_BytesPath(b"clip.mov"), False, ["clip.mov"], "clip.mov"),
]


def _spelling_id(given: str | os.PathLike, output: bool, made: list[str]) -> str:
    """Return the test id of a row of :data:`_SPELLINGS`: the name, in or out, its type and the files made."""
    made_here = f"-made={','.join(made)}" if made else ""
    return f"{os.fsdecode(given)}-{'out' if output else 'in'}-{type(given).__name__}{made_here}"


@pytest.mark.parametrize(
    ("given", "output", "made", "expected"),
    _SPELLINGS,
    ids=[_spelling_id(given, output, made) for given, output, made, _ in _SPELLINGS],
)
def test_ffmpeg_name_spells_a_file_as_ffmpeg_reads_it_and_other_names_as_written(
    given: str | os.PathLike,
    output: bool,
    made: list[str],
    expected: str,
    tmp_path: Path,
    clip: tuple[Path, torch.Tensor],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check the name an argument list of ffmpeg or ffprobe gets for each of a table of names.

    A relative name that starts with ``-``, which ffprobe would read as an option, always gets ``./``. So does one that
    libavformat would read as a protocol, ``file:NAME`` among them, where there is an entry of that name here, and
    where there is none, as an output, unless it is ``file:NAME``. Every other name stays as written, which for a
    ``str`` and a ``Path`` is ``str(path)``; ``file:NAME``, where nothing is named so, is ffmpeg's spelling of NAME.
    ffprobe reads each input whose file (as ``video._file_name`` gives it) is a file here, as that file; ffmpeg writes
    each output, whose folder is made here, as that file and no other. A file named ``file:...`` is made as a 5-frame
    cut of the 20-frame clip, so that the frames ffprobe counts tell which of the two it read.

    """
    path, _ = clip
    (tmp_path / "here").mkdir()
    monkeypatch.chdir(tmp_path / "here")  # beside it, the clip: ../clip.mov
    for name in made:
        if name.endswith("/"):
            Path(name).mkdir(parents=True)
            continue
        Path(name).parent.mkdir(parents=True, exist_ok=True)
        if name.startswith("file:"):  # a 5-frame cut, which tells it from a copy of the clip
            cut = ["ffmpeg", "-v", "error", "-i", str(path), "-frames:v", "5", "-c", "copy", "-f", "mov"]
            subprocess.run([*cut, os.path.join(os.curdir, name)], check=True)
            assert count_frames(Path.cwd() / name) == 5
        else:
            shutil.copyfile(path, Path(name))
    name = video._ffmpeg_name(given, output=output)
    assert name == expected
    if isinstance(given, (str, Path)) and not output and expected == os.fsdecode(given):
        assert name == str(given)
    file = video._file_name(given)  # the file ffmpeg is to open
    args = ["-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=nb_read_packets"]
    if not output and os.path.isfile(file):
        read = subprocess.run(["ffprobe", *args, "-of", "csv=p=0", name], capture_output=True, text=True, check=True)
        assert read.stdout.strip() == ("5" if file.startswith("file:") else "20")
    if output:  # over a file of that name, if there is one
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-c", "copy", "-f", "mov", name], check=True)
        assert count_frames(Path.cwd() / file) == 20
        assert sorted(os.listdir()) == sorted({Path(entry).parts[0] for entry in [*made, file]})


def test_ffmpeg_name_leaves_a_name_with_a_drive_as_written_where_ffmpeg_reads_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that where ffmpeg reads ``C:`` as a drive (on Windows), names with one are handed over as written.

    The test lends Windows' rule for a drive (``ntpath.splitdrive``, which takes the second character being ``:`` as
    libavformat's is_dos_path does there) to ``os.path``. A file of the name is here, which elsewhere gets ``./``.

    """
    monkeypatch.chdir(tmp_path)
    Path("C:clip.mov").touch()
    monkeypatch.setattr(os.path, "splitdrive", ntpath.splitdrive)
    assert video._ffmpeg_name("C:clip.mov") == "C:clip.mov"
    assert video._ffmpeg_name("C:\\clips\\out.mp4", output=True) == "C:\\clips\\out.mp4"
    assert video._ffmpeg_name("-clip.mov", output=True) == os.path.join(os.curdir, "-clip.mov")


@pytest.mark.parametrize("name", ["-clip.mov", "clip:1.mov"])
def test_video_functions_read_a_file_whose_name_ffmpeg_would_misread(
    name: str, tmp_path: Path, clip: tuple[Path, torch.Tensor], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that the readers give for ``name``, as a ``str`` and as a ``Path``, what they give for ``clip.mov``.

    They are probe, count_frames, read_frames, read_rgb8, StreamFrames and decode_luma. Without ``./``, ffprobe
    would take ``-clip.mov`` for an option, and ffmpeg and ffprobe would take ``clip:1.mov`` for the protocol "clip".

    """
    path, _ = clip
    monkeypatch.chdir(tmp_path)
    shutil.copyfile(path, Path(name))

    def read(given: str | Path, cache: str) -> list[Any]:
        """Return what each reader gives for ``given``, decoding its luma into ``cache``."""
        with StreamFrames(given, 20, 64, 48, first=2) as s:
            streamed = torch.stack([s[i] for i in range(3)])
        decode_luma(given, cache, 64, 48, 2, 5)
        frames = read_frames(given, 3, 4, 64, 48)
        return [
            probe(given),
            count_frames(given),
            frames,
            read_rgb8(given, [1, 4, 9], 64, 48),
            streamed,
            np.load(cache),
        ]

    expected = read("clip.mov", "ordinary.npy")
    assert expected[:2] == [video.VideoInfo(64, 48, 20, "60000/1001"), 20]
    for k, given in enumerate((name, Path(name))):
        got = read(given, f"luma{k}.npy")
        assert got[:2] == expected[:2]
        assert all(np.array_equal(a, b) for a, b in zip(got[2:], expected[2:], strict=True))


@pytest.mark.parametrize("name", ["-clip.mov", "clip:1.mov"])
def test_video_functions_write_a_file_whose_name_ffmpeg_would_misread(
    name: str, tmp_path: Path, clip: tuple[Path, torch.Tensor], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that write_prores, retag_bt709 and SegmentWriter write the files such names say, and no other file.

    The ProRes file reads back as the clip does, the retag sets the Rec.709 tags, and the segment writer keeps its
    segment in a folder named ``-clip.segments`` or ``clip:1.segments``. Without ``./``, ffmpeg would take each
    output for an option or a protocol.

    """
    path, noisy = clip
    monkeypatch.chdir(tmp_path)
    write_prores(noisy, name, "60000/1001")
    assert torch.equal(read_frames(name, 0, 20, 64, 48), read_frames(path, 0, 20, 64, 48))
    srgb = Path(name.replace("clip", "srgb"))  # -srgb.mov, srgb:1.mov
    tag_srgb(path, tmp_path / "srgb.mov").rename(srgb)
    retag_bt709(srgb)
    assert (prores_tags(srgb), colr_tags(srgb)) == (REC709, REC709)
    seg_dir = Path(name.replace(".mov", ".segments"))
    seg_dir.mkdir()
    with SegmentWriter(seg_dir, 64, 48, "60000/1001", 4, 4, encoder=X265_MAIN10, log=lambda m: None) as w:
        for t in range(4):
            w.write(t, noisy[t])
    assert [p.name for p in seg_dir.iterdir()] == ["000000-000004.mp4"]
    assert count_frames(seg_dir / "000000-000004.mp4") == 4
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(["clip.mov", name, srgb.name, seg_dir.name])


def test_read_rgb8_returns_exactly_the_listed_frames(clip: tuple[Path, torch.Tensor]) -> None:
    """Check that frames picked with gaps between them come back once each, in order, as 8-bit RGB."""
    path, noisy = clip
    got = read_rgb8(path, [2, 5, 11], 64, 48)
    assert (got.shape, got.dtype) == ((3, 48, 64, 3), np.uint8)
    inputs = noisy.numpy()
    for k, t in enumerate((2, 5, 11)):
        dist = np.abs(inputs - got[k] / 255.0).mean(axis=(1, 2, 3))
        assert int(dist.argmin()) == t


def _numbered_clip(path: Path, n: int) -> Path:
    """Write ``n`` 16x16 frames losslessly, each with its frame number in red (low byte) and green (high byte).

    Returns:
        ``path``.

    """
    t = np.arange(n)
    frames = np.zeros((n, 16, 16, 3), np.uint8)
    frames[..., 0], frames[..., 1] = (t % 256)[:, None, None], (t // 256)[:, None, None]
    raw = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "16x16", "-r", "60", "-i", "-"]
    subprocess.run(["ffmpeg", "-v", "error", *raw, "-c:v", "rawvideo", str(path)], input=frames.tobytes(), check=True)
    return path


def _numbers(frames: np.ndarray) -> list[int]:
    """Return the frame numbers that :func:`_numbered_clip` wrote into (N, 16, 16, 3) frames."""
    return [int(r) + 256 * int(g) for r, g in frames[:, 0, 0, :2]]


def _with_gap(src: Path, dst: Path) -> Path:
    """Copy the 60 fps clip ``src`` losslessly to ``dst`` with frames 4 onwards six frame periods later: a gap.

    Returns:
        ``dst``.

    """
    timing = ["-vf", "setpts=PTS+gte(N\\,4)*6/(60*TB)", "-fps_mode", "passthrough"]  # the pictures stay as they are
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), *timing, "-c:v", "rawvideo", str(dst)], check=True)
    return dst


def _grey_clip(path: Path, n: int) -> Path:
    """Write ``n`` (at most 8) grey 16x16 frames losslessly at 60 fps, frame t at level 20 + 30 t of 255.

    Unlike :func:`_numbered_clip`, the number is in the brightness, so it survives in the luma too.

    Returns:
        ``path``.

    """
    levels = (20 + 30 * np.arange(n)).astype(np.uint8)
    frames = np.broadcast_to(levels[:, None, None, None], (n, 16, 16, 3))
    raw = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "16x16", "-r", "60", "-i", "-"]
    subprocess.run(["ffmpeg", "-v", "error", *raw, "-c:v", "rawvideo", str(path)], input=frames.tobytes(), check=True)
    return path


def _grey_numbers(levels: np.ndarray | torch.Tensor) -> list[int]:
    """Return the frame numbers of :func:`_grey_clip` frames from their mean levels (0..255)."""
    return [round((float(level) - 20) / 30) for level in levels]


def test_read_frames_keeps_frame_numbers_across_a_timestamp_gap(tmp_path: Path) -> None:
    """Check that reading across a gap yields each requested picture exactly once."""
    src = _numbered_clip(tmp_path / "regular.nut", 8)
    gapped = _with_gap(src, tmp_path / "gapped.nut")
    got = read_frames(gapped, 2, 5, 16, 16)
    assert _numbers((got * 255).round().to(torch.uint8).numpy()) == [2, 3, 4, 5, 6]
    assert torch.equal(got, read_frames(src, 2, 5, 16, 16))


def test_stream_frames_keeps_frame_numbers_across_a_timestamp_gap(tmp_path: Path) -> None:
    """Check that streaming from frame 2 across a gap yields each picture exactly once, up to the last."""
    gapped = _with_gap(_grey_clip(tmp_path / "regular.nut", 8), tmp_path / "gapped.nut")
    with StreamFrames(gapped, 8, 16, 16, first=2) as s:
        got = torch.stack([s[i] for i in range(len(s))])
    assert _grey_numbers(got.mean(dim=(1, 2, 3)) * 255) == [2, 3, 4, 5, 6, 7]


def test_decode_luma_keeps_frame_numbers_across_a_timestamp_gap(tmp_path: Path) -> None:
    """Check that a luma decode from frame 2 across a gap caches each picture exactly once."""
    gapped = _with_gap(_grey_clip(tmp_path / "regular.nut", 8), tmp_path / "gapped.nut")
    decode_luma(gapped, tmp_path / "y.npy", 16, 16, 2, 5)
    luma = np.load(tmp_path / "y.npy").mean(axis=(1, 2))
    assert _grey_numbers((luma / 4 - 16) * 255 / 219) == [2, 3, 4, 5, 6]  # 10-bit video range back to 0..255


def test_read_rgb8_keeps_frame_numbers_across_a_timestamp_gap(tmp_path: Path) -> None:
    """Check that frames listed before, after and across a gap come back as exactly the listed pictures."""
    gapped = _with_gap(_numbered_clip(tmp_path / "regular.nut", 8), tmp_path / "gapped.nut")
    for frames in ([1, 3, 4, 6, 7], [2, 3, 4, 5, 6], [3, 4], [4], [0, 7]):
        assert _numbers(read_rgb8(gapped, frames, 16, 16)) == frames


def test_read_rgb8_reads_ranges_steps_and_scattered_frames(tmp_path: Path) -> None:
    """Check that ranges with and without a step, single frames, both ends and random lists come back exactly."""
    path = _numbered_clip(tmp_path / "numbered.nut", 40)
    rng = np.random.default_rng(0)
    lists = [list(range(40)), list(range(1, 40, 3)), [0], [39], [17], [0, 39], [0, 1, 2, 7, 8, 9, 20, 30, 39]]
    lists += [sorted(rng.choice(40, size, replace=False).tolist()) for size in (2, 5, 13, 30)]
    for frames in lists:
        got = read_rgb8(path, frames, 16, 16)
        assert (got.shape, got.dtype) == ((len(frames), 16, 16, 3), np.uint8)
        assert _numbers(got) == frames


def test_read_rgb8_reads_a_frame_list_too_long_for_one_ffmpeg_argument(tmp_path: Path) -> None:
    """Check that 12,000 frames are read (one term per frame would exceed Linux's 128 KiB limit on one argument)."""
    path = _numbered_clip(tmp_path / "long.nut", 12000)
    assert _numbers(read_rgb8(path, range(12000), 16, 16)) == list(range(12000))


def test_read_rgb8_splits_a_long_selection_over_several_ffmpeg_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that a selection longer than one call takes is read in parts and joined in order."""
    path = _numbered_clip(tmp_path / "numbered.nut", 40)
    frames = [0, 1, 3, 4, 6, 7, 9, 10, 12, 13, 20, 25, 30, 35, 39]  # a term per frame up to 13, then one for 20-35
    calls: list[list[str]] = []
    run = subprocess.run

    def counted(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        """Record the ffmpeg call and run it."""
        calls.append(args)
        return run(args, **kwargs)

    monkeypatch.setattr(video, "MAX_SELECT", 40)  # room for four single-frame terms per call
    monkeypatch.setattr(subprocess, "run", counted)
    got = read_rgb8(path, frames, 16, 16)
    assert len(calls) > 1
    assert sum(int(c[c.index("-frames:v") + 1]) for c in calls) == len(frames)  # each call stops after its frames
    assert _numbers(got) == frames


def test_read_rgb8_refuses_frame_lists_it_cannot_answer(tmp_path: Path) -> None:
    """Check that repeated, decreasing and negative frame numbers are refused and that no frames give none."""
    path = _numbered_clip(tmp_path / "numbered.nut", 10)
    for frames in ([3, 3, 5], [5, 3], [-1, 2]):
        with pytest.raises(ValueError, match="strictly increasing and from 0"):
            read_rgb8(path, frames, 16, 16)
    assert read_rgb8(path, [], 16, 16).shape == (0, 16, 16, 3)


def test_read_rgb8_refuses_frames_past_the_end_of_the_file(tmp_path: Path) -> None:
    """Check that a list that runs past the last frame raises instead of returning fewer frames than listed."""
    path = _numbered_clip(tmp_path / "numbered.nut", 10)
    assert _numbers(read_rgb8(path, [2, 9], 16, 16)) == [2, 9]  # frame 9 is the last one
    with pytest.raises(RuntimeError, match="got 1 of the 3 listed frames"):
        read_rgb8(path, [2, 10, 12], 16, 16)


# Four flat 16-pixel-wide bars across a 64-pixel-wide frame: dark grey, light grey, saturated orange, saturated teal.
BARS = torch.tensor([[0.1, 0.1, 0.1], [0.9, 0.9, 0.9], [0.9, 0.4, 0.1], [0.1, 0.6, 0.8]])


def _bars(n: int) -> torch.Tensor:
    """Return ``n`` 64x48 frames of the four colour bars."""
    return BARS.repeat_interleave(16, 0).expand(n, 48, 64, 3).contiguous()


def _bar_means(frame: torch.Tensor) -> torch.Tensor:
    """Return the mean colour of the middle 8 columns of each bar of a (48, 64, 3) frame, shape (4, 3)."""
    return torch.stack([frame[:, 16 * k + 4 : 16 * k + 12].reshape(-1, 3).mean(0) for k in range(4)])


def test_write_prores_keeps_levels_and_colours(tmp_path: Path) -> None:
    """Check the Rec.709 tags, per frame and in the container, and that greys and saturated colours read back.

    The colours come back within 0.01, which needs video range and the Rec.709 matrix.

    """
    path = tmp_path / "bars.mov"
    write_prores(_bars(2), path, "25/1")
    assert prores_tags(path) == REC709
    assert colr_tags(path) == REC709
    # 10-bit 4:2:2 is off by under 0.001 here; a full-range or BT.601 mix-up moves some bars by 0.04 or more
    assert torch.allclose(_bar_means(read_frames(path, 0, 1, 64, 48)[0]), BARS, atol=0.01)


def test_write_prores_whose_ffmpeg_exits_at_once_raises_and_leaves_no_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that ffmpeg exiting before it has taken every frame gives one error, with its pipe closed and it reaped.

    ffmpeg cannot open a file in a folder that does not exist, and exits while it is still being sent frames.

    """
    started: list[subprocess.Popen[Any]] = []
    popen = subprocess.Popen

    def recorded(*args: Any, **kwargs: Any) -> subprocess.Popen[Any]:
        """Start the process and keep it."""
        p = popen(*args, **kwargs)
        started.append(p)
        return p

    monkeypatch.setattr(subprocess, "Popen", recorded)
    path = tmp_path / "missing" / "clip.mov"
    # 12 MB: more than ffmpeg reads before it tries to open the file, and more than a pipe holds
    frames = torch.full((40, 192, 256, 3), 0.5)
    with pytest.raises(RuntimeError, match=re.escape(f"ffmpeg failed writing {path}")) as failed:
        write_prores(frames, path, "25/1")
    assert failed.value.__context__ is None  # one error, not a broken pipe and then this one
    [p] = started
    assert p.returncode not in (None, 0)  # waited for, and it failed
    assert p.stdin is not None
    assert p.stdin.closed
    assert list(tmp_path.iterdir()) == []


def test_retag_bt709_retags_an_srgb_prores_without_touching_the_pixels(
    tmp_path: Path, clip: tuple[Path, torch.Tensor]
) -> None:
    """Check that a ProRes tagged sRGB, as ComfyUI writes it, is retagged Rec.709 in place with the same pixels.

    The tags are checked in the frame headers and in the container, which the retag sets separately.

    """
    path, _ = clip
    srgb = tag_srgb(path, tmp_path / "srgb.mov")
    srgb_codes = (1, 13, 1)  # Rec.709 primaries and matrix, sRGB transfer
    assert (prores_tags(srgb), colr_tags(srgb)) == (srgb_codes, srgb_codes)
    before = read_frames(srgb, 0, 20, 64, 48)
    retag_bt709(srgb)
    assert (prores_tags(srgb), colr_tags(srgb)) == (REC709, REC709)
    assert torch.equal(read_frames(srgb, 0, 20, 64, 48), before)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["clip.mov", "srgb.mov"]  # no temporary file left


def test_retag_bt709_that_fails_leaves_the_file_as_it_was_and_no_temporary_file(tmp_path: Path) -> None:
    """Check that retagging a file that is not ProRes raises, and leaves that file unchanged and nothing next to it.

    Without the cleanup, ffmpeg's failure would leave behind the retagged copy it had begun.

    """
    path = tmp_path / "mpeg4.mp4"
    source = ["-f", "lavfi", "-i", "testsrc=size=64x48:rate=25:duration=0.2", "-c:v", "mpeg4"]
    subprocess.run(["ffmpeg", "-v", "error", *source, str(path)], check=True)
    before = path.read_bytes()
    with pytest.raises(subprocess.CalledProcessError):
        retag_bt709(path)
    assert [p.name for p in tmp_path.iterdir()] == ["mpeg4.mp4"]
    assert path.read_bytes() == before


@pytest.mark.parametrize("given", ["ProRes", "not ProRes", "missing"])
def test_retag_bt709_touches_no_other_file_next_to_the_one_it_retags(
    tmp_path: Path, clip: tuple[Path, torch.Tensor], given: str
) -> None:
    """Check that a retag, done or failed, leaves alone a file of the caller's named ``<name>.retag<suffix>``.

    The file is next to a ProRes that is retagged, a file that is not ProRes (ffmpeg fails as it sets up its output)
    or a missing file (ffmpeg fails before it gets to its output). Without a name of its own for the copy, ffmpeg would
    write the copy over that file, and the retag would then move it over the ProRes or the cleanup delete it.

    """
    path, _ = clip  # ProRes, which is retagged
    if given == "not ProRes":
        path = tmp_path / "mpeg4.mp4"
        source = ["-f", "lavfi", "-i", "testsrc=size=64x48:rate=25:duration=0.2", "-c:v", "mpeg4"]
        subprocess.run(["ffmpeg", "-v", "error", *source, str(path)], check=True)
    elif given == "missing":
        path = tmp_path / "missing.mov"
    own = path.with_suffix(".retag" + path.suffix)
    own.write_bytes(b"the caller's own file")
    names = sorted(p.name for p in tmp_path.iterdir())
    if given == "ProRes":
        retag_bt709(path)
        assert (prores_tags(path), colr_tags(path)) == (REC709, REC709)
    else:
        with pytest.raises(subprocess.CalledProcessError):
            retag_bt709(path)
    assert own.read_bytes() == b"the caller's own file"
    assert sorted(p.name for p in tmp_path.iterdir()) == names


def test_retag_bt709_retags_the_file_that_file_colon_name_means_and_leaves_nothing_behind(
    tmp_path: Path, clip: tuple[Path, torch.Tensor], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check retag_bt709 on ``file:NAME``: the file NAME, or the file literally named ``file:NAME`` where there is one.

    The other file stays as it was, and no copy is left next to either, also where ffmpeg fails on a file that is not
    ProRes. Without the copy named as ffmpeg writes it, the retag would end in FileNotFoundError after ffmpeg had
    written the copy, which would stay, and the file would keep its sRGB tags. ``./file:x.mov`` and ``file:file:x.mov``
    name a file literally named ``file:x.mov``, which is not there: ffmpeg fails, and no such file is made. Without the
    name handed to ffmpeg as given, either would retag a copy of x.mov into a new file named ``file:x.mov``.

    """
    path, _ = clip
    monkeypatch.chdir(tmp_path)  # where the clip is
    tag_srgb(path, tmp_path / "x.mov")
    tag_srgb(path, tmp_path / "y.mov")
    shutil.copyfile("y.mov", "file:y.mov")
    for name in ("t.mov", "file:u.mov"):
        Path(name).write_text("not a video\n")
    unchanged = {name: Path(name).read_bytes() for name in ("y.mov", "t.mov", "file:u.mov")}
    retag_bt709("file:x.mov")
    assert (prores_tags("x.mov"), colr_tags("x.mov")) == (REC709, REC709)
    retag_bt709("file:y.mov")
    assert (prores_tags("file:y.mov"), colr_tags("file:y.mov")) == (REC709, REC709)
    unchanged["x.mov"] = Path("x.mov").read_bytes()
    # t.mov, the file named file:u.mov, and twice a file named file:x.mov, which is not here
    for name in ("file:t.mov", "file:u.mov", "./file:x.mov", "file:file:x.mov"):
        with pytest.raises(subprocess.CalledProcessError):
            retag_bt709(name)
    assert {name: Path(name).read_bytes() for name in unchanged} == unchanged
    files = ["clip.mov", "x.mov", "y.mov", "file:y.mov", "t.mov", "file:u.mov"]
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(files)


def test_stream_frames_from_an_offset_matches_read_frames(clip: tuple[Path, torch.Tensor]) -> None:
    """Check that streaming from a later frame returns the same frames as a direct read."""
    path, _ = clip
    s = StreamFrames(path, 20, 64, 48, first=7)
    try:
        assert len(s) == 13
        got = torch.stack([s[i] for i in range(3)])
    finally:
        s.close()
    assert torch.equal(got, read_frames(path, 7, 3, 64, 48))


def test_stream_frames_stops_the_decoder_after_its_last_frame(
    clip: tuple[Path, torch.Tensor], capfd: pytest.CaptureFixture[str]
) -> None:
    """Check that exposing only the first frames of a file reads them without ffmpeg errors about a closed pipe."""
    path, noisy = clip
    capfd.readouterr()
    with StreamFrames(path, 5, 64, 48) as s:
        got = torch.stack([s[i] for i in range(5)])
    assert capfd.readouterr().err == ""
    assert torch.equal(got, read_frames(path, 0, 5, 64, 48))


def test_stream_frames_must_be_read_in_order(clip: tuple[Path, torch.Tensor]) -> None:
    """Check that skipping ahead in the stream and asking for a frame again are both refused."""
    path, _ = clip
    with StreamFrames(path, 20, 64, 48) as s:
        with pytest.raises(RuntimeError, match="in order"):
            s[1]
        assert s[0].shape == (48, 64, 3)
        with pytest.raises(RuntimeError, match="in order"):
            s[0]  # frame 0 was read already


def test_segment_writer_keeps_only_complete_segments(tmp_path: Path, clip: tuple[Path, torch.Tensor]) -> None:
    """Check that only finished segments get their final name and that frames must arrive in order."""
    _, noisy = clip
    with SegmentWriter(tmp_path, 64, 48, "60000/1001", 10, 4, encoder=X265_MAIN10, log=lambda m: None) as w:
        for t in range(6):
            w.write(t, noisy[t])
        assert (tmp_path / "000000-000004.mp4").exists()
        assert count_frames(tmp_path / "000000-000004.mp4") == 4
        assert w.busy  # frames 4 and 5 are in the open second segment
        with pytest.raises(RuntimeError, match="expected frame 6"):
            w.write(9, noisy[9])
    # leaving the block stopped the encoder and dropped the unfinished segment
    assert not w.busy
    assert sorted(p.name for p in tmp_path.glob("*.mp4")) == ["000000-000004.mp4"]


def test_segment_writer_checks_frame_order_between_segments_and_after_abort(tmp_path: Path) -> None:
    """Check that a resumed writer takes consecutive frames and retries a dropped segment from its start."""
    frame = _bars(1)[0]
    with SegmentWriter(tmp_path, 64, 48, "25/1", 7, 2, encoder=X265_MAIN10, log=lambda m: None) as w:
        for t in (-1, 7):
            with pytest.raises(RuntimeError, match=f"frame {t} is outside"):
                w.write(t, frame)
            assert not w.busy
        w.write(3, frame)  # resume at any frame, even when the segment length changed
        w.write(4, frame)
        for t in (3, 6):  # neither overwrite the completed segment nor leave a gap
            with pytest.raises(RuntimeError, match="expected frame 5"):
                w.write(t, frame)
            assert not w.busy
        w.write(5, frame)
        w.abort()
        with pytest.raises(RuntimeError, match="expected frame 5"):
            w.write(6, frame)
        w.write(5, frame)
        w.write(6, frame)
        with pytest.raises(RuntimeError, match="frame 7 is outside"):
            w.write(7, frame)
        assert not w.busy
    assert sorted(p.name for p in tmp_path.iterdir()) == ["000003-000005.mp4", "000005-000007.mp4"]


def test_segment_writer_goes_on_after_its_log_failed(tmp_path: Path) -> None:
    """Check a log that raises when a segment is finished, as a full disk makes it: the segment is kept, and closed."""
    failures = [OSError("no space left")]

    def log(message: str) -> None:
        """Raise the error the first time only."""
        if failures:
            raise failures.pop()

    frame = torch.full((48, 64, 3), 0.5)
    writer = SegmentWriter(tmp_path, 64, 48, "25/1", 4, 2, X265_MAIN10, log)
    writer.write(0, frame)
    with pytest.raises(OSError, match="no space left"):
        writer.write(1, frame)
    assert not writer.busy
    writer.write(2, frame)
    writer.write(3, frame)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["000000-000002.mp4", "000002-000004.mp4"]


def test_segment_writer_keeps_levels_colours_and_frame_rate(tmp_path: Path) -> None:
    """Check a segment's frame rate and Rec.709 tags (per frame and in the container), and its greys and colours.

    The greys and saturated colours read back within 0.01.

    """
    with SegmentWriter(tmp_path, 64, 48, "60000/1001", 2, 2, encoder=X265_MAIN10, log=lambda m: None) as w:
        for t, frame in enumerate(_bars(2)):
            w.write(t, frame)
    segment = tmp_path / "000000-000002.mp4"
    info = probe(segment)
    assert (info.frames, info.fps) == (2, "60000/1001")
    assert frame_tags(segment) == REC709_FRAME
    assert colr_tags(segment) == REC709
    # HEVC 4:2:0 is off by about 0.002 here; the BT.601 matrix instead of Rec.709 moves the colours by up to 0.048
    assert torch.allclose(_bar_means(read_frames(segment, 0, 1, 64, 48)[0]), BARS, atol=0.01)


@pytest.fixture
def encoder_input(monkeypatch: pytest.MonkeyPatch) -> list[bytearray]:
    """Replace the encoders with stand-ins that encode nothing; return the bytes each one started was sent."""
    sent: list[bytearray] = []

    class Pipe:
        """Keeps what is written into it."""

        def __init__(self) -> None:
            self.data = bytearray()
            sent.append(self.data)

        def write(self, data: bytes) -> int:
            """Keep ``data``."""
            self.data += data
            return len(data)

        def close(self) -> None:
            """Do nothing: what was written stays readable."""

    class Encoder:
        """Stands in for the ffmpeg process of a segment or ProRes file."""

        def __init__(self, args: list[str], stdin: int) -> None:
            self.stdin = Pipe()

        def kill(self) -> None:
            """Do nothing: no process runs."""

        def wait(self) -> int:
            """Return the exit status of an encoder that succeeded."""
            return 0

    monkeypatch.setattr(subprocess, "Popen", Encoder)
    return sent


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_writers_scale_frames_to_16_bits_without_losing_precision(
    tmp_path: Path, encoder_input: list[bytearray], dtype: torch.dtype
) -> None:
    """Check both writers on half precision through double, including white and a rounding boundary at 0.5."""
    levels = torch.tensor([0.0, 0.25, 0.5 - 1e-10, 0.75, 1.0], dtype=dtype)
    frames = levels.view(-1, 1, 1, 1).expand(-1, 2, 2, 3)
    write_prores(frames, tmp_path / "greys.mov", "25/1")
    with SegmentWriter(tmp_path, 2, 2, "25/1", 10, 10) as w:
        for t, frame in enumerate(frames):
            w.write(t, frame)
    # Only double precision can distinguish 0.5 - 1e-10 from 0.5, which rounds up to 32768.
    grey = 32767 if dtype == torch.float64 else 32768
    expected = np.repeat(np.array([0, 16384, grey, 49151, 65535], np.uint16), 2 * 2 * 3).tobytes()
    assert encoder_input == [expected, expected]


def test_segment_writer_sends_frames_within_0_to_1_to_the_encoder_unchanged(
    tmp_path: Path, encoder_input: list[bytearray]
) -> None:
    """Check the encoder's input for frames within 0..1, both ends included: value x 65535, rounded, as 16 bits."""
    frames = torch.rand(3, 48, 64, 3, generator=torch.Generator().manual_seed(9))
    frames[0, 0, :2] = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    with SegmentWriter(tmp_path, 64, 48, "25/1", 10, 10, encoder=X265_MAIN10, log=lambda m: None) as w:
        for t, frame in enumerate(frames):
            w.write(t, frame)
    [sent] = encoder_input  # three frames of a ten-frame segment: unfinished, so no segment file is looked for
    assert bytes(sent) == (frames.numpy() * 65535.0 + 0.5).astype(np.uint16).tobytes()


def test_segment_writer_clamps_values_outside_0_to_1(tmp_path: Path, encoder_input: list[bytearray]) -> None:
    """Check that values above 1 reach the encoder as white and values below 0 as black, not wrapped around."""
    frame = torch.full((48, 64, 3), 0.5)
    for k, value in enumerate((1.05, 7.0, -0.05, -3.0)):  # a 16-pixel-wide bar of each
        frame[:, 16 * k : 16 * k + 16] = value
    with SegmentWriter(tmp_path, 64, 48, "25/1", 10, 10, encoder=X265_MAIN10, log=lambda m: None) as w:
        w.write(0, frame)
    [sent] = encoder_input
    got = np.frombuffer(bytes(sent), np.uint16).reshape(48, 64, 3)
    assert (got[:, :32] == 65535).all()
    assert (got[:, 32:] == 0).all()


def test_segment_writer_takes_frames_that_require_grad(tmp_path: Path, encoder_input: list[bytearray]) -> None:
    """Check that frames that require grad reach the encoder as the same bytes as the frames without it.

    Without detach(), the writer would stop at them: torch gives no NumPy array of a tensor that requires grad.

    """
    frames = torch.rand(2, 48, 64, 3, generator=torch.Generator().manual_seed(4))
    with SegmentWriter(tmp_path, 64, 48, "25/1", 10, 10, encoder=X265_MAIN10, log=lambda m: None) as w:
        for t, frame in enumerate(frames.clone().requires_grad_()):
            w.write(t, frame)
    [sent] = encoder_input
    assert bytes(sent) == (frames.numpy() * 65535.0 + 0.5).astype(np.uint16).tobytes()


def test_segment_writer_whose_encoder_exits_early_raises_and_leaves_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that an encoder that exits before it has taken every frame gives RuntimeError, waited for, its file gone.

    ffmpeg knows no encoder of this name, and exits while it is still being sent frames. Without the check, the writer
    would raise BrokenPipeError, which its docstring does not give.

    """
    started: list[subprocess.Popen[Any]] = []
    popen = subprocess.Popen

    def recorded(*args: Any, **kwargs: Any) -> subprocess.Popen[Any]:
        """Start the process and keep it."""
        p = popen(*args, **kwargs)
        started.append(p)
        return p

    def write_every_frame(w: SegmentWriter) -> None:
        """Write 30 frames of mid grey, 8.8 MB: more than ffmpeg reads before it fails, and more than a pipe holds."""
        for t in range(30):
            w.write(t, torch.full((192, 256, 3), 0.5))

    monkeypatch.setattr(subprocess, "Popen", recorded)
    segment = tmp_path / "000000-000030.partial.mp4"
    with SegmentWriter(tmp_path, 256, 192, "25/1", 30, 30, encoder=["-c:v", "no_such_encoder"], log=print) as w:
        with pytest.raises(RuntimeError, match=f"^{re.escape(f'encoder failed on {segment}')}$"):
            write_every_frame(w)
        # checked inside the with block, whose end would kill, wait for and close the encoder anyway
        [p] = started
        assert p.returncode not in (None, 0)  # waited for, and it failed
        assert p.stdin is not None
        assert p.stdin.closed
    assert list(tmp_path.iterdir()) == []


def test_segment_writer_whose_encoder_is_gone_at_a_segments_last_frame_raises_and_leaves_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that an encoder that is gone when a segment's last frame is flushed gives the same RuntimeError.

    ffmpeg knows no option of this name and exits at once, which the stand-in waits for. The one small frame stays in
    the writer's buffer until the writer closes the encoder's input, and then meets a pipe that nobody reads. Without
    the check, that close would raise BrokenPipeError.

    """
    popen = subprocess.Popen

    def exited(*args: Any, **kwargs: Any) -> subprocess.Popen[Any]:
        """Start the process and wait until it has exited."""
        p = popen(*args, **kwargs)
        p.wait(timeout=30)
        return p

    monkeypatch.setattr(subprocess, "Popen", exited)
    segment = tmp_path / "000000-000001.partial.mp4"
    with SegmentWriter(tmp_path, 2, 2, "25/1", 1, 1, encoder=["-no_such_option"], log=print) as w:
        with pytest.raises(RuntimeError, match=f"^{re.escape(f'encoder failed on {segment}')}$"):
            w.write(0, torch.full((2, 2, 3), 0.5))
    assert list(tmp_path.iterdir()) == []


def test_writers_refuse_frames_of_another_shape(tmp_path: Path) -> None:
    """Check frames with as many values as the right one has, or more: they would be written as a scrambled picture."""
    with SegmentWriter(tmp_path, 96, 64, "25/1", 4, 4, encoder=X265_MAIN10, log=lambda m: None) as w:
        for shape in [(96, 64, 3), (48, 128, 3), (64, 96, 4), (64, 96)]:
            with pytest.raises(ValueError, match=re.escape(f"frame 0 has the shape {shape}, not (64, 96, 3)")):
                w.write(0, torch.zeros(shape))
        assert not w.busy
    with pytest.raises(ValueError, match="the frames have 4 channels, not 3"):
        write_prores(torch.zeros(2, 64, 96, 4), tmp_path / "out.mov", "25/1")
    assert list(tmp_path.iterdir()) == []


def test_segment_writer_refuses_a_frame_that_is_not_finite(tmp_path: Path, clip: tuple[Path, torch.Tensor]) -> None:
    """Check that a frame with NaN or an infinite value is refused by number and that its segment is not kept.

    Finished segments stay; a refused first frame of a segment starts no encoder.

    """
    _, noisy = clip
    seg_dir = tmp_path / "segments"
    seg_dir.mkdir()
    refused = "holds values that are not finite (NaN or infinite)"
    for value in (float("nan"), float("inf"), float("-inf")):
        bad = noisy[5].clone()
        bad[10, 20, 1] = value
        with SegmentWriter(seg_dir, 64, 48, "60000/1001", 8, 4, encoder=X265_MAIN10, log=lambda m: None) as w:
            for t in range(5):
                w.write(t, noisy[t])
            with pytest.raises(ValueError, match=re.escape(f"frame 5 {refused}")):
                w.write(5, bad)
        assert [p.name for p in seg_dir.iterdir()] == ["000000-000004.mp4"]  # frames 4-7 were dropped
        with SegmentWriter(seg_dir, 64, 48, "60000/1001", 8, 4, encoder=X265_MAIN10, log=lambda m: None) as w:
            with pytest.raises(ValueError, match=re.escape(f"frame 4 {refused}")):
                w.write(4, bad)
            assert not w.busy
        assert [p.name for p in seg_dir.iterdir()] == ["000000-000004.mp4"]


def test_segment_chain_stops_at_a_broken_segment(tmp_path: Path, clip: tuple[Path, torch.Tensor]) -> None:
    """Check that a segment ffprobe cannot read ends the chain, and that it and everything after it are deleted.

    The settings the segments were made with stay.
    """
    _, noisy = clip
    seg_dir = tmp_path / "out.segments"
    seg_dir.mkdir()
    (seg_dir / "settings.json").write_text("{}")
    # a 16-frame run cut short while it encoded frames 12-15
    with SegmentWriter(seg_dir, 64, 48, "60000/1001", 16, 4, encoder=X265_MAIN10, log=lambda m: None) as w:
        for t in range(12):
            w.write(t, noisy[t])
    (seg_dir / "000012-000016.partial.mp4").write_bytes(b"")
    (seg_dir / "concat.txt").write_text("file '000000-000004.mp4'\n")
    broken = seg_dir / "000004-000008.mp4"
    broken.write_bytes(broken.read_bytes()[:600])  # what a power cut can leave of a written file: part of its header
    assert count_frames(broken) == -1
    assert segment_chain(seg_dir, 16) == ([seg_dir / "000000-000004.mp4"], 4)
    assert sorted(p.name for p in seg_dir.iterdir()) == ["000000-000004.mp4", "settings.json"]


def _decode(path: Path, n: int) -> np.ndarray:
    """Return the first ``n`` frames of a 64x48 video as a numpy array."""
    return read_frames(path, 0, n, 64, 48).numpy()


def test_resumed_run_matches_an_uninterrupted_run(tmp_path: Path, clip: tuple[Path, torch.Tensor]) -> None:
    """Check that a run that crashed and was resumed gives exactly the output of a run that never stopped."""
    path, _ = clip
    kw: dict[str, Any] = {
        "radius": 2,
        "sigma": 10.0,
        "segment": 6,
        "device": "cpu",
        "encoder": X265_MAIN10,
        "log": print,
        "torch_threads": torch.get_num_threads(),  # keep this process's setting for the tests that follow
    }
    full = stabilize_video(path, path, tmp_path / "full.mp4", raft=ZeroFlowRaft(), **kw)

    # crash part-way: the stub fails after enough flow batches for the first two segments
    out = tmp_path / "resumed.mp4"
    with pytest.raises(RuntimeError, match="simulated crash"):
        stabilize_video(path, path, out, raft=ZeroFlowRaft(fail_after=13), **kw)
    seg_dir = tmp_path / "resumed.segments"
    # the two segments finished before the crash stay; the partial third one was dropped
    assert sorted(p.name for p in seg_dir.glob("*.mp4")) == ["000000-000006.mp4", "000006-000012.mp4"]
    stabilize_video(path, path, out, raft=ZeroFlowRaft(), **kw)

    assert not seg_dir.exists()
    assert count_frames(out) == count_frames(full) == 20
    assert np.array_equal(_decode(out, 20), _decode(full, 20))


def test_stabilize_video_reads_and_writes_files_whose_names_ffmpeg_would_misread(
    tmp_path: Path, clip: tuple[Path, torch.Tensor], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check runs whose SRC, REF and OUT are named ``-NAME`` or ``NAME:1``: the frames of a run with ordinary names.

    A run that crashed continues; each leaves only OUT behind, in its join list's and segments' folder too. The checks
    still compare files: an OUT ``./-o.mp4`` that is SRC ``-o.mp4`` is refused, and so is a SRC that is one of the
    files in OUT's segments folder ``-w.segments``. Without ``./``, ffprobe would take ``-src.mov`` for an option,
    ffmpeg ``ref:1.mov`` for the protocol "ref", and the first segment of ``-o.mp4`` and ``o:1.mp4`` would fail.

    """
    path, _ = clip
    monkeypatch.chdir(tmp_path)
    kw: dict[str, Any] = {
        "radius": 2,
        "sigma": 10.0,
        "segment": 6,
        "device": "cpu",
        "encoder": X265_MAIN10,
        "log": lambda m: None,
        "torch_threads": torch.get_num_threads(),  # keep this process's setting for the tests that follow
    }
    expected = _decode(stabilize_video("clip.mov", "clip.mov", "full.mp4", raft=ZeroFlowRaft(), **kw), 20)
    for name in ("-src.mov", "ref:1.mov"):
        shutil.copyfile(path, Path(name))
    for src, ref, out in [("-src.mov", "ref:1.mov", "-o.mp4"), (Path("ref:1.mov"), "./-src.mov", "o:1.mp4")]:
        assert stabilize_video(src, ref, out, raft=ZeroFlowRaft(), **kw) == Path(out)
        assert np.array_equal(_decode(Path(out), 20), expected)
    with pytest.raises(RuntimeError, match="simulated crash"):
        stabilize_video("-src.mov", "ref:1.mov", "./-r.mp4", raft=ZeroFlowRaft(fail_after=13), **kw)
    assert sorted(p.name for p in Path("-r.segments").glob("*.mp4")) == ["000000-000006.mp4", "000006-000012.mp4"]
    stabilize_video("-src.mov", "ref:1.mov", "./-r.mp4", raft=ZeroFlowRaft(), **kw)
    assert np.array_equal(_decode(Path("-r.mp4"), 20), expected)
    files = ["clip.mov", "full.mp4", "-src.mov", "ref:1.mov", "-o.mp4", "o:1.mp4", "-r.mp4"]
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(files)
    with pytest.raises(ValueError, match=f"^{re.escape('./-o.mp4 is one of the inputs, which it would replace')}$"):
        stabilize_video("-o.mp4", "ref:1.mov", "./-o.mp4", raft=ZeroFlowRaft(), **kw)
    Path("-w.segments").mkdir()
    shutil.copyfile(path, Path("-w.segments/000000-000006.mp4"))
    refused = "SRC -w.segments/000000-000006.mp4 is -w.segments/000000-000006.mp4, one of the files in -w.segments"
    with pytest.raises(ValueError, match=f"^{re.escape(refused)}, "):
        stabilize_video("-w.segments/000000-000006.mp4", "ref:1.mov", "-w.mp4", raft=ZeroFlowRaft(), **kw)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([*files, "-w.segments"])


def test_stabilize_video_joins_its_own_segments_when_outs_name_holds_hash_or_question_mark(
    tmp_path: Path, clip: tuple[Path, torch.Tensor], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check runs whose OUT's path holds ``#`` or ``?``: the frames of a run with an ordinary name, from its segments.

    Segments of other frames under the run's segment names lie in the working folder. With bare names in the join
    list, ffmpeg's concat demuxer would join them into OUT instead of the run's own (it reads the list's entries
    relative to the list's name taken as a URL, in which ``#`` and ``?`` begin a fragment and a query), and the run
    would delete its own. They stay as they are, and each run leaves only OUT behind.

    """
    path, noisy = clip
    monkeypatch.chdir(tmp_path)
    kw: dict[str, Any] = {
        "radius": 2,
        "sigma": 10.0,
        "segment": 6,
        "device": "cpu",
        "encoder": X265_MAIN10,
        "log": lambda m: None,
        "torch_threads": torch.get_num_threads(),  # keep this process's setting for the tests that follow
    }
    expected = _decode(stabilize_video("clip.mov", "clip.mov", "full.mp4", raft=ZeroFlowRaft(), **kw), 20)
    (tmp_path / "other").mkdir()
    with SegmentWriter(tmp_path / "other", 64, 48, "60000/1001", 20, 6, encoder=X265_MAIN10, log=lambda m: None) as w:
        for t in range(20):
            w.write(t, 1 - noisy[t])
    decoys: dict[str, bytes] = {}
    for p in sorted((tmp_path / "other").iterdir()):
        decoys[p.name] = p.read_bytes()
        p.rename(tmp_path / p.name)
    (tmp_path / "other").rmdir()
    (tmp_path / "x#y").mkdir()
    outs = ["a#b.mp4", "q?x.mp4", "it's#1.mp4", "o:1#2.mp4", tmp_path / "x#y" / "o.mp4"]
    for out in outs:
        assert stabilize_video("clip.mov", "clip.mov", out, raft=ZeroFlowRaft(), **kw) == Path(out)
        assert np.array_equal(_decode(Path(out), 20), expected)
    assert {name: (tmp_path / name).read_bytes() for name in decoys} == decoys
    files = ["clip.mov", "full.mp4", *decoys, "a#b.mp4", "q?x.mp4", "it's#1.mp4", "o:1#2.mp4", "x#y"]
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(files)
    assert [p.name for p in (tmp_path / "x#y").iterdir()] == ["o.mp4"]


def test_stabilize_video_refuses_an_out_whose_path_holds_a_line_break_and_hash_or_question_mark(
    tmp_path: Path, clip: tuple[Path, torch.Tensor], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that an OUT whose path holds a line break (LF or CR) and ``#`` or ``?`` is refused before anything is made.

    The join list, which ffmpeg reads line by line, cannot name such an OUT's segments. Without the check, a run whose
    OUT is ``v.mp4``, a line break and ``#.mp4``, beside a 5-frame video ``v.mp4``, would join ``file:v.mp4`` once for
    each of its four segments (the rest of each line being a comment) and end without an error; the other runs would
    fail at the join, after every frame is stabilized. The check comes first: where a file takes the name of an OUT's
    segments folder, the OUT is refused for its path. An OUT whose path holds only a line break, or only ``?``, gives
    the frames of an ordinary run.

    """
    path, noisy = clip
    monkeypatch.chdir(tmp_path)
    kw: dict[str, Any] = {
        "radius": 2,
        "sigma": 10.0,
        "segment": 6,
        "device": "cpu",
        "encoder": X265_MAIN10,
        "log": lambda m: None,
        "torch_threads": torch.get_num_threads(),  # keep this process's setting for the tests that follow
    }
    expected = _decode(stabilize_video("clip.mov", "clip.mov", "full.mp4", raft=ZeroFlowRaft(), **kw), 20)
    with SegmentWriter(tmp_path, 64, 48, "60000/1001", 5, 5, encoder=X265_MAIN10, log=lambda m: None) as w:
        for t in range(5):
            w.write(t, 1 - noisy[t])
    (tmp_path / "000000-000005.mp4").rename("v.mp4")
    for folder in ("lf\ndir", "h#dir"):
        Path(folder).mkdir()
    Path("a#b\nc.segments").write_text("a file that takes the segments folder's name\n")  # refused first for its path
    before = {p: p.read_bytes() if p.is_file() else None for p in tmp_path.rglob("*")}
    outs = ["v.mp4\n#.mp4", "a#b\nc.mp4", "q?x\ny.mp4", "a#b\rc.mp4", "a\nb#c.mp4", "lf\ndir/o#1.mp4", "h#dir/o\n1.mp4"]
    for out in outs:
        refused = f"OUT {out!r} has both a line break and '#' or '?' in its path, so the list that joins its segments"
        with pytest.raises(ValueError, match=f"^{re.escape(refused)} cannot name them: choose another OUT$"):
            stabilize_video("clip.mov", "clip.mov", out, raft=ZeroFlowRaft(), **kw)
        assert {p: p.read_bytes() if p.is_file() else None for p in tmp_path.rglob("*")} == before
    for out in ("n\nl.mp4", "q?l.mp4"):
        assert stabilize_video("clip.mov", "clip.mov", out, raft=ZeroFlowRaft(), **kw) == Path(out)
        assert np.array_equal(_decode(Path(out), 20), expected)
    files = ["clip.mov", "full.mp4", "v.mp4", "lf\ndir", "h#dir", "a#b\nc.segments", "n\nl.mp4", "q?l.mp4"]
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(files)


def test_stabilize_video_reads_a_src_named_file_colon_name_as_that_file(
    tmp_path: Path, clip: tuple[Path, torch.Tensor], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check a run whose SRC is a file literally named ``file:clip.mov``, beside ``clip.mov``: that file is stabilized.

    Its frames are other pictures than clip.mov's. Without ``./``, ffmpeg's file protocol would read clip.mov.

    """
    path, noisy = clip
    monkeypatch.chdir(tmp_path)
    kw: dict[str, Any] = {
        "radius": 2,
        "sigma": 10.0,
        "segment": 6,
        "device": "cpu",
        "encoder": X265_MAIN10,
        "log": lambda m: None,
        "torch_threads": torch.get_num_threads(),  # keep this process's setting for the tests that follow
    }
    write_prores(1 - noisy, Path("other.mov"), "60000/1001")
    shutil.copyfile("other.mov", "file:clip.mov")
    expected = _decode(stabilize_video("other.mov", path, "full.mp4", raft=ZeroFlowRaft(), **kw), 20)
    assert not np.array_equal(_decode(stabilize_video(path, path, "clip.mp4", raft=ZeroFlowRaft(), **kw), 20), expected)
    assert stabilize_video("file:clip.mov", "clip.mov", "o.mp4", raft=ZeroFlowRaft(), **kw) == Path("o.mp4")
    assert np.array_equal(_decode(Path("o.mp4"), 20), expected)


@pytest.mark.parametrize(
    ("folder", "entry"),
    [
        ("o.segments", "file '000000-000006.mp4'\n"),
        ("/abs/my clip:1.segments", "file '000000-000006.mp4'\n"),
        ("./-o.segments", "file '000000-000006.mp4'\n"),
        ("a#b.segments", "file 'file:a#b.segments/000000-000006.mp4'\n"),
        ("dir/q?x.segments", "file 'file:dir/q?x.segments/000000-000006.mp4'\n"),
        ("/abs/x#y/it's.segments", "file 'file:/abs/x#y/it'\\''s.segments/000000-000006.mp4'\n"),
    ],
)
def test_join_list_names_a_segment_by_its_bare_name_unless_the_lists_name_holds_hash_or_question_mark(
    folder: str, entry: str
) -> None:
    """Check the join list's line for a segment: its bare name, or ``file:PATH`` quoted for the list."""
    segment = Path(folder) / "000000-000006.mp4"
    assert stabilize_video_module._join_entry(segment, Path(folder) / "concat.txt") == entry


def test_a_run_with_other_settings_does_not_continue_an_interrupted_one(
    tmp_path: Path, clip: tuple[Path, torch.Tensor]
) -> None:
    """Check that segments made with other settings stop a rerun and stay, and that the same settings continue."""
    path, _ = clip
    messages: list[str] = []
    kw: dict[str, Any] = {
        "radius": 1,
        "segment": 4,
        "max_frames": 8,
        "device": "cpu",
        "encoder": X265_MAIN10,
        "log": messages.append,
        "torch_threads": torch.get_num_threads(),  # keep this process's setting for the tests that follow
    }
    out = tmp_path / "out.mp4"
    # a run that stopped before it finished a segment leaves nothing to mix, so a run with other settings may start
    with pytest.raises(RuntimeError, match="simulated crash"):
        stabilize_video(path, path, out, raft=ZeroFlowRaft(fail_after=1), flow_scale=0.75, **kw)
    with pytest.raises(RuntimeError, match="simulated crash"):
        stabilize_video(path, path, out, raft=ZeroFlowRaft(fail_after=6), **kw)
    seg_dir = tmp_path / "out.segments"
    segments = sorted(seg_dir.glob("*.mp4"))
    assert [p.name for p in segments] == ["000000-000004.mp4"]
    changes: list[tuple[dict[str, Any], str]] = [
        ({"flow_scale": 0.75}, "flow_scale 0.5 (now 0.75)"),
        ({"radius": 2}, "radius 1 (now 2)"),
        ({"sigma": 5.0}, "sigma 3.0 (now 5.0)"),
        ({"max_frames": 12}, "frames 8 (now 12)"),
        ({"encoder": video.NVENC_HEVC}, "encoder ["),
    ]
    for change, setting in changes:
        with pytest.raises(ValueError, match=re.escape(f"made with other settings: {setting}")):
            stabilize_video(path, path, out, raft=ZeroFlowRaft(), **{**kw, **change})
        assert sorted(seg_dir.glob("*.mp4")) == segments
    stabilize_video(path, path, out, raft=ZeroFlowRaft(), **kw)
    assert "  resuming at frame 4 (1 segments already done)" in messages
    assert count_frames(out) == 8


def test_a_run_does_not_continue_segments_of_another_frame_rate(
    tmp_path: Path, clip: tuple[Path, torch.Tensor]
) -> None:
    """Check segments of a version that read another rate for SRC: they stop a rerun, and where none is known do not."""
    path, _ = clip
    kw: dict[str, Any] = {
        "radius": 1,
        "segment": 4,
        "max_frames": 8,
        "device": "cpu",
        "encoder": X265_MAIN10,
        "torch_threads": torch.get_num_threads(),  # keep this process's setting for the tests that follow
    }
    out, settings = tmp_path / "out.mp4", tmp_path / "out.segments" / "settings.json"
    with pytest.raises(RuntimeError, match="simulated crash"):
        stabilize_video(path, path, out, raft=ZeroFlowRaft(fail_after=6), **kw)
    recorded = json.loads(settings.read_text())
    assert recorded["fps"] == "60000/1001"
    settings.write_text(json.dumps({**recorded, "fps": "120000/1001"}))
    with pytest.raises(ValueError, match=re.escape("other settings: fps '120000/1001' (now '60000/1001'). Run")):
        stabilize_video(path, path, out, raft=ZeroFlowRaft(), **kw)
    settings.write_text(json.dumps({k: v for k, v in recorded.items() if k != "fps"}))  # as 0.1.1 left them
    stabilize_video(path, path, out, raft=ZeroFlowRaft(), **kw)
    assert count_frames(out) == 8


def test_fingerprint_tells_files_by_their_size_and_their_two_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that a fingerprint is the size and a hash of the first and last mebibyte, and reads no more of a file.

    A change in the middle of a larger file is not seen: that is the price of reading as little of a large file as
    of a small one. A file of up to two mebibytes is hashed whole, and an input that is not a file has none.

    """
    mib = 1 << 20
    data = os.urandom(3 * mib)
    path = tmp_path / "input.bin"
    path.write_bytes(data)
    whole = {"size": 3 * mib, "sha256": hashlib.sha256(data[:mib] + data[-mib:]).hexdigest()}
    read: list[int] = []

    class Counted(io.FileIO):
        """A file that counts the bytes read from it."""

        def readinto(self, buffer: Buffer, /) -> int | None:
            """Read into ``buffer`` and count what was read."""
            got = super().readinto(buffer)
            read.append(got or 0)
            return got

        def readall(self) -> bytes:
            """Read the rest of the file and count it."""
            rest = super().readall()
            read.append(len(rest))
            return rest

    def counted_open(file: str | os.PathLike, mode: str) -> io.BufferedReader:
        """Open ``file`` for reading as ``open`` does, counting the bytes read from it."""
        assert mode == "rb"
        return io.BufferedReader(Counted(file))

    monkeypatch.setattr("comfyui_video_denoise.stabilize_video.open", counted_open, raising=False)
    assert _fingerprint(path) == whole
    assert sum(read) <= 2 * mib  # of 3 MiB
    monkeypatch.undo()
    seen = {0: True, mib - 1: True, mib: False, 2 * mib - 1: False, 2 * mib: True, 3 * mib - 1: True}
    for at, changes in seen.items():
        other = bytearray(data)
        other[at] ^= 0xFF
        path.write_bytes(other)
        assert (_fingerprint(path) != whole) == changes, at
    path.write_bytes(data[: mib + 3])  # the two reads do not overlap: every byte counts once
    assert _fingerprint(path) == {"size": mib + 3, "sha256": hashlib.sha256(data[: mib + 3]).hexdigest()}
    assert _fingerprint(f"file:{path}") is None  # as ffmpeg reads it, but not a file by that name


def _interrupted_run(src: str | Path, ref: str | Path, out: Path, messages: list[str]) -> tuple[Path, dict[str, Any]]:
    """Run 8 frames of ``src`` in segments of 4 and crash in the second; return the segments folder and the settings.

    Returns:
        The folder, which holds the first segment, and the keyword arguments for :func:`stabilize_video` (radius 1,
        segments of 4, 8 frames, progress messages into ``messages``) apart from ``raft``.

    """
    kw: dict[str, Any] = {
        "radius": 1,
        "segment": 4,
        "max_frames": 8,
        "device": "cpu",
        "encoder": X265_MAIN10,
        "log": messages.append,
        "torch_threads": torch.get_num_threads(),  # keep this process's setting for the tests that follow
    }
    with pytest.raises(RuntimeError, match="simulated crash"):
        stabilize_video(src, ref, out, raft=ZeroFlowRaft(fail_after=6), **kw)
    seg_dir = out.with_name(out.stem + ".segments")
    assert [p.name for p in seg_dir.glob("*.mp4")] == ["000000-000004.mp4"]
    return seg_dir, kw


def test_a_run_from_inputs_that_are_not_local_files_resumes_unchecked(
    tmp_path: Path, clip: tuple[Path, torch.Tensor]
) -> None:
    """Check that inputs given as ffmpeg reads them, not as files here, run and resume, with no fingerprint kept."""
    path, _ = clip
    out, messages = tmp_path / "out.mp4", []
    seg_dir, kw = _interrupted_run(f"file:{path}", f"file:{path}", out, messages)
    settings = json.loads((seg_dir / "settings.json").read_text())
    assert (settings["src"], settings["ref"]) == (None, None)
    stabilize_video(f"file:{path}", f"file:{path}", out, raft=ZeroFlowRaft(), **kw)
    assert count_frames(out) == 8
    assert any("resuming at frame 4" in m for m in messages)


def test_a_rerun_that_names_the_inputs_otherwise_keeps_their_fingerprints(
    tmp_path: Path, clip: tuple[Path, torch.Tensor]
) -> None:
    """Check that a rerun naming SRC and REF as ``file:`` continues, unchecked, and keeps their recorded fingerprints.

    A later rerun that names the local files again, after SRC was rewritten, is refused by name: without the
    fingerprint, it would have mixed segments made from two files.

    """
    path, noisy = clip
    src, ref, out = tmp_path / "src.mov", tmp_path / "ref.mov", tmp_path / "out.mp4"
    shutil.copy(path, src)
    shutil.copy(path, ref)
    messages: list[str] = []
    seg_dir, kw = _interrupted_run(src, ref, out, messages)
    recorded = json.loads((seg_dir / "settings.json").read_text())
    with pytest.raises(RuntimeError, match="simulated crash"):  # continues, then crashes at once
        stabilize_video(f"file:{src}", f"file:{ref}", out, raft=ZeroFlowRaft(fail_after=0), **kw)
    assert "  resuming at frame 4 (1 segments already done)" in messages
    assert json.loads((seg_dir / "settings.json").read_text()) == recorded
    write_prores(noisy.flip(0), src, "60000/1001")  # other pictures, of the same size and length
    with pytest.raises(ValueError, match=re.escape("other settings: SRC is not the file they were made from. Run")):
        stabilize_video(src, ref, out, raft=ZeroFlowRaft(), **kw)
    assert [p.name for p in seg_dir.glob("*.mp4")] == ["000000-000004.mp4"]


def test_a_rerun_from_local_files_after_one_that_named_them_otherwise_records_their_fingerprints(
    tmp_path: Path, clip: tuple[Path, torch.Tensor]
) -> None:
    """Check that a run from ``file:`` inputs continues from the local files, and is checked from then on."""
    path, noisy = clip
    src, out = tmp_path / "src.mov", tmp_path / "out.mp4"
    shutil.copy(path, src)
    messages: list[str] = []
    seg_dir, kw = _interrupted_run(f"file:{src}", f"file:{src}", out, messages)
    with pytest.raises(RuntimeError, match="simulated crash"):  # continues, then crashes at once
        stabilize_video(src, src, out, raft=ZeroFlowRaft(fail_after=0), **kw)
    assert "  resuming at frame 4 (1 segments already done)" in messages
    settings = json.loads((seg_dir / "settings.json").read_text())
    assert settings["src"] == settings["ref"] == _fingerprint(src)
    write_prores(noisy.flip(0), src, "60000/1001")
    refused = "SRC is not the file they were made from, REF is not the file they were made from"
    with pytest.raises(ValueError, match=re.escape(refused)):
        stabilize_video(src, src, out, raft=ZeroFlowRaft(), **kw)
    assert [p.name for p in seg_dir.glob("*.mp4")] == ["000000-000004.mp4"]


def test_stabilize_video_reads_its_inputs_before_it_writes_anything(
    tmp_path: Path, clip: tuple[Path, torch.Tensor], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that an input that cannot be read for its fingerprint stops the run before the segments folder is made."""
    path, _ = clip

    def unreadable(file: str | os.PathLike) -> NoReturn:
        """Fail as reading a file without permission to read it does."""
        raise PermissionError(errno.EACCES, "Permission denied", str(file))

    monkeypatch.setattr("comfyui_video_denoise.stabilize_video._fingerprint", unreadable)
    with pytest.raises(PermissionError):
        stabilize_video(
            path,
            path,
            tmp_path / "out.mp4",
            device="cpu",
            raft=ZeroFlowRaft(),
            encoder=X265_MAIN10,
            torch_threads=torch.get_num_threads(),  # keep this process's setting for the tests that follow
        )
    assert [p.name for p in tmp_path.iterdir()] == ["clip.mov"]


def test_a_run_with_another_src_or_ref_does_not_continue_an_interrupted_one(
    tmp_path: Path, clip: tuple[Path, torch.Tensor]
) -> None:
    """Check that a rewritten SRC or REF of the same size and length stops a rerun, by name, and that the segments stay.

    The message gives no hash. With the files as they were, the run continues.

    """
    path, noisy = clip
    src, ref, other, out = tmp_path / "src.mov", tmp_path / "ref.mov", tmp_path / "other.mov", tmp_path / "out.mp4"
    shutil.copy(path, src)
    shutil.copy(path, ref)
    write_prores(noisy.flip(0), other, "60000/1001")  # other pictures, of the same size and length
    messages: list[str] = []
    seg_dir, kw = _interrupted_run(src, ref, out, messages)
    for name, changed in (("SRC", src), ("REF", ref)):
        original = changed.read_bytes()
        shutil.copy(other, changed)
        with pytest.raises(ValueError, match="made with other settings") as refused:
            stabilize_video(src, ref, out, raft=ZeroFlowRaft(), **kw)
        assert str(refused.value) == (
            f"{seg_dir} holds segments made with other settings: {name} is not the file they were made from. Run "
            "with the same settings and files to continue, or delete the folder to start again"
        )
        assert [p.name for p in seg_dir.glob("*.mp4")] == ["000000-000004.mp4"]
        changed.write_bytes(original)
    stabilize_video(src, ref, out, raft=ZeroFlowRaft(), **kw)
    assert "  resuming at frame 4 (1 segments already done)" in messages
    assert count_frames(out) == 8


def test_moved_and_copied_inputs_continue_an_interrupted_run(tmp_path: Path, clip: tuple[Path, torch.Tensor]) -> None:
    """Check that SRC moved to another name and REF copied elsewhere, with a new modification time, still continue."""
    path, _ = clip
    src, ref, out = tmp_path / "src.mov", tmp_path / "ref.mov", tmp_path / "out.mp4"
    shutil.copy(path, src)
    shutil.copy(path, ref)
    messages: list[str] = []
    _, kw = _interrupted_run(src, ref, out, messages)
    (tmp_path / "elsewhere").mkdir()
    moved, copied = src.rename(tmp_path / "elsewhere" / "renamed.mov"), tmp_path / "elsewhere" / "copy.mov"
    shutil.copy(ref, copied)
    ref.unlink()
    later = path.stat().st_mtime + 3600
    os.utime(copied, (later, later))
    stabilize_video(moved, copied, out, raft=ZeroFlowRaft(), **kw)
    assert "  resuming at frame 4 (1 segments already done)" in messages
    assert count_frames(out) == 8


def test_an_interrupted_run_whose_settings_lack_the_input_fingerprints_continues_and_records_them(
    tmp_path: Path, clip: tuple[Path, torch.Tensor]
) -> None:
    """Check that a segments folder whose settings have no input fingerprints continues, and records them then."""
    path, _ = clip
    out = tmp_path / "out.mp4"
    messages: list[str] = []
    seg_dir, kw = _interrupted_run(path, path, out, messages)
    settings = seg_dir / "settings.json"
    recorded = json.loads(settings.read_text())
    assert set(recorded) == {"radius", "sigma", "flow_scale", "frames", "fps", "encoder", "src", "ref"}
    settings.write_text(json.dumps({k: v for k, v in recorded.items() if k not in ("src", "ref")}))  # without them
    with pytest.raises(RuntimeError, match="simulated crash"):  # continues, then crashes at once
        stabilize_video(path, path, out, raft=ZeroFlowRaft(fail_after=0), **kw)
    assert "  resuming at frame 4 (1 segments already done)" in messages
    assert json.loads(settings.read_text()) == recorded
    stabilize_video(path, path, out, raft=ZeroFlowRaft(), **kw)
    assert count_frames(out) == 8


def test_stabilize_video_refuses_a_src_and_ref_of_another_size_or_length(
    tmp_path: Path, clip: tuple[Path, torch.Tensor]
) -> None:
    """Check that SRC and REF must have the same frame size and length, and any frames, before anything is written."""
    path, noisy = clip
    shorter, narrower, empty = tmp_path / "shorter.mov", tmp_path / "narrower.mov", tmp_path / "empty.avi"
    source = ["-f", "lavfi", "-i", "testsrc2=size=64x48", "-frames:v", "0"]
    subprocess.run(["ffmpeg", "-v", "quiet", *source, "-c:v", "mjpeg", str(empty)], check=False)  # ffmpeg 8.1 warns
    write_prores(noisy[:19], shorter, "60000/1001")
    write_prores(noisy[:, :, :32], narrower, "60000/1001")
    raft = ZeroFlowRaft()
    cases = [
        (empty, path, "SRC has no frames that ffprobe can count"),
        (path, empty, "REF has no frames that ffprobe can count"),
        (path, shorter, "SRC 64x48 20 frames does not match REF 64x48 19 frames"),
        (shorter, path, "SRC 64x48 19 frames does not match REF 64x48 20 frames"),
        (path, narrower, "SRC 64x48 20 frames does not match REF 32x48 20 frames"),
    ]
    for src, ref, message in cases:
        with pytest.raises(ValueError, match=re.escape(message)):
            stabilize_video(
                src,
                ref,
                tmp_path / "out.mp4",
                device="cpu",
                raft=raft,
                encoder=X265_MAIN10,
                torch_threads=torch.get_num_threads(),  # keep this process's setting for the tests that follow
            )
    assert sorted(p.name for p in tmp_path.iterdir()) == ["clip.mov", "empty.avi", "narrower.mov", "shorter.mov"]
    assert raft.calls == 0


def test_stabilize_video_refuses_an_out_that_is_an_input_or_not_an_mp4(
    tmp_path: Path, clip: tuple[Path, torch.Tensor]
) -> None:
    """Check that an ``out`` that is SRC or REF, or does not end in .mp4, stops the run before anything is written.

    Without the check, an ``out`` that names SRC or REF, however either is spelled, would replace it at the end of the
    run, and one without an ending would fail at the final join, after every frame was stabilized. Other endings are
    refused too: .mp4 is the format the help and the README give.

    """
    path, _ = clip
    src, ref = tmp_path / "src.mp4", tmp_path / "ref.mp4"
    shutil.copy(path, src)
    shutil.copy(path, ref)
    raft = ZeroFlowRaft()
    kw: dict[str, Any] = {
        "device": "cpu",
        "raft": raft,
        "encoder": X265_MAIN10,
        "torch_threads": torch.get_num_threads(),  # keep this process's setting for the tests that follow
    }
    cases = [
        (src, ref, "is one of the inputs, which it would replace"),
        (src, f"{tmp_path}/./src.mp4", "is one of the inputs, which it would replace"),
        (f"file:{src}", src, "is one of the inputs, which it would replace"),  # SRC as ffmpeg opens it
        (src, tmp_path / "out.mov", "does not end in .mp4"),
        (src, tmp_path / "out", "does not end in .mp4"),
        (tmp_path / "missing.mp4", tmp_path / "out.mov", "does not end in .mp4"),  # out is checked before SRC is read
    ]
    for source, out, message in cases:
        with pytest.raises(ValueError, match=f"^{re.escape(f'{out} {message}')}$"):
            stabilize_video(source, ref, out, **kw)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["clip.mov", "ref.mp4", "src.mp4"]
    assert src.read_bytes() == ref.read_bytes() == path.read_bytes()
    assert raft.calls == 0


def test_stabilize_video_names_an_input_ffprobe_cannot_read(tmp_path: Path, clip: tuple[Path, torch.Tensor]) -> None:
    """Check that a SRC or REF that ffprobe cannot read raises ValueError naming it, before the segments are made."""
    path, _ = clip
    kw: dict[str, Any] = {
        "device": "cpu",
        "raft": ZeroFlowRaft(),
        "encoder": X265_MAIN10,
        "torch_threads": torch.get_num_threads(),  # keep this process's setting for the tests that follow
    }
    missing = tmp_path / "missing.mov"
    for src, ref in ((missing, path), (path, missing)):
        with pytest.raises(ValueError, match=f"^ffprobe cannot read {re.escape(str(missing))}: No such file"):
            stabilize_video(src, ref, tmp_path / "out.mp4", **kw)
    assert [p.name for p in tmp_path.iterdir()] == ["clip.mov"]


@pytest.mark.parametrize("flow_scale", [0.0, 1.5])
def test_stabilize_video_refuses_a_flow_scale_out_of_range_before_it_writes_anything(
    tmp_path: Path, clip: tuple[Path, torch.Tensor], flow_scale: float
) -> None:
    """Check that a ``flow_scale`` RAFT cannot run at stops the run before the segments folder is made."""
    path, _ = clip
    with pytest.raises(ValueError, match="flow_scale must be more than 0 and at most 1"):
        stabilize_video(
            path,
            path,
            tmp_path / "out.mp4",
            flow_scale=flow_scale,
            device="cpu",
            raft=ZeroFlowRaft(),
            encoder=X265_MAIN10,
            torch_threads=torch.get_num_threads(),  # keep this process's setting for the tests that follow
        )
    assert [p.name for p in tmp_path.iterdir()] == ["clip.mov"]


@pytest.mark.parametrize(
    ("setting", "message"),
    [
        ({"radius": 0}, "radius must be an integer of at least 1, got 0"),
        ({"radius": -2}, "radius must be an integer of at least 1, got -2"),
        ({"radius": 2.5}, "radius must be an integer of at least 1, got 2.5"),
        ({"sigma": 0.0}, "sigma must be a finite number above 0, got 0.0"),
        ({"sigma": -3.0}, "sigma must be a finite number above 0, got -3.0"),
        ({"sigma": float("nan")}, "sigma must be a finite number above 0, got nan"),
        ({"sigma": float("inf")}, "sigma must be a finite number above 0, got inf"),
        ({"sigma": "3"}, "sigma must be a finite number above 0, got '3'"),
        (  # 2*sigma*sigma is below the smallest normal single-precision number
            {"sigma": 7.66e-20},
            "sigma 7.66e-20 is too small: below about 7.7e-20, 2*sigma*sigma underflows in single precision and the "
            "weights can come out NaN, which makes the frames black",
        ),
        ({"segment": 0}, "segment must be an integer of at least 1, got 0"),
        ({"max_frames": -1}, "max_frames must be an integer of at least 0, got -1"),
        ({"torch_threads": 0}, "torch_threads must be an integer of at least 1, got 0"),
    ],
)
def test_stabilize_video_refuses_settings_that_cannot_work_before_it_writes_anything(
    tmp_path: Path, clip: tuple[Path, torch.Tensor], setting: dict[str, Any], message: str
) -> None:
    """Check that a setting no run could work with stops the run, by name, before a frame is read or a folder made."""
    path, _ = clip
    raft = ZeroFlowRaft()
    kw: dict[str, Any] = {
        "device": "cpu",
        "encoder": X265_MAIN10,
        "torch_threads": torch.get_num_threads(),  # keep this process's setting for the tests that follow
        **setting,
    }
    with pytest.raises(ValueError, match=re.escape(message)):
        stabilize_video(path, path, tmp_path / "out.mp4", raft=raft, **kw)
    assert [p.name for p in tmp_path.iterdir()] == ["clip.mov"]
    assert raft.calls == 0


def test_stabilize_video_takes_the_least_sigma_single_precision_can_square(
    tmp_path: Path, clip: tuple[Path, torch.Tensor]
) -> None:
    """Check that the least sigma, about 7.7e-20, is taken and makes frames that are not black.

    With so small a sigma, only neighbours that match exactly count, and the frames of this noisy clip match none.

    """
    path, noisy = clip
    out = tmp_path / "out.mp4"
    kw: dict[str, Any] = {"radius": 1, "max_frames": 3, "device": "cpu", "encoder": X265_MAIN10, "log": print}
    least = math.sqrt(2.0**-127)  # 2*sigma*sigma is then 2**-126, the smallest normal single-precision number
    stabilize_video(path, path, out, sigma=least, raft=ZeroFlowRaft(), torch_threads=torch.get_num_threads(), **kw)
    frames = read_frames(out, 0, 3, 64, 48)  # fails unless the output has these 3 frames
    assert (frames - noisy[:3]).abs().mean() < 0.1  # each frame itself, as encoded; black ones would be 0.5 off


def test_stabilize_video_sets_the_torch_threads(
    tmp_path: Path, clip: tuple[Path, torch.Tensor], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that torch gets four CPU threads unless the caller asks for another number."""
    threads: list[int] = []
    monkeypatch.setattr(torch, "set_num_threads", threads.append)  # record the calls, keep this process's setting
    path, _ = clip
    kw: dict[str, Any] = {"radius": 1, "max_frames": 4, "device": "cpu", "encoder": X265_MAIN10, "log": print}
    stabilize_video(path, path, tmp_path / "default.mp4", raft=ZeroFlowRaft(), **kw)
    stabilize_video(path, path, tmp_path / "two.mp4", raft=ZeroFlowRaft(), torch_threads=2, **kw)
    assert threads == [4, 2]
    assert count_frames(tmp_path / "two.mp4") == 4


def test_stabilize_video_takes_numpy_numbers_and_records_them_as_python_numbers(
    tmp_path: Path, clip: tuple[Path, torch.Tensor]
) -> None:
    """Check runs given NumPy numbers: they record what Python's numbers give, and resume each other's segments.

    A run given Python's numbers and one given NumPy's equal numbers are each stopped after their first segment, so
    that their segments folder and settings stay, and each is then resumed with the other kind of numbers, which
    compares the recorded settings with its own. Python ints as ``sigma`` and ``flow_scale`` are recorded as ints.
    Without the conversion, writing the settings would raise TypeError (JSON writes no NumPy integer or float32) and
    leave an empty segments folder behind.

    """
    path, _ = clip
    messages: list[str] = []
    kw: dict[str, Any] = {
        "segment": 2,
        "device": "cpu",
        "encoder": X265_MAIN10,
        "log": messages.append,
        "torch_threads": torch.get_num_threads(),  # keep this process's setting for the tests that follow
    }
    given: dict[str, dict[str, Any]] = {
        "python": {"radius": 1, "sigma": 3.0, "flow_scale": 0.5, "max_frames": 4},
        "numpy": {
            "radius": np.int64(1),
            "sigma": np.float32(3),
            "flow_scale": np.float32(0.5),
            "max_frames": np.int64(4),
        },
    }
    recorded = {}
    for first, then in [("python", "numpy"), ("numpy", "python")]:
        out = tmp_path / f"{first}.mp4"
        with pytest.raises(RuntimeError, match="simulated crash"):
            stabilize_video(path, path, out, raft=ZeroFlowRaft(fail_after=2), **given[first], **kw)
        seg_dir = tmp_path / f"{first}.segments"
        assert sorted(p.name for p in seg_dir.iterdir()) == ["000000-000002.mp4", "settings.json"]
        recorded[first] = (seg_dir / "settings.json").read_text()
        messages.clear()
        stabilize_video(path, path, out, raft=ZeroFlowRaft(), **given[then], **kw)
        assert "  resuming at frame 2 (1 segments already done)" in messages
        assert count_frames(out) == 4
    assert recorded["numpy"] == recorded["python"]
    numbers = json.loads(recorded["numpy"])
    assert [numbers[k] for k in ("radius", "sigma", "flow_scale", "frames")] == [1, 3.0, 0.5, 4]
    ints: dict[str, Any] = {"radius": 1, "sigma": 3, "flow_scale": 1, "max_frames": 4}  # not to be written 3.0, 1.0
    with pytest.raises(RuntimeError, match="simulated crash"):
        stabilize_video(path, path, tmp_path / "ints.mp4", raft=ZeroFlowRaft(fail_after=0), **ints, **kw)
    text = (tmp_path / "ints.segments" / "settings.json").read_text()
    assert text.startswith('{"radius": 1, "sigma": 3, "flow_scale": 1, "frames": 4, ')


def test_stabilize_video_runs_raft_at_the_flow_scale(tmp_path: Path) -> None:
    """Check that RAFT gets the reference at the size ``flow_scale`` asks for, not at the default half size."""
    _, noisy = noisy_static(n=2, h=256, w=320)  # 192x240 at 0.75: no padding to RAFT's 128-pixel minimum
    path = tmp_path / "clip.mov"
    write_prores(noisy, path, "60000/1001")
    raft = ZeroFlowRaft()
    sizes: list[tuple[int, ...]] = []

    def recording_raft(a: torch.Tensor, b: torch.Tensor, num_flow_updates: int = 12) -> list[torch.Tensor]:
        """Record the size of the images, then answer like the zero-motion stand-in."""
        sizes.append(tuple(a.shape[-2:]))
        return raft(a, b, num_flow_updates)

    stabilize_video(
        path,
        path,
        tmp_path / "out.mp4",
        radius=1,
        flow_scale=0.75,
        device="cpu",
        raft=recording_raft,
        encoder=X265_MAIN10,
        torch_threads=torch.get_num_threads(),  # keep this process's setting for the tests that follow
    )
    assert set(sizes) == {(192, 240)}  # the default, 0.5, would give 128x160


def test_stabilize_video_averages_src_with_weights_from_ref_and_keeps_refs_audio(tmp_path: Path) -> None:
    """Check that SRC is averaged with weights read from REF at the given sigma, and that REF's audio is copied.

    The joined output is tagged Rec.709 per frame and in the container.

    """
    n, h, w = 6, 64, 80  # not square, and no side of 48 (libx265 aborts on 48-pixel-wide frames)
    levels = torch.tensor([0.20, 0.35, 0.30, 0.55, 0.40, 0.60])
    src, ref_video, ref = tmp_path / "src.mov", tmp_path / "ref_video.mov", tmp_path / "ref.mov"
    write_prores(levels.view(n, 1, 1, 1).repeat(1, h, w, 3), src, "60000/1001")  # a flickering restored version
    # REF brightens by 6 levels a frame: a neighbour's weight exp(-6^2 / 2 sigma^2) is 0.98 at sigma 30, 0.14 at 3
    steps = 0.5 + torch.arange(n) * 6 / 255
    write_prores(steps.view(n, 1, 1, 1).repeat(1, h, w, 3), ref_video, "60000/1001")
    with_tone(ref_video, ref, "aac")  # REF's sound track, in a codec the output's MP4 can take as it is
    out = stabilize_video(
        str(src),
        str(ref),
        str(tmp_path / "out.mp4"),
        radius=1,
        sigma=30.0,
        device="cpu",
        raft=ZeroFlowRaft(),
        torch_threads=torch.get_num_threads(),  # keep this process's setting for the tests that follow
        encoder=X265_MAIN10,
    )
    info = probe(out)
    assert (info.width, info.height, info.frames, info.fps) == (w, h, n, "60000/1001")
    # each frame is about the mean of SRC's frames t-1..t+1: weights of 0.98 instead of 1 and the codecs move it by
    # about 0.002, while the default sigma of 3 (weights of 0.14) would move it by up to 0.09
    got = read_frames(out, 0, n, w, h).mean(dim=(1, 2, 3))
    expected = torch.stack([levels[max(0, t - 1) : t + 2].mean() for t in range(n)])
    assert torch.allclose(got, expected, atol=0.01)
    assert ffprobe_streams(out, "codec_name") == [{"codec_name": "hevc"}, {"codec_name": "aac"}]  # REF's audio, copied
    assert frame_tags(out) == REC709_FRAME
    assert colr_tags(out) == REC709


def test_decode_luma_from_an_offset_returns_consecutive_frames(tmp_path: Path, clip: tuple[Path, torch.Tensor]) -> None:
    """Check that a luma decode from a later frame returns consecutive frames, not repeats of the first."""
    path, _ = clip
    out = tmp_path / "y.npy"
    decode_luma(path, out, 64, 48, 5, 4)
    y = np.load(out)
    assert y.shape == (4, 48, 64)
    decode_luma(path, tmp_path / "all.npy", 64, 48, 0, 20)
    assert np.array_equal(y, np.load(tmp_path / "all.npy")[5:9])  # frames 5..8, not copies of frame 5


def test_decode_luma_of_a_video_of_odd_width_caches_every_frame(tmp_path: Path) -> None:
    """Check each frame's luma of a 65-pixel-wide video against one decode of the whole file, from frame 0 and 2.

    A yuv422p10le frame of an odd width is longer than four bytes a pixel: its chroma planes are half the width,
    rounded up.

    """
    w, h, n = 65, 16, 6
    pictures = np.random.default_rng(0).integers(0, 256, (n, h, w, 3), np.uint8)  # a new picture every frame
    path = tmp_path / "odd.nut"
    raw = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "25", "-i", "-"]
    subprocess.run(["ffmpeg", "-v", "error", *raw, "-c:v", "rawvideo", str(path)], input=pictures.tobytes(), check=True)
    rec709 = ["-vf", "scale=out_color_matrix=bt709:out_range=tv", "-f", "rawvideo", "-pix_fmt", "yuv422p10le"]
    decode = ["ffmpeg", "-v", "error", "-i", str(path), *rec709, "-"]
    whole = subprocess.run(decode, capture_output=True, check=True).stdout
    assert len(whole) == n * (w + 2 * 33) * h * 2  # a luma plane and two 33-pixel-wide chroma planes a frame
    luma = np.frombuffer(whole, np.uint16).reshape(n, -1)[:, : w * h].reshape(n, h, w)
    decode_luma(path, tmp_path / "y.npy", w, h, 0, n)
    np.testing.assert_array_equal(np.load(tmp_path / "y.npy"), luma)
    decode_luma(path, tmp_path / "later.npy", w, h, 2, 3)
    np.testing.assert_array_equal(np.load(tmp_path / "later.npy"), luma[2:5])


def test_decode_luma_caches_10_bit_luma_and_refuses_a_short_window(
    tmp_path: Path, clip: tuple[Path, torch.Tensor]
) -> None:
    """Check the cached luma of black, mid grey and white, and that a window past the end leaves no file behind."""
    greys = tmp_path / "greys.mov"
    write_prores(torch.tensor([0.0, 0.5, 1.0]).view(3, 1, 1, 1).repeat(1, 48, 64, 3), greys, "25/1")
    decode_luma(greys, tmp_path / "y.npy", 64, 48, 0, 3)
    y = np.load(tmp_path / "y.npy")
    assert y.dtype == np.uint16
    # 10-bit video range is 64 + 876 * level; ffmpeg writes 64, 504 and 943, within 0.01 of the range (9 codes)
    assert np.allclose(y.reshape(3, -1).mean(1), [64, 502, 940], atol=9)
    path, _ = clip
    cache = tmp_path / "cache"
    with pytest.raises(RuntimeError, match="decoded 2 frames from 18, expected 4"):
        decode_luma(path, cache / "y.npy", 64, 48, 18, 4)
    assert list(cache.glob("*")) == []  # neither a short cache nor its temporary file


def test_decode_luma_reuses_a_newer_cache_and_redoes_a_stale_one(
    tmp_path: Path, clip: tuple[Path, torch.Tensor]
) -> None:
    """Check that a cache newer than the video is used as it is and that one older than the video is decoded again."""
    path, _ = clip
    out = tmp_path / "y.npy"
    decode_luma(path, out, 64, 48, 0, 4)
    luma = np.load(out)
    video_time = path.stat().st_mtime
    np.save(out, np.zeros_like(luma))
    os.utime(out, (video_time + 60, video_time + 60))  # written after the video: trusted as it is
    decode_luma(path, out, 64, 48, 0, 4)
    assert not np.load(out).any()
    os.utime(out, (video_time - 60, video_time - 60))  # the video changed after the cache was written
    decode_luma(path, out, 64, 48, 0, 4)
    assert np.array_equal(np.load(out), luma)


@pytest.mark.parametrize(
    "stored", ["transposed", "float32", "cut short", "no array", "empty", "broken header", "negative shape"]
)
def test_decode_luma_redoes_a_newer_cache_that_does_not_hold_the_window(
    tmp_path: Path, clip: tuple[Path, torch.Tensor], stored: str
) -> None:
    """Check that a cache newer than the video is decoded again unless it holds an array of the window's shape and type.

    The file holds the window's frames with width and height swapped, their luma as float32, a cache cut short after
    its first frames, something that is no array, nothing, NumPy's mark followed by a header that is no dict, or a
    cache whose header gives a negative frame count. NumPy raises errors of several types for these (ValueError,
    EOFError, tokenize.TokenError, OverflowError). Without the check, the file would be used as it is, and the measuring
    processes would fail on it or measure it.

    """
    path, _ = clip
    decode_luma(path, tmp_path / "fresh.npy", 64, 48, 0, 4)
    fresh = np.load(tmp_path / "fresh.npy")
    out = tmp_path / "y.npy"
    if stored == "transposed":
        np.save(out, fresh.transpose(0, 2, 1))  # (n, width, height)
    elif stored == "float32":
        np.save(out, fresh.astype(np.float32))
    elif stored == "cut short":
        np.save(out, fresh)
        out.write_bytes(out.read_bytes()[: 128 + 2 * 64 * 48])  # the header and the first frame
    elif stored == "no array":
        out.write_bytes(b"not an array")
    elif stored == "empty":
        out.write_bytes(b"")
    elif stored == "broken header":  # the mark and version 1.0, then a 118-byte header that NumPy cannot parse
        out.write_bytes(b"\x93NUMPY\x01\x00" + (118).to_bytes(2, "little") + b"(((((" + b" " * 112 + b"\n")
    else:
        np.save(out, fresh)
        whole = out.read_bytes()
        damaged = whole.replace(b"'shape': (4, 48, 64), }", b"'shape': (-4, 48, 64),}", 1)  # of the same length
        assert damaged != whole
        out.write_bytes(damaged)
    later = path.stat().st_mtime + 60
    os.utime(out, (later, later))  # written after the video
    decode_luma(path, out, 64, 48, 0, 4)
    cached = np.load(out)
    assert cached.dtype == np.uint16
    np.testing.assert_array_equal(cached, fresh)


def test_decode_luma_writes_a_bare_file_name_into_the_current_folder(
    tmp_path: Path, clip: tuple[Path, torch.Tensor], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that a cache path without a folder part (as ``--cache .`` gives) is written in the current folder."""
    path, _ = clip
    decode_luma(path, tmp_path / "in_folder.npy", 64, 48, 0, 4)
    monkeypatch.chdir(tmp_path)
    decode_luma(path, "y.npy", 64, 48, 0, 4)
    assert np.array_equal(np.load(tmp_path / "y.npy"), np.load(tmp_path / "in_folder.npy"))


def test_decode_luma_of_one_cache_twice_at_the_same_time(
    tmp_path: Path, clip: tuple[Path, torch.Tensor], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that two decodes of one cache at once both succeed and leave the whole cache and no temporary file."""
    path, _ = clip
    decode_luma(path, tmp_path / "alone.npy", 64, 48, 0, 20)
    out = tmp_path / "cache" / "y.npy"
    popen = subprocess.Popen
    second: list[bool] = []

    def start_second_decode_first(*args: Any, **kwargs: Any) -> subprocess.Popen[Any]:
        """Start ffmpeg; the first time, run a whole second decode of the cache before it."""
        if not second:
            second.append(True)
            decode_luma(path, out, 64, 48, 0, 20)
        return popen(*args, **kwargs)

    # the first decode has begun writing when its decoder starts; the second runs from start to end in between
    monkeypatch.setattr(subprocess, "Popen", start_second_decode_first)
    decode_luma(path, out, 64, 48, 0, 20)
    assert second
    assert np.array_equal(np.load(out), np.load(tmp_path / "alone.npy"))
    assert [p.name for p in out.parent.iterdir()] == ["y.npy"]


def test_decode_luma_does_not_cache_output_from_a_failed_decoder(
    tmp_path: Path, clip: tuple[Path, torch.Tensor], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refuse a decoder failure even if the pipe delivered enough bytes for the requested frames."""
    path, _ = clip
    wait = subprocess.Popen.wait

    def fail_after_output(process: subprocess.Popen[bytes], timeout: float | None = None) -> int:
        """Wait for the real decoder, then report failure."""
        wait(process, timeout=timeout)
        return 1

    monkeypatch.setattr(subprocess.Popen, "wait", fail_after_output)
    with pytest.raises(RuntimeError, match="ffmpeg failed decoding luma"):
        decode_luma(path, tmp_path / "cache" / "y.npy", 64, 48, 0, 4)
    assert list((tmp_path / "cache").iterdir()) == []


def test_readers_take_a_window_before_damaged_frames(tmp_path: Path) -> None:
    """Check that frames damaged after the window do not refuse it, as in a copy that broke off.

    ffmpeg decodes on past the window until it has written the last frame. Where most of what it tried is damaged,
    ffmpeg 5.1 and 8.1 on exit with status 69 although every requested frame arrived; 6.1 and 7.1 do not.

    """
    good, bad = tmp_path / "good.mov", tmp_path / "bad.mov"
    source = ["-f", "lavfi", "-i", "testsrc2=size=128x96:rate=25:duration=4"]
    subprocess.run(["ffmpeg", "-v", "error", *source, "-c:v", "png", str(good)], check=True)
    entries = ["-select_streams", "v:0", "-show_entries", "packet=pos,size", "-of", "json"]
    listed = subprocess.run(["ffprobe", "-v", "error", *entries, str(good)], capture_output=True, check=True).stdout
    data = bytearray(good.read_bytes())
    for packet in json.loads(listed)["packets"][6:]:
        start, size = int(packet["pos"]), int(packet["size"])
        data[start : start + size] = bytes(size)
    bad.write_bytes(data)
    for clip in (good, bad):
        decode_luma(clip, clip.with_suffix(".npy"), 128, 96, 0, 6)
    assert np.array_equal(np.load(bad.with_suffix(".npy")), np.load(good.with_suffix(".npy")))
    assert torch.equal(read_frames(bad, 0, 6, 128, 96), read_frames(good, 0, 6, 128, 96))
    assert np.array_equal(read_rgb8(bad, range(6), 128, 96), read_rgb8(good, range(6), 128, 96))


@pytest.mark.parametrize("first", [0, 2])
@pytest.mark.parametrize(("pixels", "levels"), [("yuvj420p", "pc"), ("yuv420p", "tv")])
def test_decode_luma_gives_full_range_video_in_the_levels_of_limited_range_video(
    tmp_path: Path, pixels: str, levels: str, first: int
) -> None:
    """Check black and white of both kinds: 64 and 940 in ten bits, not the 0 and 1020 that full-range video stores."""
    clip, cache = tmp_path / "clip.mp4", tmp_path / "luma.npy"
    halves = "color=black:size=128x96:rate=25:duration=0.2,drawbox=x=64:w=64:h=96:t=fill:color=white"
    convert = ["-vf", f"scale=out_range={levels},format={pixels}", "-color_range", levels]
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", halves, *convert, "-c:v", "libx264", "-qp", "0", str(clip)],
        check=True,
    )
    decode_luma(clip, cache, 128, 96, first, 3)
    luma = np.load(cache)
    assert int(luma[:, :, :60].max()) == 64
    assert int(luma[:, :, 68:].min()) == pytest.approx(940, abs=4)  # to one 8-bit level


# red, green, blue, skin, leaves and grey
_COLOURS = ["0xC82828", "0x28C828", "0x2828C8", "0xC89678", "0x507832", "0x808080"]
_BT601 = ["-colorspace", "smpte170m", "-color_primaries", "smpte170m", "-color_trc", "smpte170m"]
_BT2020 = ["-colorspace", "bt2020nc", "-color_primaries", "bt2020", "-color_trc", "bt709"]


@pytest.mark.parametrize(
    ("matrix", "levels", "pixels", "encode"),
    [
        ("bt709", "tv", "yuv420p", ["-c:v", "libx264", "-qp", "0", *BT709_TAGS]),
        ("bt709", "tv", "yuv420p", ["-c:v", "libx264", "-qp", "0"]),
        ("bt709", "tv", "gbrp", ["-c:v", "ffv1"]),
        ("bt601", "tv", "yuv420p", ["-c:v", "libx264", "-qp", "0", *_BT601]),
        ("bt601", "pc", "yuvj420p", ["-c:v", "libx264", "-qp", "0", *_BT601, "-color_range", "pc"]),
        ("bt601", "pc", "yuvj422p", ["-c:v", "mjpeg", "-q:v", "1"]),
        ("bt2020", "tv", "yuv422p10le", ["-c:v", "ffv1", *_BT2020]),
    ],
    ids=["rec709", "untagged", "rgb", "bt601", "phone", "mjpeg", "bt2020"],
)
def test_decode_luma_gives_the_rec709_luma_of_any_video(
    tmp_path: Path, matrix: str, levels: str, pixels: str, encode: list[str]
) -> None:
    """Check six colours stored in seven ways against their Rec.709 luma in limited range.

    Taken as they are stored, those of BT.601 video would be up to 18 of 255 levels off, and as RGB as well.

    """
    clip, cache = tmp_path / "clip.mkv", tmp_path / "luma.npy"
    inputs = [arg for c in _COLOURS for arg in ("-f", "lavfi", "-i", f"color=c={c}:s=32x64:r=10:d=0.4,format=gbrp")]
    tags = "" if "-colorspace" in encode or pixels == "gbrp" else ",setparams=colorspace=unknown"
    graph = f"hstack=6,scale=out_color_matrix={matrix}:out_range={levels}:flags=accurate_rnd,format={pixels}{tags}"
    convert = ["-filter_complex", "".join(f"[{i}]" for i in range(6)) + graph]
    subprocess.run(["ffmpeg", "-v", "error", *inputs, *convert, *encode, str(clip)], check=True)
    decode_luma(clip, cache, 192, 64, 1, 2)
    measured = [float(np.load(cache)[:, 8:-8, 32 * i + 8 : 32 * i + 24].mean()) for i in range(6)]
    rgb = np.array([[int(c[i : i + 2], 16) for i in (2, 4, 6)] for c in _COLOURS]) / 255
    assert measured == pytest.approx(64 + 876 * rgb @ [0.2126, 0.7152, 0.0722], abs=8)  # to two 8-bit levels


@pytest.mark.parametrize("pixels", ["yuv422p10le", "yuv420p"])
@pytest.mark.parametrize("matrix", [8, 10, 14], ids=["ycgco", "bt2020c", "ictcp"])
def test_decode_luma_keeps_the_luma_of_a_matrix_that_ffmpeg_cannot_convert(
    tmp_path: Path, matrix: int, pixels: str
) -> None:
    """Check video whose tag names a matrix that ffmpeg refuses from 7.1 on: it measures by the luma it stores."""
    luma = []
    for tag in (1, matrix):
        clip, cache = tmp_path / f"{tag}.mp4", tmp_path / f"{tag}.npy"
        source = ["-f", "lavfi", "-i", "testsrc2=size=128x96:rate=25:duration=0.4", "-pix_fmt", pixels]
        encode = ["-c:v", "libx264", "-bsf:v", f"h264_metadata=matrix_coefficients={tag}"]
        subprocess.run(["ffmpeg", "-v", "error", *source, *encode, str(clip)], check=True)
        decode_luma(clip, cache, 128, 96, 2, 5)
        luma.append(np.load(cache))
    assert np.array_equal(*luma)


def test_decode_luma_goes_by_the_tag_of_each_frame_where_recordings_were_joined(tmp_path: Path) -> None:
    """Check a transport stream that begins as Rec.709 video and goes on as BT.601: both parts are the same picture."""
    joined, cache = tmp_path / "joined.ts", tmp_path / "luma.npy"
    source = ["-f", "lavfi", "-i", "color=c=0xC82828:s=128x96:r=25:d=0.8,format=gbrp"]
    for matrix, tags in (("bt709", BT709_TAGS), ("bt601", _BT601)):
        convert = ["-vf", f"scale=out_color_matrix={matrix}:out_range=tv,format=yuv420p"]
        part = tmp_path / f"{matrix}.ts"
        subprocess.run(["ffmpeg", "-v", "error", *source, *convert, "-c:v", "libx264", *tags, str(part)], check=True)
        with joined.open("ab") as whole:
            whole.write(part.read_bytes())
    decode_luma(joined, cache, 128, 96, 0, 40)
    parts = np.load(cache).reshape(2, 20, -1).mean(axis=(1, 2))
    assert parts[1] == pytest.approx(parts[0], abs=8)  # to two 8-bit levels, of the 14 that the matrices differ by


def test_decode_luma_decodes_one_packet_for_the_tag_of_an_ordinary_video(
    tmp_path: Path, clip: tuple[Path, torch.Tensor], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that the matrix is read from the first packet, as decoding more of a large video takes long."""
    asked: list[str] = []
    run = subprocess.run

    def recorded(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[Any]:
        """Run the command, and record which packets ffprobe is to read."""
        asked.extend(b for a, b in itertools.pairwise(args) if a == "-read_intervals")
        return run(args, **kwargs)

    monkeypatch.setattr(subprocess, "run", recorded)
    decode_luma(clip[0], tmp_path / "luma.npy", 64, 48, 0, 4)
    assert asked == ["%+#1"]


def test_decode_luma_converts_a_recording_whose_first_keyframe_is_late(tmp_path: Path) -> None:
    """Check that BT.601 video is converted by the tag of its first frame, however many packets come before that."""
    whole, late = tmp_path / "whole.ts", tmp_path / "late.ts"
    source = ["-f", "lavfi", "-i", "testsrc2=size=128x96:rate=25:duration=5", "-pix_fmt", "yuv420p"]
    encode = ["-c:v", "libx264", "-g", "100", "-sc_threshold", "0", *_BT601]
    subprocess.run(["ffmpeg", "-v", "error", *source, *encode, str(whole)], check=True)
    data = whole.read_bytes()
    late.write_bytes(data[188 * (len(data) // 188 // 10) :])  # without the first keyframe, so it begins at frame 100
    assert probe(late).frames == 25
    decode_luma(whole, tmp_path / "whole.npy", 128, 96, 100, 3)
    decode_luma(late, tmp_path / "late.npy", 128, 96, 0, 3)
    assert np.array_equal(np.load(tmp_path / "late.npy"), np.load(tmp_path / "whole.npy"))


def test_decode_luma_reads_prores_whose_header_names_no_matrix(tmp_path: Path) -> None:
    """Check that ProRes with 0 for the colours in its frame headers measures like the original.

    ffmpeg takes the 0 for the matrix of RGB, and refuses to convert such video from version 8.1 on.

    """
    clip, odd = tmp_path / "clip.mov", tmp_path / "odd.mov"
    write_prores(torch.rand(3, 64, 96, 3, generator=torch.Generator().manual_seed(0)), clip, "25/1")
    data = bytearray(clip.read_bytes())
    for frame in re.finditer(b"icpf", clip.read_bytes()):
        data[frame.start() + 18 : frame.start() + 21] = bytes(3)  # the primaries, the transfer and the matrix
    odd.write_bytes(data)
    for path in (clip, odd):
        decode_luma(path, path.with_suffix(".npy"), 96, 64, 0, 3)
    assert np.array_equal(np.load(odd.with_suffix(".npy")), np.load(clip.with_suffix(".npy")))


def test_decode_luma_decodes_a_video_again_that_changed_during_the_decode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that a cache is as old as the start of its decode, so a file moved over the video meanwhile is seen.

    The other file has the same size and modification time, so only its change time tells it from the video.

    """
    clip, other, out = tmp_path / "clip.avi", tmp_path / "other.avi", tmp_path / "luma.npy"
    for path, colour in ((clip, "black"), (other, "white")):
        source = ["-f", "lavfi", "-i", f"color=c={colour}:s=128x96:r=25", "-frames:v", "4"]
        subprocess.run(["ffmpeg", "-v", "error", *source, "-c:v", "rawvideo", str(path)], check=True)
    shutil.copystat(clip, other)
    assert clip.stat().st_size == other.stat().st_size
    wait = subprocess.Popen.wait

    def replaced_meanwhile(process: subprocess.Popen[bytes], timeout: float | None = None) -> int:
        """Move the other file over the video once ffmpeg has delivered its frames, then wait for ffmpeg."""
        if isinstance(process.args, list) and process.args[0] == "ffmpeg":
            other.replace(clip)
        return wait(process, timeout=timeout)

    with monkeypatch.context() as m:
        m.setattr(subprocess.Popen, "wait", replaced_meanwhile)
        decode_luma(clip, out, 128, 96, 0, 4)
    assert np.load(out).max() < 100  # the black video, which is gone
    decode_luma(clip, out, 128, 96, 0, 4)
    assert np.load(out).min() > 900


def test_decode_luma_that_fails_leaves_no_temporary_file(
    tmp_path: Path, clip: tuple[Path, torch.Tensor], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that a decode whose ffmpeg cannot start removes its temporary file."""
    path, _ = clip

    def no_ffmpeg(*args: Any, **kwargs: Any) -> subprocess.Popen[Any]:
        """Fail as Popen does when ffmpeg is not installed."""
        raise FileNotFoundError("ffmpeg")

    monkeypatch.setattr(subprocess, "Popen", no_ffmpeg)
    with pytest.raises(FileNotFoundError):
        decode_luma(path, tmp_path / "cache" / "y.npy", 64, 48, 0, 4)
    assert list((tmp_path / "cache").iterdir()) == []


def test_decode_luma_removes_the_temporary_files_of_decodes_whose_process_is_gone(
    tmp_path: Path, clip: tuple[Path, torch.Tensor]
) -> None:
    """Check that a decode deletes the temporary files a killed decode of its cache left, and keeps the others."""
    path, _ = clip
    cache = tmp_path / "cache"
    cache.mkdir()
    gone = 4_194_304  # Linux's PID_MAX_LIMIT: no process has this id
    kept = [
        f"y.npy.{os.getpid()}.0a1b2c3d.tmp.npy",  # a decode in a process that runs
        "y.npy.1.0a1b2c3d.tmp.npy",  # init's, which runs (as another user, unless the tests run as root)
        "y.npy.x.0a1b2c3d.tmp.npy",  # no process id in the name
        f"z.npy.{gone}.0a1b2c3d.tmp.npy",  # another cache's
    ]
    kept = list(dict.fromkeys(kept))  # the first two are one file when pytest itself is init (a container without one)
    for name in [f"y.npy.{gone}.0a1b2c3d.tmp.npy", *kept]:
        (cache / name).write_bytes(b"")
    decode_luma(path, cache / "y.npy", 64, 48, 0, 4)
    assert sorted(p.name for p in cache.iterdir()) == sorted(["y.npy", *kept])


def test_decode_luma_of_a_window_that_ends_before_the_file_prints_nothing(
    tmp_path: Path, clip: tuple[Path, torch.Tensor], capfd: pytest.CaptureFixture[str]
) -> None:
    """Check that ffmpeg is told where the window ends, so it does not report a broken pipe when it is closed."""
    path, _ = clip
    capfd.readouterr()
    decode_luma(path, tmp_path / "y.npy", 64, 48, 2, 3)
    assert capfd.readouterr().err == ""
    assert np.load(tmp_path / "y.npy").shape == (3, 48, 64)
