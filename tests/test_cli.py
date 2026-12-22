"""Test the ``comfyui-video-denoise`` command: argument parsing and the commands that run on the CPU."""

import inspect
import json
import math
import os
import shutil
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, NoReturn

import numpy as np
import pytest
import torch
from conftest import ZeroFlowRaft, needs_ffmpeg, needs_font

import comfyui_video_denoise.identity as identity_module
import comfyui_video_denoise.metrics as metrics_module
import comfyui_video_denoise.stabilize_video as stabilize_video_module
import comfyui_video_denoise.video as video_module
from comfyui_video_denoise import __version__, review
from comfyui_video_denoise.cli import build_parser, main, parse_video
from comfyui_video_denoise.metrics import METRICS, Source
from comfyui_video_denoise.nodes import RestoreTemporalStabilize
from comfyui_video_denoise.video import X265_MAIN10, SegmentWriter, VideoInfo, probe, read_frames, write_prores


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("clip.mov", ("clip", Path("clip.mov"), 0)),
        ("clip.mov@120", ("clip", Path("clip.mov"), 120)),
        ("R=renders/restored.mov@12", ("R", Path("renders/restored.mov"), 12)),
        ("GRADED REFERENCE=/a b/graded.mov", ("GRADED REFERENCE", Path("/a b/graded.mov"), 0)),
        ("/path/with=sign/x.mov", ("x", Path("/path/with=sign/x.mov"), 0)),
        ("crf=14.mov", ("crf=14", Path("crf=14.mov"), 0)),  # an existing file: its "=" is part of the name
        ("crf=14.mov@3", ("crf=14", Path("crf=14.mov"), 3)),  # and so it is with a first frame
        ("X=crf=14.mov@3", ("X", Path("crf=14.mov"), 3)),
    ],
)
def test_parse_video(
    spec: str, expected: tuple[str, Path, int], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that ``[LABEL=]PATH[@FIRST]`` is split into label, path and first frame; an existing file stays whole."""
    monkeypatch.chdir(tmp_path)
    Path("crf=14.mov").touch()  # the only file in the working folder
    assert parse_video(spec) == expected


def test_version_and_subcommands(capsys: pytest.CaptureFixture[str]) -> None:
    """Check ``--version`` and the stabilize defaults."""
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--version"])
    assert __version__ in capsys.readouterr().out
    args = build_parser().parse_args(["stabilize", "a.mov", "b.mp4", "c.mp4", "--radius", "4"])
    assert (args.radius, args.segment, args.flow_scale, args.torch_threads, args.cpu_encoder) == (4, 600, 0.5, 4, False)


def _record_calls(
    monkeypatch: pytest.MonkeyPatch, module: ModuleType, name: str, *, returns: object = None
) -> list[dict[str, object]]:
    """Replace ``module.<name>`` with a stand-in that returns ``returns``; return the list its calls go to.

    Each call is recorded as the values the function would get, by parameter name, so that it reads the same however
    the caller writes it:
    - bound to the replaced function's signature: an argument passed by position or by keyword reads the same, and
      one the function does not take fails;
    - paths as strings, whether they were passed as ``str`` or as ``Path``;
    - without the arguments that equal the function's default, whether they were passed or left out.

    """
    signature = inspect.signature(getattr(module, name))
    calls: list[dict[str, object]] = []

    def record(*args: object, **kwargs: object) -> object:
        """Record the call instead of running it."""
        bound = signature.bind(*args, **kwargs).arguments
        values = {k: os.fspath(v) if isinstance(v, os.PathLike) else v for k, v in bound.items()}
        calls.append({k: v for k, v in values.items() if v != signature.parameters[k].default})
        return returns

    monkeypatch.setattr(module, name, record)
    return calls


def _record_stabilize(monkeypatch: pytest.MonkeyPatch, *, probe: bool = True) -> list[dict[str, object]]:
    """Replace stabilize_video as :func:`_record_calls` does, let torch report a CUDA GPU and ffmpeg every encoder.

    The command stops before stabilize_video where torch finds no CUDA GPU, as on CI's runners, or where ffmpeg lacks
    the encoder, as CI's lacks NVENC. With ``probe``, SRC and REF, restored.mov and graded.mov, are read with
    :func:`_probe_stand_in`: 12 frames each.

    """
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    _record_calls(monkeypatch, video_module, "ffmpeg_has", returns=True)
    if probe:
        _probe_stand_in(monkeypatch, {"restored.mov": 12, "graded.mov": 12})
    return _record_calls(monkeypatch, stabilize_video_module, "stabilize_video")


@needs_ffmpeg
def test_stabilize_command_passes_its_options(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that the stabilize command hands its options to stabilize_video (replaced here: it needs a GPU)."""
    monkeypatch.chdir(tmp_path)
    calls = _record_stabilize(monkeypatch)
    files = {"src": "restored.mov", "ref": "graded.mov", "out": "out.mp4"}
    options = ["--radius", "4", "--sigma", "2.5", "--segment", "300", "--max-frames", "10", "--flow-scale", "0.75"]
    main(["stabilize", *files.values(), *options, "--torch-threads", "2", "--cpu-encoder"])
    main(["stabilize", *files.values()])
    settings = {"radius": 4, "sigma": 2.5, "segment": 300, "max_frames": 10, "flow_scale": 0.75, "torch_threads": 2}
    # Without options, every setting stays at stabilize_video's default, as the README gives the command's: radius 6,
    # sigma 3, 600-frame segments, every frame, RAFT at half size, 4 torch threads and NVENC.
    assert calls == [{**files, **settings, "encoder": X265_MAIN10}, files]


@needs_ffmpeg
def test_stabilize_takes_the_flow_scales_the_node_takes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that ``--flow-scale`` takes both ends of the ComfyUI node's range and hands them to stabilize_video."""
    monkeypatch.chdir(tmp_path)
    calls = _record_stabilize(monkeypatch)
    spec = RestoreTemporalStabilize.INPUT_TYPES()["required"]["flow_scale"][1]
    files = {"src": "restored.mov", "ref": "graded.mov", "out": "out.mp4"}
    for value in (spec["min"], spec["max"]):
        main(["stabilize", *files.values(), "--flow-scale", str(value)])
    assert calls == [{**files, "flow_scale": spec["min"]}, {**files, "flow_scale": spec["max"]}]


@pytest.mark.parametrize("value", ["0.24", "1.01", "0", "-0.5", "nan", "inf", "half"])
def test_stabilize_refuses_a_flow_scale_the_node_refuses(
    value: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that a ``--flow-scale`` outside 0.25 to 1, the node's range, stops the command with a usage error."""
    calls = _record_stabilize(monkeypatch)
    with pytest.raises(SystemExit) as stop:
        main(["stabilize", "restored.mov", "graded.mov", "out.mp4", "--flow-scale", value])
    assert stop.value.code == 2  # argparse's usage error
    assert "comfyui-video-denoise stabilize: error: argument --flow-scale: " in capsys.readouterr().err
    assert calls == []


@pytest.mark.parametrize(
    ("option", "value", "expected"),
    [
        ("--radius", "0", "an integer of at least 1"),
        ("--radius", "-2", "an integer of at least 1"),
        ("--radius", "1.5", "an integer of at least 1"),
        ("--sigma", "three", "a finite number above 0"),
        ("--sigma", "0", "a finite number above 0"),
        ("--sigma", "-3", "a finite number above 0"),
        ("--sigma", "nan", "a finite number above 0"),
        ("--sigma", "inf", "a finite number above 0"),
        ("--segment", "0", "an integer of at least 1"),
        ("--segment", "-600", "an integer of at least 1"),
        ("--max-frames", "-1", "an integer of at least 0"),
        ("--torch-threads", "0", "an integer of at least 1"),
        ("--torch-threads", "-4", "an integer of at least 1"),
    ],
)
def test_stabilize_refuses_settings_that_cannot_work(
    option: str, value: str, expected: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that a setting no run could work with stops the command with a usage error, before the run starts.

    Those are a radius, segment or thread count below 1, a negative max-frames, and a sigma that is not a finite number
    above 0.

    """
    calls = _record_stabilize(monkeypatch)
    with pytest.raises(SystemExit) as stop:
        main(["stabilize", "restored.mov", "graded.mov", "out.mp4", option, value])
    assert stop.value.code == 2  # argparse's usage error
    err = capsys.readouterr().err
    assert f"comfyui-video-denoise stabilize: error: argument {option}: {value!r} is not {expected}\n" in err
    assert calls == []


@needs_ffmpeg
def test_stabilize_takes_settings_beyond_the_nodes_ranges(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that the command takes every setting stabilize_video can work with, not only the node's widget ranges."""
    monkeypatch.chdir(tmp_path)
    calls = _record_stabilize(monkeypatch)
    files = {"src": "restored.mov", "ref": "graded.mov", "out": "out.mp4"}
    least = ["--radius", "1", "--sigma", "0.01", "--segment", "1", "--max-frames", "0", "--torch-threads", "1"]
    main(["stabilize", *files.values(), *least])
    main(["stabilize", *files.values(), "--radius", "40", "--sigma", "100"])  # the node takes radius 1-16, sigma 0.5-30
    # max_frames 0 (every frame) is stabilize_video's default, which the record leaves out
    assert calls == [
        {**files, "radius": 1, "sigma": 0.01, "segment": 1, "torch_threads": 1},
        {**files, "radius": 40, "sigma": 100.0},
    ]


@needs_ffmpeg
def test_stabilize_refuses_a_sigma_too_small_for_single_precision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that a sigma just below about 7.7e-20 is a usage error that says why; the limit and above are taken.

    Below it, 2*sigma*sigma is less than the smallest normal single-precision number, and the weights can be NaN.

    """
    monkeypatch.chdir(tmp_path)
    calls = _record_stabilize(monkeypatch)
    files = {"src": "restored.mov", "ref": "graded.mov", "out": "out.mp4"}
    with pytest.raises(SystemExit) as stop:
        main(["stabilize", *files.values(), "--sigma", "7.66e-20"])
    assert stop.value.code == 2  # argparse's usage error
    too_small = (
        "comfyui-video-denoise stabilize: error: argument --sigma: '7.66e-20' is too small: below about 7.7e-20, "
        "2*sigma*sigma underflows in single precision and the weights can come out NaN, which makes the frames black\n"
    )
    assert too_small in capsys.readouterr().err
    least = math.sqrt(2.0**-127)  # 2*sigma*sigma is then 2**-126, the smallest normal single-precision number
    main(["stabilize", *files.values(), "--sigma", "7.67e-20"])
    main(["stabilize", *files.values(), "--sigma", repr(least)])
    assert calls == [{**files, "sigma": 7.67e-20}, {**files, "sigma": least}]


@needs_ffmpeg
def test_stabilize_without_cuda_is_a_usage_error_before_anything_is_downloaded(
    two_versions: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that stabilize stops with a usage error where torch finds no CUDA GPU, before it touches anything.

    The run is real but for torch's answer and the download of RAFT's weights, which is recorded: nothing is
    downloaded, and no file is written next to the output or in the model folder.

    """
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    downloads: list[tuple[object, ...]] = []
    monkeypatch.setattr(torch.hub, "download_url_to_file", lambda *args, **kwargs: downloads.append(args))
    monkeypatch.setenv("COMFYUI_VIDEO_DENOISE_MODELS", str(tmp_path / "models"))
    before = sorted(tmp_path.rglob("*"))
    with pytest.raises(SystemExit) as stop:
        main(["stabilize", str(two_versions["clean"]), str(two_versions["base"]), str(tmp_path / "out.mp4")])
    assert stop.value.code == 2  # argparse's usage error
    expected = (
        "comfyui-video-denoise stabilize: error: stabilize needs a CUDA GPU, and torch finds none "
        "(torch.cuda.is_available() is False, as on a machine without an NVIDIA GPU, with a driver too old for torch's "
        "CUDA build, or with a build of torch without CUDA)\n"
    )
    assert expected in capsys.readouterr().err
    assert downloads == []
    assert sorted(tmp_path.rglob("*")) == before


def _stand_in_program(path: Path, script: str) -> None:
    """Write the program ``path``: a shell script that runs ``script`` (its body), for the ``PATH`` to find."""
    path.write_text(f"#!/bin/sh\n{script}\n")
    path.chmod(0o755)


def _fake_ffmpeg(folder: Path, listing: str) -> Path:
    """Make ``folder`` with stand-ins for ffmpeg, which prints ``listing`` whatever it is asked, and for ffprobe.

    The ffprobe stand-in fails. Neither uses another program, so ``folder`` can be the whole ``PATH``.

    Returns:
        The stand-in for ffmpeg.

    """
    folder.mkdir()
    ffmpeg = folder / "ffmpeg"
    _stand_in_program(ffmpeg, f"printf '%s\\n' '{listing}'")
    _stand_in_program(folder / "ffprobe", "exit 1")
    return ffmpeg


# Lines of ffmpeg's -encoders list: libx264 and libx265 as ffmpeg 7.1 prints them, and hevc_nvenc in the same form.
_LIBX265 = (
    " V....D libx264              libx264 H.264 / AVC / MPEG-4 AVC / MPEG-4 part 10 (codec h264)\n"
    " V....D libx265              libx265 H.265 / HEVC (codec hevc)"
)
_NVENC = " V....D hevc_nvenc           NVIDIA NVENC hevc encoder (codec hevc)"


@pytest.mark.parametrize(
    ("listing", "refused", "taken", "message"),
    [
        (
            _LIBX265,
            [],
            ["--cpu-encoder"],
            "stabilize's default encoder needs ffmpeg's hevc_nvenc, and {ffmpeg} has none: use an ffmpeg built with "
            "NVENC, or pass --cpu-encoder for libx265",
        ),
        (
            _NVENC,
            ["--cpu-encoder"],
            [],
            "stabilize --cpu-encoder needs ffmpeg's libx265, and {ffmpeg} has none: use an ffmpeg built with libx265",
        ),
    ],
    ids=["without-nvenc", "without-libx265"],
)
def test_stabilize_needs_an_ffmpeg_with_its_encoder(
    listing: str,
    refused: list[str],
    taken: list[str],
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that an ffmpeg that does not list the encoder stops stabilize with a usage error, before any file is read.

    ffmpeg and ffprobe are shell scripts here, the only programs on the ``PATH``: ffmpeg lists ``listing``. The other
    encoder, which it lists, is taken. The encoder is checked before OUT: the refused run names an OUT that would be
    refused too.

    """
    monkeypatch.chdir(tmp_path)
    ffmpeg = _fake_ffmpeg(tmp_path / "bin", listing)
    monkeypatch.setenv("PATH", str(ffmpeg.parent))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    probed = _probe_stand_in(monkeypatch, {"restored.mov": 12, "graded.mov": 12})
    calls = _record_calls(monkeypatch, stabilize_video_module, "stabilize_video")
    files = {"src": "restored.mov", "ref": "graded.mov", "out": "out.mp4"}
    with pytest.raises(SystemExit) as stop:
        main(["stabilize", "restored.mov", "graded.mov", "out.mov", *refused])
    assert stop.value.code == 2  # argparse's usage error
    assert f"comfyui-video-denoise stabilize: error: {message.format(ffmpeg=ffmpeg)}\n" in capsys.readouterr().err
    assert (probed, calls) == ([], [])
    main(["stabilize", *files.values(), *taken])
    assert calls == [{**files, "encoder": X265_MAIN10} if taken else files]  # NVENC is the default


@needs_ffmpeg
@pytest.mark.parametrize(
    ("out", "message"),
    [
        ("", "the name is empty"),
        ("missing/out.mp4", "the folder missing does not exist"),
        ("results", "results is a folder"),
        ("out.mov", "out.mov does not end in .mp4"),
        ("out", "out does not end in .mp4"),
        ("./graded.mp4", "./graded.mp4 is one of the inputs, which it would replace"),
        ("restored.mp4", "restored.mp4 is one of the inputs, which it would replace"),
    ],
    ids=["empty", "missing-folder", "a-folder", "mov", "no-ending", "ref", "src"],
)
def test_stabilize_refuses_an_out_it_could_not_write_or_that_is_an_input(
    out: str, message: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that OUT is an .mp4 in a folder that takes it, and neither SRC nor REF, before any file is read.

    Without the check, a missing folder would stop the run only after the inputs were read, and an OUT that does not end
    in .mp4 or that names SRC or REF would end the command in stabilize_video's ValueError, a traceback. Other endings
    than .mp4, the format the help and the README give, are refused too, and so is an empty OUT, as an unset shell
    variable in quotes gives.

    """
    monkeypatch.chdir(tmp_path)
    for name in ("restored.mp4", "graded.mp4"):
        Path(name).write_text(name)
    Path("results").mkdir()
    calls = _record_stabilize(monkeypatch, probe=False)
    probed = _probe_stand_in(monkeypatch, {"restored.mp4": 12, "graded.mp4": 12})
    before = sorted(tmp_path.rglob("*"))
    with pytest.raises(SystemExit) as stop:
        main(["stabilize", "restored.mp4", "graded.mp4", out])
    assert stop.value.code == 2  # argparse's usage error
    assert f"comfyui-video-denoise stabilize: error: argument out: {message}\n" in capsys.readouterr().err
    assert (probed, calls) == ([], [])
    assert sorted(tmp_path.rglob("*")) == before
    assert [Path(name).read_text() for name in ("restored.mp4", "graded.mp4")] == ["restored.mp4", "graded.mp4"]


@needs_ffmpeg
@pytest.mark.parametrize(
    ("frames", "sizes", "message"),
    [
        ({"restored.mov": 12, "graded.mov": 10}, None, "SRC 64x48 12 frames does not match REF 64x48 10 frames"),
        (
            {"restored.mov": 12, "graded.mov": 12},
            {"graded.mov": (128, 96)},
            "SRC 64x48 12 frames does not match REF 128x96 12 frames",
        ),
    ],
    ids=["length", "size"],
)
def test_stabilize_refuses_a_src_and_ref_of_another_size_or_length(
    frames: dict[str, int],
    sizes: dict[str, tuple[int, int]] | None,
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that SRC and REF of different frame sizes or lengths stop stabilize with a usage error, before the run.

    Without the check, stabilize_video's ValueError would end the command in a traceback.

    """
    monkeypatch.chdir(tmp_path)
    calls = _record_stabilize(monkeypatch, probe=False)
    probed = _probe_stand_in(monkeypatch, frames, sizes)
    with pytest.raises(SystemExit) as stop:
        main(["stabilize", "restored.mov", "graded.mov", "out.mp4"])
    assert stop.value.code == 2  # argparse's usage error
    assert f"comfyui-video-denoise stabilize: error: {message}\n" in capsys.readouterr().err
    assert (probed, calls) == (["restored.mov", "graded.mov"], [])
    assert list(tmp_path.iterdir()) == []


@needs_ffmpeg
@pytest.mark.parametrize(
    ("made", "argv", "message"),
    [
        (
            {"o.segments/restored.mp4": "restored"},
            ["o.segments/restored.mp4", "graded.mp4", "o.mp4"],
            "SRC o.segments/restored.mp4 is o.segments/restored.mp4, one of the files in o.segments, where the run "
            "keeps the segments of OUT o.mp4: move it out of that folder, or choose another OUT",
        ),
        (
            {"o.segments/graded.mp4": "graded"},
            ["restored.mp4", "file:o.segments/graded.mp4", "o.mp4"],
            "REF file:o.segments/graded.mp4 is o.segments/graded.mp4, one of the files in o.segments, where the run "
            "keeps the segments of OUT o.mp4: move it out of that folder, or choose another OUT",
        ),
        (
            {"o.segments/graded.mp4": "graded", "link.mp4": "-> o.segments/graded.mp4"},
            ["restored.mp4", "link.mp4", "o.mp4"],
            "REF link.mp4 is o.segments/graded.mp4, one of the files in o.segments, where the run keeps the segments "
            "of OUT o.mp4: move it out of that folder, or choose another OUT",
        ),
        (
            {"o.segments/settings.json.partial": "-> ../restored.mp4"},
            ["restored.mp4", "graded.mp4", "o.mp4"],
            "SRC restored.mp4 is o.segments/settings.json.partial, one of the files in o.segments, where the run keeps "
            "the segments of OUT o.mp4: move it out of that folder, or choose another OUT",
        ),
        (
            {"o.segments": "a file"},
            ["restored.mp4", "graded.mp4", "o.mp4"],
            "o.segments is not a folder, and the run keeps the segments of OUT o.mp4 there: move it, or choose "
            "another OUT",
        ),
        (
            {"o.partial.mp4": "restored"},
            ["o.partial.mp4", "graded.mp4", "o.mp4"],
            "SRC o.partial.mp4 is o.partial.mp4, the file the run writes OUT o.mp4 to until it is complete: rename "
            "it, or choose another OUT",
        ),
        (
            {"o.partial.mp4": "restored"},
            ["file:o.partial.mp4", "graded.mp4", "o.mp4"],
            "SRC file:o.partial.mp4 is o.partial.mp4, the file the run writes OUT o.mp4 to until it is complete: "
            "rename it, or choose another OUT",
        ),
        (
            {"o.partial.mp4": "graded"},
            ["restored.mp4", "./o.partial.mp4", "o.mp4"],
            "REF ./o.partial.mp4 is o.partial.mp4, the file the run writes OUT o.mp4 to until it is complete: rename "
            "it, or choose another OUT",
        ),
        (
            {"o.partial.mp4": "graded", "link.mp4": "-> o.partial.mp4"},
            ["restored.mp4", "link.mp4", "o.mp4"],
            "REF link.mp4 is o.partial.mp4, the file the run writes OUT o.mp4 to until it is complete: rename it, or "
            "choose another OUT",
        ),
    ],
    ids=[
        "src-in-folder",
        "ref-in-folder-file",
        "ref-linked-into-folder",
        "src-linked-from-a-name-of-the-run",
        "folder-a-file",
        "src-partial",
        "src-partial-file",
        "ref-partial-dot",
        "ref-partial-link",
    ],
)
def test_stabilize_refuses_inputs_among_its_working_files(
    made: dict[str, str],
    argv: list[str],
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that SRC or REF in OUT's segments folder or as the partial OUT, or the folder's name taken, is refused.

    Each stops stabilize with a usage error that names SRC, REF or OUT and says what to do, before SRC and REF are
    read and before RAFT is loaded, with every file as it was and nothing made. ``made`` gives each file's text, or
    "-> NAME" for a link to NAME. Without the check, the run would delete an input in the folder before it reads it,
    write its settings into SRC through a link named settings.json.partial, overwrite an input named as the partial
    OUT or fail at the join, and end in FileExistsError where the folder's name is taken.

    """
    monkeypatch.chdir(tmp_path)
    for name, what in {"restored.mp4": "restored", "graded.mp4": "graded", **made}.items():
        path = Path(name)
        path.parent.mkdir(exist_ok=True)
        if what.startswith("-> "):
            path.symlink_to(what.removeprefix("-> "))
        else:
            path.write_text(what)
    calls = _record_stabilize(monkeypatch, probe=False)
    probed = _probe_stand_in(monkeypatch, {Path(name).name: 12 for name in argv[:2]})

    def entries() -> dict[Path, str | None]:
        """Return every entry under ``tmp_path``: a link's target, a file's text, or None for a folder."""
        return {
            p: os.readlink(p) if p.is_symlink() else p.read_text() if p.is_file() else None for p in tmp_path.rglob("*")
        }

    before = entries()
    with pytest.raises(SystemExit) as stop:
        main(["stabilize", *argv])
    assert stop.value.code == 2  # argparse's usage error
    assert f"comfyui-video-denoise stabilize: error: {message}\n" in capsys.readouterr().err
    assert (probed, calls) == ([], [])
    assert entries() == before


@pytest.mark.parametrize(
    ("argv", "missing", "message"),
    [
        (
            ["evaluate", "graded.mov", "new.mov"],
            "cv2",
            "evaluate needs the metrics extra, and there is no module named 'cv2': "
            'pip install "comfyui-video-denoise[metrics]", or uv add "comfyui-video-denoise[metrics]" in a uv project',
        ),
        (
            ["identity", "graded.mov", "new.mov"],
            "cv2",
            "identity needs the identity extra, and there is no module named 'cv2': "
            'pip install "comfyui-video-denoise[identity]", '
            'or uv add "comfyui-video-denoise[identity]" in a uv project',
        ),
        (
            ["identity", "graded.mov", "new.mov"],
            "onnxruntime",
            "identity needs the identity extra, and there is no module named 'onnxruntime': "
            'pip install "comfyui-video-denoise[identity]", '
            'or uv add "comfyui-video-denoise[identity]" in a uv project',
        ),
    ],
    ids=["evaluate-without-opencv", "identity-without-opencv", "identity-without-onnxruntime"],
)
def test_evaluate_and_identity_without_their_extra_name_it(
    argv: list[str],
    missing: str,
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that evaluate and identity name the extra to install when a module of it is missing, before any work.

    A module set to None in ``sys.modules`` is one that cannot be imported, as in an install without the extra.

    """
    monkeypatch.chdir(tmp_path)  # no file of these names exists
    monkeypatch.setitem(sys.modules, missing, None)
    probed = _probe_stand_in(monkeypatch, {"graded.mov": 12, "new.mov": 12})
    calls = [
        _record_calls(monkeypatch, metrics_module, "evaluate", returns={"summary": {}}),
        _record_calls(monkeypatch, identity_module, "identity_scores", returns={}),
    ]
    with pytest.raises(SystemExit) as stop:
        main(argv)
    assert stop.value.code == 2  # argparse's usage error
    assert f"comfyui-video-denoise {argv[0]}: error: {message}\n" in capsys.readouterr().err
    assert (probed, calls) == ([], [[], []])


def _probe_stand_in(
    monkeypatch: pytest.MonkeyPatch, frames: dict[str, int], sizes: dict[str, tuple[int, int]] | None = None
) -> list[str]:
    """Replace ``probe`` with a stand-in: 64x48 frames at 25 fps, and the length ``frames`` gives each file by name.

    Args:
        monkeypatch: what replaces ``probe`` for the test.
        frames: each file's length, by name.
        sizes: the files whose frames are not 64x48: their width and height, by name.

    Returns:
        The names of the files probed, in order, once per call.

    """
    probed: list[str] = []

    def probe_stand_in(path: str | os.PathLike) -> VideoInfo:
        """Record the file's name and return its stand-in size, length and rate."""
        name = Path(path).name
        probed.append(name)
        width, height = (sizes or {}).get(name, (64, 48))
        return VideoInfo(width, height, frames[name], "25/1")

    monkeypatch.setattr(video_module, "probe", probe_stand_in)
    return probed


@pytest.mark.parametrize(
    "argv",
    [
        ["evaluate", "graded.mov", "new.mov", "--frames", "-1"],
        ["identity", "graded.mov", "new.mov", "--frames", "-3"],
        ["evaluate", "graded.mov", "new.mov", "--region-first", "-1"],
        ["identity", "graded.mov", "new.mov", "--region-first", "-1"],
        ["evaluate", "graded.mov", "new.mov", "--workers", "-1"],
        ["identity", "graded.mov", "new.mov", "--step", "0"],
        ["identity", "graded.mov", "new.mov", "--step", "-2"],
    ],
)
def test_evaluate_and_identity_refuse_options_out_of_range(
    argv: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that a negative --frames, --region-first or --workers, or a --step below 1, is a usage error."""
    monkeypatch.chdir(tmp_path)  # no file of these names exists
    probed = _probe_stand_in(monkeypatch, {})
    calls = [
        _record_calls(monkeypatch, metrics_module, "evaluate", returns={"summary": {}}),
        _record_calls(monkeypatch, identity_module, "identity_scores", returns={}),
    ]
    with pytest.raises(SystemExit) as stop:
        main(argv)
    assert stop.value.code == 2  # argparse's usage error
    option, value = argv[-2:]
    least = 1 if option == "--step" else 0
    expected = (
        f"comfyui-video-denoise {argv[0]}: error: argument {option}: {value!r} is not an integer of at least {least}\n"
    )
    assert expected in capsys.readouterr().err
    assert (probed, calls) == ([], [[], []])


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (
            ["evaluate", "graded.mov", "new.mov", "--frames", "1"],
            "argument --frames: evaluate measures frame pairs, so the window needs at least 2 frames",
        ),
        (["identity", "graded.mov"], "identity takes at least two videos, the reference and a version; got 1"),
    ],
    ids=["evaluate-one-frame", "identity-one-video"],
)
def test_evaluate_and_identity_refuse_too_little_to_compare(
    argv: list[str], message: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that evaluate needs a frame pair and identity a version, before any file is read."""
    monkeypatch.chdir(tmp_path)  # no file of these names exists
    probed = _probe_stand_in(monkeypatch, {})
    calls = [
        _record_calls(monkeypatch, metrics_module, "evaluate", returns={"summary": {}}),
        _record_calls(monkeypatch, identity_module, "identity_scores", returns={}),
    ]
    with pytest.raises(SystemExit) as stop:
        main(argv)
    assert stop.value.code == 2  # argparse's usage error
    assert f"comfyui-video-denoise {argv[0]}: error: {message}\n" in capsys.readouterr().err
    assert (probed, calls) == ([], [[], []])


@needs_ffmpeg
@pytest.mark.parametrize(
    ("argv", "message"),
    [
        # the default window, the longest every video has from its first frame, is at least 2 frames (identity: 1)
        (["evaluate", "graded.mov@11", "new.mov"], "graded.mov has 12 frames, too few for a window of 2 from frame 11"),
        (["evaluate", "graded.mov@12", "new.mov"], "graded.mov has 12 frames, too few for a window of 2 from frame 12"),
        (["evaluate", "graded.mov", "new.mov@13"], "new.mov has 12 frames, too few for a window of 2 from frame 13"),
        (["identity", "graded.mov", "new.mov@12"], "new.mov has 12 frames, too few for a window of 1 from frame 12"),
        # a --frames longer than a video has from its first frame
        (
            ["evaluate", "graded.mov", "short.mov", "--frames", "8"],
            "short.mov has 5 frames, too few for a window of 8 from frame 0",
        ),
        (
            ["identity", "graded.mov@6", "new.mov", "--frames", "7"],
            "graded.mov has 12 frames, too few for a window of 7 from frame 6",
        ),
    ],
)
def test_evaluate_and_identity_refuse_a_window_a_video_does_not_have(
    argv: list[str], message: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that a window past the end of a video is a usage error naming the file, before anything is measured."""
    monkeypatch.chdir(tmp_path)  # no file of these names exists
    _probe_stand_in(monkeypatch, {"graded.mov": 12, "new.mov": 12, "short.mov": 5})
    calls = [
        _record_calls(monkeypatch, metrics_module, "evaluate", returns={"summary": {}}),
        _record_calls(monkeypatch, identity_module, "identity_scores", returns={}),
    ]
    with pytest.raises(SystemExit) as stop:
        main(argv)
    assert stop.value.code == 2  # argparse's usage error
    assert f"comfyui-video-denoise {argv[0]}: error: {message}\n" in capsys.readouterr().err
    assert calls == [[], []]


@needs_ffmpeg
@pytest.mark.usefixtures("models_stand_in")
@pytest.mark.parametrize(
    ("command", "options"), [("evaluate", ["--cache", "cache", "--workers", "2"]), ("identity", ["--step", "2"])]
)
def test_evaluate_and_identity_read_each_file_once(
    command: str, options: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that the command reads each file once, and that the default window is what every video has left."""
    monkeypatch.chdir(tmp_path)  # no file of these names exists
    probed = _probe_stand_in(monkeypatch, {"graded.mov": 12, "new.mov": 9})
    _record_calls(monkeypatch, metrics_module, "report", returns="")
    calls = [
        _record_calls(monkeypatch, metrics_module, "evaluate", returns={"summary": {}}),
        _record_calls(monkeypatch, identity_module, "identity_scores", returns={}),
    ]
    main([command, "graded.mov@2", "a=new.mov", "b=new.mov@1", *options])
    assert probed == ["graded.mov", "new.mov"]
    [[arguments]] = [c for c in calls if c]
    assert (arguments["n"], arguments["width"], arguments["height"]) == (8, 64, 48)  # new.mov@1 has 8 frames left


@needs_ffmpeg
@pytest.mark.usefixtures("models_stand_in")
@pytest.mark.parametrize(
    ("command", "options", "count", "short"),
    [
        # maps 2-5: one per frame pair (--cache, so that the default one, under the home directory, is not asked for)
        ("evaluate", ["--frames", "5", "--region-first", "2", "--cache", "cache"], 6, "P"),
        ("evaluate", ["--frames", "5", "--region-first", "2", "--cache", "cache"], 6, "Hd"),
        ("identity", ["--frames", "6", "--region-first", "2", "--step", "2"], 7, "Hd"),  # maps 2, 4, 6: those sampled
        ("identity", ["--frames", "7", "--region-first", "2", "--step", "2"], 9, "Hd"),  # maps 2-8: the last is sampled
    ],
)
def test_evaluate_and_identity_need_the_region_maps_the_window_reads(
    command: str,
    options: list[str],
    count: int,
    short: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that region maps covering what the command reads are taken, and that one map fewer is a usage error.

    evaluate reads the person and head maps, identity only the head maps.

    """
    monkeypatch.chdir(tmp_path)
    _probe_stand_in(monkeypatch, {"graded.mov": 12, "new.mov": 12})
    _record_calls(monkeypatch, metrics_module, "report", returns="")
    calls = [
        _record_calls(monkeypatch, metrics_module, "evaluate", returns={"summary": {}}),
        _record_calls(monkeypatch, identity_module, "identity_scores", returns={}),
    ]

    def write_maps(person: int, head: int) -> None:
        """Write ``person`` person maps (none for identity, which does not read them) and ``head`` head maps."""
        if command == "evaluate":
            np.savez("maps.npz", P=np.zeros((person, 4, 4), np.uint8), Hd=np.zeros((head, 4, 4), np.uint8))
        else:
            np.savez("maps.npz", Hd=np.zeros((head, 4, 4), np.uint8))

    argv = [command, "graded.mov", "new.mov", "--regions", "maps.npz", *options]
    write_maps(count, count)
    main(argv)
    write_maps(count - (short == "P"), count - (short == "Hd"))
    with pytest.raises(SystemExit) as stop:
        main(argv)
    assert stop.value.code == 2  # argparse's usage error
    message = f"maps.npz has {count - 1} {short} maps, but the window needs map {count - 1}"  # names the short array
    assert f"comfyui-video-denoise {command}: error: argument --regions: {message}\n" in capsys.readouterr().err
    assert sum(len(c) for c in calls) == 1  # the first run's


_MAPS = np.zeros((12, 4, 4), np.uint8)  # a map for each frame of the 12-frame stand-in videos


@needs_ffmpeg
@pytest.mark.parametrize(
    ("command", "arrays", "message"),
    [
        ("evaluate", {"Hd": _MAPS}, "maps.npz has no P array"),  # head maps made for identity
        ("identity", {"P": _MAPS}, "maps.npz has no Hd array"),
        ("evaluate", None, "maps.npz is not an .npz file"),  # None: an .npy file under the name
        ("identity", None, "maps.npz is not an .npz file"),
        ("evaluate", {"P": np.array(0, np.uint8), "Hd": _MAPS}, "the P array in maps.npz is a single value"),
        ("identity", {"Hd": np.array(0, np.uint8)}, "the Hd array in maps.npz is a single value"),
        ("evaluate", {"P": np.zeros(12, np.uint8), "Hd": _MAPS}, "the P array in maps.npz has shape (12,), not one"),
        ("identity", {"Hd": np.zeros((12, 4), np.uint8)}, "the Hd array in maps.npz has shape (12, 4), not one"),
        (
            "evaluate",
            {"P": _MAPS, "Hd": np.zeros((12, 0, 4), np.uint8)},
            "the Hd array in maps.npz has shape (12, 0, 4). Each map needs a positive height and width",
        ),
        ("identity", {"Hd": np.zeros((12, 4, 0), np.uint8)}, "the Hd array in maps.npz has shape (12, 4, 0)"),
        ("evaluate", {"P": _MAPS > 0, "Hd": _MAPS}, "the P array in maps.npz holds bool, not numbers from 0 to 255"),
        ("identity", {"Hd": _MAPS > 0}, "the Hd array in maps.npz holds bool, not numbers from 0 to 255"),
    ],
    ids=[
        "evaluate-no-P",
        "identity-no-Hd",
        "evaluate-npy",
        "identity-npy",
        "evaluate-no-frames",
        "identity-no-frames",
        "evaluate-a-number-per-frame",
        "identity-a-row-per-frame",
        "evaluate-zero-height",
        "identity-zero-width",
        "evaluate-a-mask-of-booleans",
        "identity-a-mask-of-booleans",
    ],
)
def test_evaluate_and_identity_refuse_a_region_file_without_the_maps(
    command: str,
    arrays: dict[str, np.ndarray] | None,
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that a --regions file that is not an .npz, or lacks an array or its maps, is a usage error naming it."""
    monkeypatch.chdir(tmp_path)
    _probe_stand_in(monkeypatch, {"graded.mov": 12, "new.mov": 12})
    calls = [
        _record_calls(monkeypatch, metrics_module, "evaluate", returns={"summary": {}}),
        _record_calls(monkeypatch, identity_module, "identity_scores", returns={}),
    ]
    if arrays is None:
        with Path("maps.npz").open("wb") as f:
            np.save(f, _MAPS)
    else:
        np.savez("maps.npz", allow_pickle=False, **arrays)  # naming allow_pickle tells ty that arrays holds only arrays
    with pytest.raises(SystemExit) as stop:
        main([command, "graded.mov", "new.mov", "--regions", "maps.npz"])
    assert stop.value.code == 2  # argparse's usage error
    assert f"comfyui-video-denoise {command}: error: argument --regions: {message}" in capsys.readouterr().err
    assert calls == [[], []]


@needs_ffmpeg
def test_evaluate_refuses_a_region_file_that_does_not_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that a missing --regions file is a usage error naming it, before anything is measured."""
    monkeypatch.chdir(tmp_path)
    _probe_stand_in(monkeypatch, {"graded.mov": 12, "new.mov": 12})
    calls = _record_calls(monkeypatch, metrics_module, "evaluate", returns={"summary": {}})
    with pytest.raises(SystemExit) as stop:
        main(["evaluate", "graded.mov", "new.mov", "--regions", "missing.npz"])
    assert stop.value.code == 2  # argparse's usage error
    assert "error: argument --regions: [Errno 2] No such file or directory: 'missing.npz'" in capsys.readouterr().err
    assert calls == []


@needs_ffmpeg
def test_evaluate_writes_the_json_before_the_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that the measurements are saved before the report is made, so that a report that fails loses nothing."""
    monkeypatch.chdir(tmp_path)
    _probe_stand_in(monkeypatch, {"graded.mov": 12, "new.mov": 12})
    result = {"summary": {"base": {}, "new": {}}}
    _record_calls(monkeypatch, metrics_module, "evaluate", returns=result)

    def failing_report(summary: dict, title: str) -> str:
        """Fail as a report that cannot be made would."""
        raise RuntimeError("the report failed")

    monkeypatch.setattr(metrics_module, "report", failing_report)
    with pytest.raises(RuntimeError, match="the report failed"):
        main(["evaluate", "graded.mov", "new.mov", "--cache", "cache", "--json", "res.json"])
    assert json.loads(Path("res.json").read_text()) == result


@needs_ffmpeg
def test_evaluate_with_an_empty_json_writes_no_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that an empty ``--json`` is as none given: the command measures, and writes no file."""
    monkeypatch.chdir(tmp_path)
    _probe_stand_in(monkeypatch, {"graded.mov": 12, "new.mov": 12})
    metrics = dict.fromkeys((*METRICS, "spikes"), 1.0)
    result = {"summary": {"base": {"all": metrics}, "new": {"all": metrics}}}  # the part of a result the report reads
    calls = _record_calls(monkeypatch, metrics_module, "evaluate", returns=result)
    main(["evaluate", "graded.mov", "new.mov", "--cache", "cache", "--json", ""])
    assert len(calls) == 1
    assert list(tmp_path.iterdir()) == []


@needs_ffmpeg
def test_evaluate_prints_the_report_when_the_json_cannot_be_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that a --json write that fails after the measuring still leaves the report, and then ends the command."""
    monkeypatch.chdir(tmp_path)
    _probe_stand_in(monkeypatch, {"graded.mov": 12, "new.mov": 12})
    _record_calls(monkeypatch, metrics_module, "report", returns="the report")
    folder = Path("results")
    folder.mkdir()

    def measure_while_the_folder_goes(*args: object, **kwargs: object) -> dict[str, object]:
        """Stand in for evaluate, while the folder the JSON file goes into is removed."""
        folder.rmdir()
        return {"summary": {}}

    monkeypatch.setattr(metrics_module, "evaluate", measure_while_the_folder_goes)
    with pytest.raises(FileNotFoundError):
        main(["evaluate", "graded.mov", "new.mov", "--cache", "cache", "--json", "results/res.json"])
    assert capsys.readouterr().out == "the report\n"


@pytest.mark.parametrize("command", ["evaluate", "identity"])
def test_evaluate_and_identity_refuse_a_json_in_a_folder_that_does_not_exist(
    command: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that a --json the command could not write is a usage error naming it, before any file is read."""
    monkeypatch.chdir(tmp_path)
    probed = _probe_stand_in(monkeypatch, {"graded.mov": 12, "new.mov": 12})
    calls = [
        _record_calls(monkeypatch, metrics_module, "evaluate", returns={"summary": {}}),
        _record_calls(monkeypatch, identity_module, "identity_scores", returns={}),
    ]
    with pytest.raises(SystemExit) as stop:
        main([command, "graded.mov", "new.mov", "--json", "missing/res.json"])
    assert stop.value.code == 2  # argparse's usage error
    expected = f"comfyui-video-denoise {command}: error: argument --json: the folder missing does not exist\n"
    assert expected in capsys.readouterr().err
    assert (probed, calls) == ([], [[], []])
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("command", ["evaluate", "identity"])
@pytest.mark.parametrize(
    ("json_path", "message"),
    [
        ("notes.txt/res.json", "notes.txt is not a folder"),
        ("results", "results is a folder"),
        ("locked/res.json", "the folder locked cannot be written to"),
        ("sealed/res.json", "the folder sealed cannot be written to"),
        ("old.json", "old.json cannot be written to"),
    ],
    ids=["under-a-file", "a-folder", "read-only-folder", "folder-not-to-be-looked-into", "read-only-file"],
)
def test_evaluate_and_identity_refuse_a_json_that_could_not_be_written(
    command: str,
    json_path: str,
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that a --json that could not be written is a usage error that says why, before any file is read.

    It is under a file, names a folder, is in a folder that takes no new file or cannot be looked into, or names a
    read-only file.

    """
    needs_permissions = Path(json_path).parts[0] in {"locked", "sealed", "old.json"}
    if needs_permissions and (os.name != "posix" or os.geteuid() == 0):
        pytest.skip("needs a folder this user cannot write to: POSIX permissions, and not the superuser")
    monkeypatch.chdir(tmp_path)
    Path("notes.txt").write_text("")
    Path("results").mkdir()
    Path("locked").mkdir(mode=0o555)
    Path("sealed").mkdir(mode=0o200)  # files may be made in it, but it cannot be looked into
    Path("old.json").write_text("{}")
    Path("old.json").chmod(0o444)
    probed = _probe_stand_in(monkeypatch, {"graded.mov": 12, "new.mov": 12})
    calls = [
        _record_calls(monkeypatch, metrics_module, "evaluate", returns={"summary": {}}),
        _record_calls(monkeypatch, identity_module, "identity_scores", returns={}),
    ]
    with pytest.raises(SystemExit) as stop:
        main([command, "graded.mov", "new.mov", "--json", json_path])
    assert stop.value.code == 2  # argparse's usage error
    assert f"comfyui-video-denoise {command}: error: argument --json: {message}\n" in capsys.readouterr().err
    assert (probed, calls) == ([], [[], []])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["locked", "notes.txt", "old.json", "results", "sealed"]
    assert Path("old.json").read_text() == "{}"
    Path("sealed").chmod(0o700)  # so that the folder can be cleared away


@pytest.mark.parametrize("command", ["evaluate", "identity"])
@pytest.mark.parametrize("json_path", ["new.mov", "./new.mov", "link.json", "maps.npz"])
def test_evaluate_and_identity_refuse_a_json_that_is_an_input(
    command: str, json_path: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that a --json that names a video or the --regions file, however it is spelled, is a usage error.

    The file is left as it was, and no video is read. Without the check, the results would replace it.

    """
    monkeypatch.chdir(tmp_path)
    Path("new.mov").write_text("the version")
    np.savez("maps.npz", P=_MAPS, Hd=_MAPS)
    Path("link.json").symlink_to("new.mov")
    inputs = {name: Path(name).read_bytes() for name in ("new.mov", "maps.npz")}
    probed = _probe_stand_in(monkeypatch, {"graded.mov": 12, "new.mov": 12})
    _record_calls(monkeypatch, metrics_module, "report", returns="")
    calls = [
        _record_calls(monkeypatch, metrics_module, "evaluate", returns={"summary": {}}),
        _record_calls(monkeypatch, identity_module, "identity_scores", returns={}),
    ]
    with pytest.raises(SystemExit) as stop:
        main([command, "graded.mov", "new.mov", "--regions", "maps.npz", "--json", json_path])
    assert stop.value.code == 2  # argparse's usage error
    message = f"argument --json: {json_path} is one of the inputs, which it would replace"
    assert f"comfyui-video-denoise {command}: error: {message}\n" in capsys.readouterr().err
    assert (probed, calls) == ([], [[], []])
    assert {name: Path(name).read_bytes() for name in inputs} == inputs


@needs_ffmpeg
@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--cache", "notes.txt"], "argument --cache: notes.txt is not a folder"),
        (
            [],
            "the default cache notes.txt is not a folder: set COMFYUI_VIDEO_DENOISE_CACHE to a folder, or pass --cache",
        ),
    ],
    ids=["option", "default"],
)
def test_evaluate_refuses_a_cache_that_is_not_a_folder(
    options: list[str],
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that a --cache, or a default cache, that is a file is a usage error before anything is decoded.

    Without the check, the decode into it would fail in a decoding process.

    """
    monkeypatch.chdir(tmp_path)
    Path("notes.txt").write_text("notes")
    monkeypatch.setenv("COMFYUI_VIDEO_DENOISE_CACHE", "notes.txt")
    _probe_stand_in(monkeypatch, {"graded.mov": 12, "new.mov": 12})
    calls = _record_calls(monkeypatch, metrics_module, "evaluate", returns={"summary": {}})
    with pytest.raises(SystemExit) as stop:
        main(["evaluate", "graded.mov", "new.mov", *options])
    assert stop.value.code == 2  # argparse's usage error
    assert f"comfyui-video-denoise evaluate: error: {message}\n" in capsys.readouterr().err
    assert calls == []
    assert Path("notes.txt").read_text() == "notes"


@needs_ffmpeg
@pytest.mark.usefixtures("font_stand_in")
def test_json_regions_and_out_expand_a_leading_tilde(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that a ``~`` in --json, --regions or --out that the shell left as it is, after ``=``, is the home folder.

    --cache and --comfyui expand it too. Without the expansion, the ``~`` would name a folder in the current folder,
    which does not exist.

    """
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    work = tmp_path / "work"  # the current folder, where a ~ kept as written would be
    work.mkdir()
    monkeypatch.chdir(work)
    np.savez(tmp_path / "maps.npz", P=_MAPS, Hd=_MAPS)
    _probe_stand_in(monkeypatch, {"graded.mov": 12, "new.mov": 12})
    _record_calls(monkeypatch, metrics_module, "report", returns="")
    result = {"summary": {"base": {}, "new": {}}}
    measured = _record_calls(monkeypatch, metrics_module, "evaluate", returns=result)
    layout = _record_calls(monkeypatch, review, "side_by_side", returns="review.mp4")
    main(["evaluate", "graded.mov", "new.mov", "--cache", "cache", "--regions=~/maps.npz", "--json=~/res.json"])
    main(["review", "sbs", "graded.mov", "new.mov", "--out=~/review.mp4"])
    assert measured[0]["regions"] == str(tmp_path / "maps.npz")
    assert json.loads((tmp_path / "res.json").read_text()) == result
    assert layout[0]["out"] == str(tmp_path / "review.mp4")
    assert list(work.iterdir()) == []


@pytest.mark.usefixtures("no_home")
@pytest.mark.parametrize(
    "argv",
    [
        ["evaluate", "graded.mov", "new.mov", "--json=~/res.json"],
        ["identity", "graded.mov", "new.mov", "--regions=~/maps.npz"],
        ["review", "sbs", "graded.mov", "new.mov", "--out=~/review.mp4"],
    ],
)
def test_a_tilde_in_json_regions_or_out_that_cannot_be_expanded_is_a_usage_error(
    argv: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that ``--json=~/...``, ``--regions=~/...`` or ``--out=~/...`` with no home directory stops the command."""
    monkeypatch.chdir(tmp_path)
    probed = _probe_stand_in(monkeypatch, {"graded.mov": 12, "new.mov": 12})
    with pytest.raises(SystemExit) as stop:
        main(argv)
    assert stop.value.code == 2  # argparse's usage error
    option, value = argv[-1].split("=")
    reason = "(no home directory, or an unknown user): give a full path"
    assert f"error: argument {option}: cannot expand the ~ in {value} {reason}\n" in capsys.readouterr().err
    assert probed == []
    assert list(tmp_path.iterdir()) == []


# Each command with a reference, graded.mov, and a version, new.mov (stabilize's SRC; its REF is the reference).
_COMMANDS = {
    "evaluate": ["evaluate", "graded.mov", "new.mov"],
    "identity": ["identity", "graded.mov", "new.mov"],
    "review": ["review", "sbs", "graded.mov", "new.mov", "--out", "review.mp4"],
    "stabilize": ["stabilize", "new.mov", "graded.mov", "out.mp4"],
}


def _record_commands(monkeypatch: pytest.MonkeyPatch) -> list[list[dict[str, object]]]:
    """Replace what each command of :data:`_COMMANDS` runs at its end, as :func:`_record_calls` does.

    Those are evaluate, identity_scores, the four review layouts and stabilize_video (see :func:`_record_stabilize`;
    SRC and REF are read with the ``probe`` the test gives, the real one if it gives none).

    Returns:
        The list each one's calls go to.

    """
    return [
        _record_calls(monkeypatch, metrics_module, "evaluate", returns={"summary": {}}),
        _record_calls(monkeypatch, identity_module, "identity_scores", returns={}),
        *[_record_calls(monkeypatch, review, name) for name in ("side_by_side", "ab", "split", "grid")],
        _record_stabilize(monkeypatch, probe=False),
    ]


@needs_ffmpeg
@pytest.mark.usefixtures("font_stand_in")
@pytest.mark.parametrize("command", list(_COMMANDS))
def test_commands_name_a_video_ffprobe_cannot_read_and_its_reason(
    command: str,
    two_versions: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that a video that does not exist stops each command with a usage error that gives ffprobe's reason.

    The reference is a real video, read with ffprobe too. Without the check, probe's ValueError would end the command in
    a traceback.

    """
    monkeypatch.chdir(tmp_path)
    calls = _record_commands(monkeypatch)
    names = {"graded.mov": str(two_versions["base"]), "new.mov": "missing.mov"}
    with pytest.raises(SystemExit) as stop:
        main([names.get(arg, arg) for arg in _COMMANDS[command]])
    assert stop.value.code == 2  # argparse's usage error
    expected = f"comfyui-video-denoise {command}: error: ffprobe cannot read missing.mov: No such file or directory\n"
    assert expected in capsys.readouterr().err
    assert calls == [[]] * len(calls)


@pytest.mark.usefixtures("font_stand_in")
@pytest.mark.parametrize("command", list(_COMMANDS))
@pytest.mark.parametrize(
    ("tools", "missing"), [((), "ffmpeg and no ffprobe"), (("ffmpeg",), "ffprobe")], ids=["neither", "no-ffprobe"]
)
def test_commands_without_ffmpeg_and_ffprobe_on_the_path_stop_with_a_usage_error(
    command: str,
    tools: tuple[str, ...],
    missing: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that each command names what it lacks of ffmpeg and ffprobe, before any file is read.

    The ``PATH`` is a folder with ``tools`` in it, as shell scripts. Without the check, the command would end in a
    FileNotFoundError traceback where it first runs one of them.

    """
    monkeypatch.chdir(tmp_path)
    (tmp_path / "bin").mkdir()
    for tool in tools:
        _stand_in_program(tmp_path / "bin" / tool, "exit 1")
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    probed = _probe_stand_in(monkeypatch, {"graded.mov": 12, "new.mov": 12})
    calls = _record_commands(monkeypatch)
    with pytest.raises(SystemExit) as stop:
        main(_COMMANDS[command])
    assert stop.value.code == 2  # argparse's usage error
    message = f"{command} needs ffmpeg and ffprobe on the PATH, and there is no {missing}: install ffmpeg 5.1 or newer"
    assert f"comfyui-video-denoise {command}: error: {message}\n" in capsys.readouterr().err
    assert (probed, calls) == ([], [[]] * len(calls))


@pytest.mark.usefixtures("no_home")
@pytest.mark.parametrize(
    ("command", "variable"),
    [
        ("evaluate", "COMFYUI_VIDEO_DENOISE_CACHE"),
        ("identity", "COMFYUI_VIDEO_DENOISE_MODELS"),
        ("stabilize", "COMFYUI_VIDEO_DENOISE_MODELS"),
    ],
)
def test_commands_stop_with_a_usage_error_when_their_default_location_cannot_be_worked_out(
    command: str,
    variable: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that with no home directory, the default under ~/ComfyUI that a command needs is a usage error.

    Those are evaluate's decode cache (without --cache), identity's face models and stabilize's RAFT weights. The
    usage error names COMFYUI_ROOT, and nothing is measured, scored or stabilized; with ``variable`` set to a full path,
    the command runs. stabilize checks this after the CUDA check (torch finds no GPU on the first run) and before it
    reads SRC or REF; evaluate and identity once they have read the videos' sizes, before they decode a frame. Without
    the check, config's RuntimeError would end the command in a traceback (stabilize's after it has made its segments
    folder). ffmpeg and ffprobe are shell scripts here, and every video is read with ``probe``'s stand-in.

    """
    monkeypatch.chdir(tmp_path)
    (tmp_path / "bin").mkdir()
    for tool in ("ffmpeg", "ffprobe"):
        _stand_in_program(tmp_path / "bin" / tool, "exit 1")
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    probed = _probe_stand_in(monkeypatch, {"graded.mov": 12, "new.mov": 12})
    _record_calls(monkeypatch, metrics_module, "report", returns="")
    calls = _record_commands(monkeypatch)
    before = sorted(tmp_path.rglob("*"))
    if command == "stabilize":  # the CUDA check comes first
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        with pytest.raises(SystemExit):
            main(_COMMANDS[command])
        assert "comfyui-video-denoise stabilize: error: stabilize needs a CUDA GPU" in capsys.readouterr().err
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with pytest.raises(SystemExit) as stop:
        main(_COMMANDS[command])
    assert stop.value.code == 2  # argparse's usage error
    reason = "(no home directory, or an unknown user): set COMFYUI_ROOT to a full path"
    assert (
        f"comfyui-video-denoise {command}: error: cannot expand the ~ in ~/ComfyUI {reason}\n"
        in capsys.readouterr().err
    )
    assert (probed, calls) == ([] if command == "stabilize" else ["graded.mov", "new.mov"], [[]] * len(calls))
    assert sorted(tmp_path.rglob("*")) == before
    models = tmp_path / "models"
    for name in ("det_10g.onnx", "w600k_r50.onnx"):  # the face models, for identity
        (models / "insightface" / "buffalo_l").mkdir(parents=True, exist_ok=True)
        (models / "insightface" / "buffalo_l" / name).touch()
    monkeypatch.setenv(variable, str(tmp_path / "cache" if variable == "COMFYUI_VIDEO_DENOISE_CACHE" else models))
    main(_COMMANDS[command])
    assert sum(len(c) for c in calls) == 1


@pytest.mark.usefixtures("no_home")
def test_evaluate_with_a_cache_needs_no_default_location(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that evaluate with --cache runs with no home directory: it does not ask for the default cache."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "bin").mkdir()
    for tool in ("ffmpeg", "ffprobe"):
        _stand_in_program(tmp_path / "bin" / tool, "exit 1")
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    _probe_stand_in(monkeypatch, {"graded.mov": 12, "new.mov": 12})
    _record_calls(monkeypatch, metrics_module, "report", returns="")
    calls = _record_calls(monkeypatch, metrics_module, "evaluate", returns={"summary": {}})
    main(["evaluate", "graded.mov", "new.mov", "--cache", "cache"])
    assert [c["cache_dir"] for c in calls] == ["cache"]


def test_help_is_plain_text(capsys: pytest.CaptureFixture[str]) -> None:
    """Check that ``--help`` shows the module docstring without its reStructuredText markup."""
    with pytest.raises(SystemExit):
        main(["--help"])
    out = capsys.readouterr().out
    assert "``" not in out
    assert "::" not in out
    assert "The comfyui-video-denoise command.\n\nVideos are given as [LABEL=]PATH[@FIRST]: an optional label" in out
    assert "Examples:\n\n    comfyui-video-denoise stabilize restored.mov graded.mov stabilized.mp4\n" in out


def test_install_node_help_names_the_default_checkout(capsys: pytest.CaptureFixture[str]) -> None:
    """Check that ``install-node --help`` says where the checkout is when --comfyui is not given."""
    with pytest.raises(SystemExit):
        main(["install-node", "--help"])
    help_text = " ".join(capsys.readouterr().out.split())  # as one line, however argparse wraps it
    assert "--comfyui COMFYUI the ComfyUI checkout (default: COMFYUI_ROOT, else ~/ComfyUI)" in help_text


@needs_ffmpeg
def test_evaluate_prints_the_report_and_writes_json(
    tmp_path: Path, two_versions: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    """Check the evaluate command: the window defaults to the frames every input has after its first frame."""
    out = tmp_path / "res.json"
    base, clean = two_versions["base"], two_versions["clean"]
    main(["evaluate", f"{base}@1", f"new={clean}", "--workers", "2", "--cache", str(tmp_path), "--json", str(out)])
    printed = capsys.readouterr().out
    assert "| new |" in printed
    assert "frames 1-5" in printed  # base.mov@1 has 5 frames left, the shortest input
    res = json.loads(out.read_text())
    assert set(res["summary"]) == {"base", "new"}
    assert res["frames"] == [0, 1, 2, 3]  # crawl is measured between consecutive frames of the 5-frame window


@needs_ffmpeg
def test_evaluate_command_hands_each_window_to_evaluate(
    tmp_path: Path, two_versions: dict[str, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that evaluate gets each video's own first frame, the window, the frame size and the region options."""
    metrics = dict.fromkeys((*METRICS, "spikes"), 1.0)
    result = {"summary": {"base": {"all": metrics}, "new": {"all": metrics}}}  # the part of a result the report reads
    calls = _record_calls(monkeypatch, metrics_module, "evaluate", returns=result)
    base, clean = two_versions["base"], two_versions["clean"]
    monkeypatch.chdir(tmp_path)
    maps = np.zeros((9, 4, 4), np.uint8)  # up to map 8, the last one read
    np.savez("maps.npz", P=maps, Hd=maps)
    options = ["--frames", "3", "--regions", "maps.npz", "--region-first", "7", "--cache", str(tmp_path)]
    main(["evaluate", f"{base}@1", f"new={clean}@2", *options])
    [arguments] = calls
    assert arguments == {
        "sources": {"base": Source(base, 1), "new": Source(clean, 2)},
        "n": 3,
        "width": 256,
        "height": 192,
        "cache_dir": str(tmp_path),
        "regions": "maps.npz",
        "region_first": 7,
    }
    assert "frames 1-3" in capsys.readouterr().out  # the report's title names the base's window


@needs_ffmpeg
@pytest.mark.usefixtures("models_stand_in")
def test_identity_command_hands_each_window_to_identity_scores(
    tmp_path: Path, two_versions: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that identity_scores gets each video's own first frame, the window and options; --json saves the scores."""
    scores = {"new": {"mean": 0.9}}
    calls = _record_calls(monkeypatch, identity_module, "identity_scores", returns=scores)
    base, clean, out = two_versions["base"], two_versions["clean"], tmp_path / "identity.json"
    monkeypatch.chdir(tmp_path)
    np.savez("maps.npz", Hd=np.zeros((10, 4, 4), np.uint8))  # up to map 9, the last sampled
    options = ["--frames", "3", "--step", "2", "--regions", "maps.npz", "--region-first", "7", "--json", str(out)]
    main(["identity", f"{base}@1", f"new={clean}@2", *options])
    [arguments] = calls
    assert arguments == {
        "ref": Source(base, 1),
        "versions": {"new": Source(clean, 2)},
        "n": 3,
        "width": 256,
        "height": 192,
        "regions": "maps.npz",
        "region_first": 7,
        "step": 2,
    }
    assert json.loads(out.read_text()) == scores


@needs_ffmpeg
@pytest.mark.parametrize(
    ("present", "missing"),
    [(None, "det_10g.onnx"), (["det_10g.onnx"], "w600k_r50.onnx"), (["w600k_r50.onnx"], "det_10g.onnx")],
    ids=["no-folder", "no-recognizer", "no-detector"],
)
def test_identity_without_the_face_models_says_where_to_put_them(
    present: list[str] | None,
    missing: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that identity without InsightFace's model files stops with a usage error that says where they go.

    The model folder holds the files ``present`` (None: there is no such folder). The usage error names the first
    file missing and the folder, and nothing is scored. Without the check, load_sessions' FileNotFoundError would end
    the command in a traceback.

    """
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "models" / "insightface" / "buffalo_l"
    if present is not None:
        folder.mkdir(parents=True)
        for name in present:
            (folder / name).touch()
    monkeypatch.setenv("COMFYUI_VIDEO_DENOISE_MODELS", str(tmp_path / "models"))
    _probe_stand_in(monkeypatch, {"graded.mov": 12, "new.mov": 12})
    calls = _record_calls(monkeypatch, identity_module, "identity_scores", returns={})
    with pytest.raises(SystemExit) as stop:
        main(["identity", "graded.mov", "new.mov"])
    assert stop.value.code == 2  # argparse's usage error
    message = (
        f"identity needs InsightFace's buffalo_l models, and there is no {missing} in {folder}: put det_10g.onnx and "
        "w600k_r50.onnx from its v0.7 release there (see Models and their terms in the README), or set "
        "COMFYUI_VIDEO_DENOISE_MODELS to the folder that holds insightface/buffalo_l"
    )
    assert f"comfyui-video-denoise identity: error: {message}\n" in capsys.readouterr().err
    assert calls == []


_UNSURE_FACE = (0.6, np.array([10.0, 10.0, 110.0, 110.0]), np.zeros((5, 2)))  # found, but not confident enough


@needs_ffmpeg
@pytest.mark.usefixtures("models_stand_in")
@pytest.mark.parametrize(
    ("faces", "regions", "found"),
    [
        ([], False, "no face found"),
        ([_UNSURE_FACE], False, "no confident, frontal-enough face"),
        ([], True, "no face found"),  # head maps without a head
    ],
    ids=["no-face", "no-confident-face", "no-head-in-the-maps"],
)
def test_identity_on_a_window_without_a_face_is_a_usage_error(
    faces: list[tuple[float, np.ndarray, np.ndarray]],
    regions: bool,
    found: str,
    two_versions: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that a window in which the reference shows no face to score stops identity with a usage error.

    identity_scores runs on the frames, with stand-ins for the face models: a detector that finds ``faces`` in every
    image. The usage error gives identity_scores' message, which starts with ``found``, says how to choose another
    window, and to give head maps unless --regions is given. Without the check, identity_scores' ValueError would end
    the command in a traceback.

    """
    monkeypatch.setattr(identity_module, "load_sessions", lambda models_dir=None, threads=None: (object(), object()))
    monkeypatch.setattr(identity_module, "scrfd", lambda sess, img: faces)
    monkeypatch.chdir(tmp_path)
    options = []
    if regions:
        np.savez("maps.npz", Hd=np.zeros((6, 4, 4), np.uint8))  # a head map for each frame, none showing a head
        options = ["--regions", "maps.npz"]
    ref = two_versions["base"]
    with pytest.raises(SystemExit) as stop:
        main(["identity", str(ref), f"new={two_versions['clean']}", *options])
    assert stop.value.code == 2  # argparse's usage error
    hint = "choose a window that shows a face (@FIRST, --frames, --step)" + ("" if regions else ", or give --regions")
    expected = f"comfyui-video-denoise identity: error: {found} in the sampled frames of {ref}: {hint}\n"
    assert expected in capsys.readouterr().err


@needs_ffmpeg
@pytest.mark.usefixtures("models_stand_in")
def test_identity_shows_another_error_of_the_scorer_as_it_is(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that a ValueError of identity_scores other than a window without a face is not made a usage error.

    Another window would not help, and the traceback shows where the error came from.

    """
    monkeypatch.chdir(tmp_path)
    _probe_stand_in(monkeypatch, {"graded.mov": 12, "new.mov": 12})

    def fail(*args: object, **kwargs: object) -> NoReturn:
        """Fail as a fault inside identity_scores would."""
        raise ValueError("a fault inside identity_scores")

    monkeypatch.setattr(identity_module, "identity_scores", fail)
    with pytest.raises(ValueError, match="a fault inside identity_scores"):
        main(["identity", "graded.mov", "new.mov"])


@needs_ffmpeg
@needs_font
def test_review_writes_a_side_by_side(tmp_path: Path, two_versions: dict[str, Path]) -> None:
    """Check the review command: two panels side by side, the excerpt looped three times."""
    out = tmp_path / "sbs.mp4"
    base, clean = two_versions["base"], two_versions["clean"]
    main(["review", "sbs", f"REFERENCE={base}", f"RESTORED={clean}", "--frames", "6", "--out", str(out)])
    info = probe(out)
    assert (info.width, info.height, info.frames) == (512, 192, 18)


@pytest.fixture
def font_stand_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point COMFYUI_VIDEO_DENOISE_FONT at an empty file, and let ffmpeg list drawtext as builds without it do not.

    Before the layouts, review checks only that the font is a file, and that ffmpeg lists the drawtext filter.

    """
    font = tmp_path / "font.ttf"
    font.touch()
    monkeypatch.setenv("COMFYUI_VIDEO_DENOISE_FONT", str(font))
    _record_calls(monkeypatch, video_module, "ffmpeg_has", returns=True)
    return font


@pytest.fixture
def models_stand_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point COMFYUI_VIDEO_DENOISE_MODELS at a folder with empty files under the names of InsightFace's face models.

    Before identity_scores, identity checks only that the files are there.

    Returns:
        The ``buffalo_l`` folder, which holds the files.

    """
    folder = tmp_path / "models" / "insightface" / "buffalo_l"
    folder.mkdir(parents=True)
    for name in ("det_10g.onnx", "w600k_r50.onnx"):
        (folder / name).touch()
    monkeypatch.setenv("COMFYUI_VIDEO_DENOISE_MODELS", str(tmp_path / "models"))
    return folder


@needs_ffmpeg
@pytest.mark.usefixtures("font_stand_in")
@pytest.mark.parametrize("kind", ["sbs", "ab", "split", "grid"])
def test_review_command_hands_the_panels_to_each_layout(
    tmp_path: Path, two_versions: dict[str, Path], monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """Check that each layout gets every video's label and first frame, the excerpt length and the frame rate."""
    out = tmp_path / "review.mp4"
    layouts = {
        name: _record_calls(monkeypatch, review, name, returns=out) for name in ("side_by_side", "ab", "split", "grid")
    }
    base, clean = two_versions["base"], two_versions["clean"]
    main(["review", kind, f"REFERENCE={base}@1", f"NEW={clean}@2", "--frames", "3", "--out", str(out)])
    ref, new = review.Panel(base, "REFERENCE", 1), review.Panel(clean, "NEW", 2)
    excerpt = {"out": str(out), "n": 3, "fps": "60000/1001"}  # the reference's frame rate
    size = {"width": 256, "height": 192}  # the reference's frame size
    function, expected = {
        "sbs": ("side_by_side", {"panels": [ref, new], **size, **excerpt}),
        "ab": ("ab", {"first": ref, "second": new, **excerpt}),
        "split": ("split", {"first": ref, "second": new, **size, **excerpt}),
        "grid": ("grid", {"panels": [ref, new], **excerpt}),
    }[kind]
    assert [name for name, calls in layouts.items() if calls] == [function]  # that layout and no other
    [arguments] = layouts[function]
    assert arguments == expected


def _odd_copies(two_versions: dict[str, Path]) -> None:
    """Copy the clean version to ``-clip.mov`` and ``clip:1.mov``, and the base to ``-ref.mov`` and ``ref:1.mov``.

    Those are names that ffprobe would take for an option, and ffmpeg and ffprobe for the protocols "clip" and "ref".
    The copies go into the working folder.

    """
    for name, source in (("-clip.mov", "clean"), ("clip:1.mov", "clean"), ("-ref.mov", "base"), ("ref:1.mov", "base")):
        shutil.copyfile(two_versions[source], Path(name))


@needs_ffmpeg
def test_evaluate_reads_videos_whose_names_ffmpeg_would_misread(
    tmp_path: Path, two_versions: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that evaluate measures ``-clip.mov`` and ``clip:1.mov``, however they are given, as it measures the clip.

    ``-clip.mov`` is given as ``./-clip.mov`` and after ``--``, ``clip:1.mov`` as it is and as ``./clip:1.mov``. Without
    ``./``, ffprobe would take the first for an option and the second for the protocol "clip", and evaluate would
    stop with a usage error.

    """
    monkeypatch.chdir(tmp_path)
    _odd_copies(two_versions)

    def results(*videos: str, label: str = "new") -> str:
        """Return evaluate's JSON for ``videos``, with the version's ``label`` as ``new``."""
        main(["evaluate", "--workers", "1", "--cache", "cache", "--json", "res.json", *videos])
        res = json.loads(Path("res.json").read_text())
        relabelled = {
            k: {"new" if lb == label else lb: v for lb, v in part.items()} for k, part in res.items() if k != "frames"
        }
        return json.dumps({**relabelled, "frames": res["frames"]}, sort_keys=True)

    expected = results("base.mov", "new=clean.mov")
    assert results("base.mov", "new=./-clip.mov") == expected
    assert results("--", "-ref.mov", "-clip.mov", label="-clip") == expected
    assert results("ref:1.mov", "new=clip:1.mov") == expected
    assert results("./ref:1.mov", "./clip:1.mov", label="clip:1") == expected


@needs_ffmpeg
@needs_font
def test_review_reads_and_writes_videos_whose_names_ffmpeg_would_misread(
    tmp_path: Path, two_versions: dict[str, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that review reads videos and writes an ``--out`` whose names ffmpeg would misread, as with other names.

    Whole clips, so the reference's sound is looked for too. Each review has the frames of one of the same labels made
    from the clips under their own names. Without ``./``, ffprobe would take ``-clip.mov`` for an option, ffmpeg
    and ffprobe ``clip:1.mov`` and ``r:1.mp4`` for the protocols "clip" and "r", and ffmpeg ``-r.mp4`` for an option.

    """
    monkeypatch.chdir(tmp_path)
    _odd_copies(two_versions)

    def frames(out: str, *videos: str) -> np.ndarray:
        """Write the side-by-side review of ``videos`` to ``out``; return its frames."""
        main(["review", "sbs", f"--out={out}", *videos])
        assert capsys.readouterr().out == f"{Path(out)}\n"
        info = probe(out)
        return read_frames(out, 0, info.frames, info.width, info.height).numpy()

    expected = frames("new.mp4", "REF=base.mov", "NEW=clean.mov")
    assert np.array_equal(frames("./-r.mp4", "REF=./-ref.mov", "NEW=./-clip.mov"), expected)
    assert np.array_equal(frames("-r2.mp4", "REF=ref:1.mov", "NEW=clip:1.mov"), expected)
    assert np.array_equal(frames("r:1.mp4", "REF=./ref:1.mov", "NEW=./clip:1.mov"), expected)
    expected = frames("dash.mp4", "--", "-ref=base.mov", "-clip=clean.mov")  # labelled as the files' names
    assert np.array_equal(frames("r:2.mp4", "--", "-ref.mov", "-clip.mov"), expected)


@needs_ffmpeg
def test_stabilize_reads_and_writes_videos_whose_names_ffmpeg_would_misread(
    tmp_path: Path, two_versions: dict[str, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check stabilize with SRC, REF and OUT named ``-NAME`` or ``NAME:1``: the frames of a run with ordinary names.

    stabilize_video runs on the CPU, with RAFT stood in for (a static camera) and torch reporting a CUDA GPU; each run
    leaves only OUT behind. The checks compare files: an OUT ``./-o.mp4`` that is SRC ``-o.mp4``, and a SRC that is one
    of the files in OUT's segments folder, are refused. Without ``./``, ffprobe would take ``-clip.mov`` for an
    option and ffmpeg and ffprobe ``clip:1.mov`` for the protocol "clip", and the first segment of ``-o.mp4`` and
    ``o:1.mp4`` would fail after RAFT was loaded.

    """
    monkeypatch.chdir(tmp_path)
    _odd_copies(two_versions)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    run = stabilize_video_module.stabilize_video

    def on_the_cpu(*args: Any, **kwargs: Any) -> Path:
        """Run stabilize_video on the CPU with the stand-in for RAFT."""
        return run(*args, **kwargs, device="cpu", raft=ZeroFlowRaft())

    monkeypatch.setattr(stabilize_video_module, "stabilize_video", on_the_cpu)
    # this process's torch threads stay as they are for the tests that follow
    options = ["--cpu-encoder", "--segment", "4", "--radius", "2", "--torch-threads", str(torch.get_num_threads())]

    def frames(*files: str) -> np.ndarray:
        """Stabilize SRC with REF into OUT, ``files``; return OUT's frames."""
        main(["stabilize", *options, *files])
        return read_frames(files[-1], 0, 6, 256, 192).numpy()

    expected = frames("clean.mov", "base.mov", "out.mp4")
    assert np.array_equal(frames("--", "-clip.mov", "-ref.mov", "-o.mp4"), expected)
    assert np.array_equal(frames("./-clip.mov", "./-ref.mov", "./-o2.mp4"), expected)
    assert np.array_equal(frames("clip:1.mov", "ref:1.mov", "o:1.mp4"), expected)
    assert np.array_equal(frames("./clip:1.mov", "./ref:1.mov", "./o:2.mp4"), expected)
    made = ["base.mov", "clean.mov", "-clip.mov", "clip:1.mov", "-ref.mov", "ref:1.mov"]
    outs = ["out.mp4", "-o.mp4", "-o2.mp4", "o:1.mp4", "o:2.mp4"]
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(made + outs)
    Path("-w.segments").mkdir()
    shutil.copyfile("clean.mov", Path("-w.segments/000000-000004.mp4"))
    refused = {
        ("-o.mp4", "-ref.mov", "./-o.mp4"): "argument out: ./-o.mp4 is one of the inputs, which it would replace",
        ("-w.segments/000000-000004.mp4", "-ref.mov", "-w.mp4"): "SRC -w.segments/000000-000004.mp4 is "
        "-w.segments/000000-000004.mp4, one of the files in -w.segments, where the run keeps the segments of OUT "
        "-w.mp4: move it out of that folder, or choose another OUT",
    }
    capsys.readouterr()
    for files, message in refused.items():
        with pytest.raises(SystemExit) as stop:
            main(["stabilize", *options, "--", *files])
        assert stop.value.code == 2  # argparse's usage error
        assert f"comfyui-video-denoise stabilize: error: {message}\n" in capsys.readouterr().err
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([*made, *outs, "-w.segments"])


@needs_ffmpeg
def test_stabilize_refuses_an_out_whose_path_holds_a_line_break_and_hash_or_question_mark(
    tmp_path: Path, two_versions: dict[str, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that an OUT whose path holds a line break (LF or CR) and ``#`` or ``?`` stops stabilize with a usage error.

    The error is one line, and comes before SRC and REF are read and before RAFT is loaded, with every file as it was.
    Without the check, a run whose OUT is ``v.mp4``, a line break and ``#.mp4``, beside a 3-frame video ``v.mp4``,
    would end without an error and with OUT made of ``v.mp4`` once for each of its two segments. An OUT whose path holds
    only a line break, or only ``?``, gives the frames of an ordinary run. stabilize_video runs on the CPU, with RAFT
    stood in for (a static camera) and torch reporting a CUDA GPU.

    """
    monkeypatch.chdir(tmp_path)  # where the two versions are
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    run, read = stabilize_video_module.stabilize_video, video_module.probe
    runs: list[tuple[Any, ...]] = []
    probed: list[str | os.PathLike] = []

    def on_the_cpu(*args: Any, **kwargs: Any) -> Path:
        """Record the run, then run stabilize_video on the CPU with the stand-in for RAFT."""
        runs.append(args)
        return run(*args, **kwargs, device="cpu", raft=ZeroFlowRaft())

    def recorded(path: str | os.PathLike) -> VideoInfo:
        """Record the file the command reads, then read it."""
        probed.append(path)
        return read(path)

    monkeypatch.setattr(stabilize_video_module, "stabilize_video", on_the_cpu)
    monkeypatch.setattr(video_module, "probe", recorded)
    # this process's torch threads stay as they are for the tests that follow
    options = ["--cpu-encoder", "--segment", "4", "--radius", "2", "--torch-threads", str(torch.get_num_threads())]

    def frames(out: str) -> np.ndarray:
        """Stabilize clean.mov with base.mov into ``out``; return OUT's frames."""
        main(["stabilize", *options, "clean.mov", "base.mov", out])
        return read_frames(out, 0, 6, 256, 192).numpy()

    expected = frames("out.mp4")
    pictures = torch.rand(3, 192, 256, 3, generator=torch.Generator().manual_seed(3))
    with SegmentWriter(tmp_path, 256, 192, "60000/1001", 3, 3, encoder=X265_MAIN10, log=lambda m: None) as w:
        for t in range(3):
            w.write(t, pictures[t])
    Path("000000-000003.mp4").rename("v.mp4")
    for folder in ("lf\ndir", "h#dir"):
        Path(folder).mkdir()
    before = {p: p.read_bytes() if p.is_file() else None for p in tmp_path.rglob("*")}
    runs.clear()
    probed.clear()
    capsys.readouterr()
    outs = ["v.mp4\n#.mp4", "a#b\nc.mp4", "q?x\ny.mp4", "a#b\rc.mp4", "a\nb#c.mp4", "lf\ndir/o#1.mp4", "h#dir/o\n1.mp4"]
    for out in outs:
        with pytest.raises(SystemExit) as stop:
            main(["stabilize", *options, "clean.mov", "base.mov", out])
        assert stop.value.code == 2  # argparse's usage error
        message = (
            f"OUT {out!r} has both a line break and '#' or '?' in its path, so the list that joins its segments cannot "
            "name them: choose another OUT"
        )
        assert capsys.readouterr().err.endswith(f"\ncomfyui-video-denoise stabilize: error: {message}\n")
    assert (runs, probed) == ([], [])
    assert {p: p.read_bytes() if p.is_file() else None for p in tmp_path.rglob("*")} == before
    for out in ("n\nl.mp4", "q?l.mp4"):
        assert np.array_equal(frames(out), expected)
    files = ["base.mov", "clean.mov", "out.mp4", "v.mp4", "lf\ndir", "h#dir", "n\nl.mp4", "q?l.mp4"]
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(files)


@needs_ffmpeg
def test_evaluate_measures_a_file_named_file_colon_name_as_that_file(
    tmp_path: Path, two_versions: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that evaluate measures a file literally named ``file:clean.mov``, beside clean.mov, as that file.

    The file is a copy of base.mov. Given as ``file:clean.mov`` and as ``./file:clean.mov``, it gives the results of
    another copy, and its luma cache holds its own luma. Without ``./``, ffmpeg's file protocol would read clean.mov,
    whose luma the cache would keep under the other file's entry.

    """
    monkeypatch.chdir(tmp_path)  # where the two versions are
    shutil.copyfile("base.mov", "copy.mov")
    shutil.copyfile("base.mov", "file:clean.mov")

    def results(version: str) -> str:
        """Return evaluate's JSON for base.mov and ``version``, labelled new."""
        main(["evaluate", "--workers", "1", "--cache", "cache", "--json", "res.json", "base.mov", f"new={version}"])
        return Path("res.json").read_text()

    expected = results("copy.mov")
    assert results("clean.mov") != expected
    for version in ("file:clean.mov", "./file:clean.mov"):
        assert results(version) == expected
    named, copy = (metrics_module.cache_name(Source(Path(name), 0), 6) for name in ("file:clean.mov", "copy.mov"))
    assert np.array_equal(np.load(Path("cache", named)), np.load(Path("cache", copy)))  # the file's own luma


@needs_ffmpeg
def test_evaluate_takes_ffmpegs_spelling_of_a_file(
    tmp_path: Path, two_versions: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that evaluate measures ``file:clean.mov``, where nothing is named so, as clean.mov, and finds its cache."""
    monkeypatch.chdir(tmp_path)  # where the two versions are

    def results(version: str) -> str:
        """Return evaluate's JSON for base.mov and ``version``, labelled new."""
        main(["evaluate", "--workers", "1", "--cache", "cache", "--json", "res.json", "base.mov", f"new={version}"])
        return Path("res.json").read_text()

    expected = results("clean.mov")
    caches = {p.name: p.stat().st_mtime_ns for p in Path("cache").iterdir()}
    assert results("file:clean.mov") == expected
    assert {p.name: p.stat().st_mtime_ns for p in Path("cache").iterdir()} == caches


@needs_ffmpeg
@needs_font
def test_review_reads_and_writes_files_named_file_colon_name_as_those_files(
    tmp_path: Path, two_versions: dict[str, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that review reads a file literally named ``file:clean.mov`` and replaces one named ``file:r.mp4``.

    The first is a copy of base.mov, beside clean.mov; the second is there before the review. Given as
    ``file:clean.mov`` or ``./file:clean.mov``, into ``--out=file:r.mp4``, the review has the frames of the review of
    another copy, and no file ``r.mp4`` is made. Without ``./``, ffmpeg's file protocol would read clean.mov and write
    ``r.mp4``.

    """
    monkeypatch.chdir(tmp_path)  # where the two versions are
    shutil.copyfile("base.mov", "copy.mov")
    shutil.copyfile("base.mov", "file:clean.mov")

    def frames(out: str, version: str) -> np.ndarray:
        """Write the side-by-side review of base.mov and ``version`` to ``out``; return its frames."""
        main(["review", "sbs", f"--out={out}", "REF=base.mov", f"NEW={version}"])
        assert capsys.readouterr().out == f"{out}\n"
        info = probe(out)
        return read_frames(out, 0, info.frames, info.width, info.height).numpy()

    expected = frames("expected.mp4", "copy.mov")
    for version in ("file:clean.mov", "./file:clean.mov"):
        Path("file:r.mp4").write_text("an earlier file\n")
        assert np.array_equal(frames("file:r.mp4", version), expected)
    files = ["base.mov", "clean.mov", "copy.mov", "file:clean.mov", "expected.mp4", "file:r.mp4"]
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(files)


@pytest.mark.parametrize(
    ("command", "videos", "clash"),
    [
        ("evaluate", ["graded.mov", "base.mov"], "base.mov: the label 'base' names the reference; label it"),
        (
            "evaluate",
            ["graded.mov", "run1/out.mov", "run2/out.mov"],
            "run1/out.mov, run2/out.mov share the label 'out'",
        ),
        ("evaluate", ["graded.mov", "a=x.mov", "b=y.mov", "a=z.mov@3"], "x.mov, z.mov share the label 'a'"),
        (
            "identity",
            ["graded.mov", "run1/out.mov", "run2/out.mov"],
            "run1/out.mov, run2/out.mov share the label 'out'",
        ),
    ],
    ids=["evaluate-base", "evaluate-file-names", "evaluate-labels", "identity-file-names"],
)
def test_evaluate_and_identity_stop_on_labels_that_clash(
    command: str,
    videos: list[str],
    clash: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that versions keyed by one label, or by evaluate's "base", stop the command before any file is read."""
    monkeypatch.chdir(tmp_path)  # no file of these names exists
    calls = [
        _record_calls(monkeypatch, video_module, "probe", returns=VideoInfo(64, 64, 6, "25/1")),
        _record_calls(monkeypatch, metrics_module, "evaluate", returns={"summary": {}}),
        _record_calls(monkeypatch, metrics_module, "report", returns=""),
        _record_calls(monkeypatch, identity_module, "identity_scores", returns={}),
    ]
    with pytest.raises(SystemExit) as stop:
        main([command, *videos, "--frames", "3"])
    assert stop.value.code == 2  # argparse's usage error
    assert f"comfyui-video-denoise {command}: error: {clash}" in capsys.readouterr().err
    assert calls == [[], [], [], []]


@needs_ffmpeg
@pytest.mark.parametrize("command", ["evaluate", "identity"])
def test_evaluate_and_identity_stop_on_a_video_of_another_frame_size(
    command: str,
    tmp_path: Path,
    two_versions: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that a version whose frames are not the reference's size stops the command with a usage error naming it."""
    calls = [
        _record_calls(monkeypatch, metrics_module, "evaluate", returns={"summary": {}}),
        _record_calls(monkeypatch, metrics_module, "report", returns=""),
        _record_calls(monkeypatch, identity_module, "identity_scores", returns={}),
    ]
    tall = tmp_path / "tall.mov"
    write_prores(torch.rand(6, 256, 192, 3, generator=torch.Generator().manual_seed(2)), tall, "60000/1001")
    with pytest.raises(SystemExit) as stop:
        main([command, str(two_versions["base"]), f"new={two_versions['clean']}", str(tall), "--frames", "3"])
    assert stop.value.code == 2  # argparse's usage error
    assert (
        f"comfyui-video-denoise {command}: error: {tall}: frames are 192x256, expected 256x192"
        in capsys.readouterr().err
    )
    assert calls == [[], [], []]


@pytest.mark.parametrize(("kind", "count"), [("ab", 1), ("ab", 3), ("split", 1), ("split", 3), ("sbs", 1)])
def test_review_stops_on_a_wrong_number_of_videos(
    kind: str, count: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that ab and split stop unless given two videos, and sbs given one, before any file is read."""
    monkeypatch.chdir(tmp_path)
    probed = _record_calls(monkeypatch, video_module, "probe", returns=VideoInfo(64, 64, 6, "25/1"))
    layouts = [_record_calls(monkeypatch, review, name) for name in ("side_by_side", "ab", "split", "grid")]
    with pytest.raises(SystemExit) as stop:
        main(["review", kind, *[f"v{i}.mov" for i in range(count)], "--out", "review.mp4"])
    assert stop.value.code == 2
    err = capsys.readouterr().err
    assert f"comfyui-video-denoise review: error: {kind} takes" in err
    assert err.rstrip().endswith(f"; got {count}")
    assert (probed, layouts) == ([], [[], [], [], []])


def test_review_refuses_a_negative_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that a negative --frames is a usage error, as in evaluate and identity, before any file is read."""
    monkeypatch.chdir(tmp_path)
    probed = _record_calls(monkeypatch, video_module, "probe", returns=VideoInfo(64, 64, 6, "25/1"))
    layouts = [_record_calls(monkeypatch, review, name) for name in ("side_by_side", "ab", "split", "grid")]
    with pytest.raises(SystemExit) as stop:
        main(["review", "sbs", "ref.mov", "new.mov", "--out", "review.mp4", "--frames", "-1"])
    assert stop.value.code == 2  # argparse's usage error
    expected = "comfyui-video-denoise review: error: argument --frames: '-1' is not an integer of at least 0\n"
    assert expected in capsys.readouterr().err
    assert (probed, layouts) == ([], [[], [], [], []])


@needs_ffmpeg
@pytest.mark.usefixtures("font_stand_in")
@pytest.mark.parametrize(
    ("kind", "videos"), [("sbs", ["ref.mov", "run1/out.mov", "run2/out.mov"]), ("grid", ["ref.mov"])]
)
def test_review_takes_repeated_labels(
    kind: str, videos: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that review captions may repeat, that sbs takes more than two videos and grid takes one."""
    monkeypatch.chdir(tmp_path)
    _record_calls(monkeypatch, video_module, "probe", returns=VideoInfo(64, 64, 6, "25/1"))
    layout = _record_calls(monkeypatch, review, {"sbs": "side_by_side", "grid": "grid"}[kind], returns="review.mp4")
    main(["review", kind, *videos, "--out", "review.mp4"])
    [arguments] = layout
    assert arguments["panels"] == [review.Panel(Path(v), Path(v).stem) for v in videos]


@needs_ffmpeg
@pytest.mark.usefixtures("font_stand_in")
@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["sbs", "graded.mov", "new.mov@12"], "new.mov has 12 frames, too few for a review from frame 12"),
        (["ab", "graded.mov@20", "new.mov"], "graded.mov has 12 frames, too few for a review from frame 20"),
        (["split", "graded.mov@11", "short.mov@5"], "short.mov has 5 frames, too few for a review from frame 5"),
        (
            ["grid", "graded.mov", "a=new.mov@3", "b=new.mov@12"],
            "new.mov has 12 frames, too few for a review from frame 12",
        ),
        (  # an excerpt as well
            ["sbs", "graded.mov", "short.mov@7", "--frames", "2"],
            "short.mov has 5 frames, too few for a review from frame 7",
        ),
    ],
    ids=["sbs", "ab", "split", "grid", "excerpt"],
)
def test_review_refuses_a_first_frame_past_the_end_of_its_file(
    argv: list[str], message: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that an ``@FIRST`` at or past the end of its file is a usage error naming the file, before any review."""
    monkeypatch.chdir(tmp_path)  # no file of these names exists
    probed = _probe_stand_in(monkeypatch, {"graded.mov": 12, "new.mov": 12, "short.mov": 5})
    layouts = [_record_calls(monkeypatch, review, name) for name in ("side_by_side", "ab", "split", "grid")]
    with pytest.raises(SystemExit) as stop:
        main(["review", *argv, "--out", "review.mp4"])
    assert stop.value.code == 2  # argparse's usage error
    assert f"comfyui-video-denoise review: error: {message}\n" in capsys.readouterr().err
    assert layouts == [[], [], [], []]
    assert len(probed) == len(set(probed))  # each file read once


@needs_ffmpeg
@pytest.mark.usefixtures("font_stand_in")
@pytest.mark.parametrize(
    ("argv", "layout", "n"),
    [
        (["sbs", "graded.mov@11", "new.mov@11"], "side_by_side", None),  # the last frame of each
        (["ab", "graded.mov@10", "new.mov", "--frames", "5"], "ab", 5),  # an excerpt that runs past the end
    ],
)
def test_review_takes_a_first_frame_inside_its_file(
    argv: list[str], layout: str, n: int | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that a review from a video's last frame is made, and an excerpt that starts inside it but runs past it."""
    monkeypatch.chdir(tmp_path)  # no file of these names exists
    _probe_stand_in(monkeypatch, {"graded.mov": 12, "new.mov": 12})
    calls = _record_calls(monkeypatch, review, layout, returns="review.mp4")
    main(["review", *argv, "--out", "review.mp4"])
    [arguments] = calls
    assert arguments.get("n") == n


@pytest.mark.parametrize("font", ["no-such-font.ttf", "."], ids=["missing", "folder"])
def test_review_refuses_a_caption_font_that_is_not_a_file(
    font: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that a caption font that is not a file is a usage error naming it, before any video is read."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COMFYUI_VIDEO_DENOISE_FONT", font)
    probed = _record_calls(monkeypatch, video_module, "probe", returns=VideoInfo(64, 48, 6, "25/1"))
    layouts = [_record_calls(monkeypatch, review, name) for name in ("side_by_side", "ab", "split", "grid")]
    with pytest.raises(SystemExit) as stop:
        main(["review", "sbs", "ref.mov", "new.mov", "--out", "review.mp4"])
    assert stop.value.code == 2  # argparse's usage error
    expected = f"error: no caption font file at {font}: set COMFYUI_VIDEO_DENOISE_FONT to a font file\n"
    assert f"comfyui-video-denoise review: {expected}" in capsys.readouterr().err
    assert (probed, layouts) == ([], [[], [], [], []])
    assert list(tmp_path.iterdir()) == []


@pytest.mark.usefixtures("no_home")
def test_review_refuses_a_caption_font_whose_tilde_cannot_be_expanded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that a ``~`` in COMFYUI_VIDEO_DENOISE_FONT with no home directory is a usage error.

    The error comes before any video is read.

    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COMFYUI_VIDEO_DENOISE_FONT", "~/fonts/bold.ttf")
    probed = _record_calls(monkeypatch, video_module, "probe", returns=VideoInfo(64, 48, 6, "25/1"))
    layouts = [_record_calls(monkeypatch, review, name) for name in ("side_by_side", "ab", "split", "grid")]
    with pytest.raises(SystemExit) as stop:
        main(["review", "ab", "ref.mov", "new.mov", "--out", "review.mp4"])
    assert stop.value.code == 2  # argparse's usage error
    reason = "(no home directory, or an unknown user): set COMFYUI_VIDEO_DENOISE_FONT to a full path"
    expected = f"comfyui-video-denoise review: error: cannot expand the ~ in ~/fonts/bold.ttf {reason}\n"
    assert expected in capsys.readouterr().err
    assert (probed, layouts) == ([], [[], [], [], []])
    assert list(tmp_path.iterdir()) == []


def test_review_without_drawtext_is_a_usage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that review stops with a usage error that names the ffmpeg, before any video is read, if it lacks drawtext.

    ffmpeg and ffprobe are shell scripts here, the only programs on the ``PATH``: ffmpeg lists filters as ffmpeg 7.1
    does, drawbox and scale but not drawtext. Without the check, the review would end in a traceback from ffmpeg.

    """
    monkeypatch.chdir(tmp_path)
    filters = (
        " T.C drawbox           V->V       Draw a colored box on the input video.\n"
        " ..C scale             V->V       Scale the input video size and/or convert the image format."
    )
    ffmpeg = _fake_ffmpeg(tmp_path / "bin", filters)
    monkeypatch.setenv("PATH", str(ffmpeg.parent))
    Path("font.ttf").touch()
    monkeypatch.setenv("COMFYUI_VIDEO_DENOISE_FONT", "font.ttf")
    probed = _probe_stand_in(monkeypatch, {"graded.mov": 12, "new.mov": 12})
    layouts = [_record_calls(monkeypatch, review, name) for name in ("side_by_side", "ab", "split", "grid")]
    with pytest.raises(SystemExit) as stop:
        main(["review", "sbs", "graded.mov", "new.mov", "--out", "review.mp4"])
    assert stop.value.code == 2  # argparse's usage error
    expected = (
        f"comfyui-video-denoise review: error: review needs ffmpeg's drawtext filter for its captions, and {ffmpeg} "
        "has none: install an ffmpeg built with it (ffmpeg -filters lists it)\n"
    )
    assert expected in capsys.readouterr().err
    assert (probed, layouts) == ([], [[], [], [], []])


@needs_ffmpeg
@pytest.mark.usefixtures("font_stand_in")
@pytest.mark.parametrize("kind", ["sbs", "ab", "split", "grid"])
def test_review_refuses_a_video_of_another_frame_size(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that a version whose frames are not the reference's size is a usage error naming it, before any layout.

    Each file is read with ffprobe once. Without the check, sbs and ab would fail inside ffmpeg, and split and grid
    would show the wrong part of a larger version.

    """
    monkeypatch.chdir(tmp_path)  # no file of these names exists
    probed = _probe_stand_in(monkeypatch, {"graded.mov": 12, "big.mov": 12}, sizes={"big.mov": (128, 96)})
    layouts = [_record_calls(monkeypatch, review, name) for name in ("side_by_side", "ab", "split", "grid")]
    with pytest.raises(SystemExit) as stop:
        main(["review", kind, "graded.mov", "big.mov", "--out", "review.mp4"])
    assert stop.value.code == 2  # argparse's usage error
    assert (
        "comfyui-video-denoise review: error: big.mov: frames are 128x96, expected 64x48\n" in capsys.readouterr().err
    )
    assert layouts == [[], [], [], []]
    assert probed == ["graded.mov", "big.mov"]


@needs_ffmpeg
@pytest.mark.usefixtures("font_stand_in")
@pytest.mark.parametrize(
    ("reference", "out", "message"),
    [
        ("ref.mp4", "", "the name is empty"),
        ("ref.mp4", "missing/review.mp4", "the folder missing does not exist"),
        ("ref.mp4", "results", "results is a folder"),
        ("ref.mp4", "review.mov", "review.mov does not end in .mp4"),
        ("ref.mp4", "./ref.mp4", "./ref.mp4 is one of the inputs, which it would replace"),
        ("ref.mp4", "file:ref.mp4", "file:ref.mp4 is one of the inputs, which it would replace"),
        ("file:ref.mp4", "ref.mp4", "ref.mp4 is one of the inputs, which it would replace"),
    ],
    ids=["empty", "missing-folder", "a-folder", "mov", "reference", "file-out", "file-reference"],
)
def test_review_refuses_an_out_it_could_not_write_or_that_is_an_input(
    reference: str,
    out: str,
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that --out is an .mp4 in a folder that takes it, and not one of the videos, before any video is read.

    Without the check, the layout's own check would refuse an --out that is one of the videos only after every video was
    read with ffprobe, and in a ValueError traceback. An empty --out is refused too.

    """
    monkeypatch.chdir(tmp_path)
    Path("ref.mp4").write_text("the reference")
    Path("results").mkdir()
    probed = _probe_stand_in(monkeypatch, {reference: 12, "new.mov": 12})
    layouts = [_record_calls(monkeypatch, review, name) for name in ("side_by_side", "ab", "split", "grid")]
    with pytest.raises(SystemExit) as stop:
        main(["review", "sbs", reference, "new.mov", "--out", out])
    assert stop.value.code == 2  # argparse's usage error
    assert f"comfyui-video-denoise review: error: argument --out: {message}\n" in capsys.readouterr().err
    assert (probed, layouts) == ([], [[], [], [], []])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["font.ttf", "ref.mp4", "results"]
    assert Path("ref.mp4").read_text() == "the reference"


def test_install_node_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Check the install-node command on checkouts without a .venv, and that ``--name`` names the node folder."""
    (tmp_path / "main.py").write_text("")
    main(["install-node", "--comfyui", str(tmp_path)])
    loader = tmp_path / "custom_nodes" / "comfyui-video-denoise" / "__init__.py"
    advice = "no .venv in the checkout: make sure ComfyUI's Python can `import comfyui_video_denoise`"
    assert capsys.readouterr().out == f"wrote {loader}\n{advice}\n"  # and nothing about a Python it cannot run
    other = tmp_path / "other"  # a second checkout
    other.mkdir()
    (other / "main.py").write_text("")
    main(["install-node", "--comfyui", str(other), "--name", "restore-nodes"])
    assert (other / "custom_nodes" / "restore-nodes" / "__init__.py").exists()
    assert not (other / "custom_nodes" / "comfyui-video-denoise").exists()


@pytest.mark.parametrize("root_set", [False, True], ids=["home", "comfyui-root"])
def test_install_node_without_a_checkout_at_the_default_says_how_to_give_one(
    root_set: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that install-node stops with a usage error that says how to give the checkout, where there is none.

    Without --comfyui, the checkout is COMFYUI_ROOT, else ``~/ComfyUI`` under the HOME set here, and the folder does
    not exist, as on a first run; the usage error says to pass --comfyui or set COMFYUI_ROOT. A folder given with
    --comfyui is only named. Nothing is written. Without the check, the installer's FileNotFoundError would end the
    command in a traceback.

    """
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.delenv("COMFYUI_ROOT", raising=False)
    root = tmp_path / "ComfyUI"  # the default, ~/ComfyUI
    if root_set:
        root = tmp_path / "comfy"
        monkeypatch.setenv("COMFYUI_ROOT", str(root))
    with pytest.raises(SystemExit) as stop:
        main(["install-node"])
    assert stop.value.code == 2  # argparse's usage error
    hint = "pass --comfyui with the ComfyUI checkout (the folder with main.py), or set COMFYUI_ROOT to it"
    missing = "does not look like a ComfyUI checkout (no main.py)"
    assert f"comfyui-video-denoise install-node: error: {root} {missing}: {hint}\n" in capsys.readouterr().err
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(SystemExit) as stop:
        main(["install-node", "--comfyui", str(other)])
    assert stop.value.code == 2
    assert f"comfyui-video-denoise install-node: error: {other} {missing}\n" in capsys.readouterr().err
    assert list(tmp_path.rglob("*")) == [other]


@pytest.mark.parametrize("loader", [b"# someone else's node\n", b"# caf\xe9 node\n"], ids=["utf-8", "latin-1"])
@pytest.mark.parametrize("given", [True, False], ids=["comfyui", "default"])
def test_install_node_refuses_a_node_folder_it_did_not_write(
    given: bool, loader: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that a node folder something else wrote stops install-node with a usage error, and is left as it is.

    The folder's ``__init__.py`` is ``loader``, also in an encoding other than UTF-8. The checkout is given with
    --comfyui, or is the default, COMFYUI_ROOT; either way the usage error only says to move the folder away. Without
    the check, the installer's FileExistsError would end the command in a traceback, whatever the loader's encoding.

    """
    (tmp_path / "main.py").write_text("")
    node = tmp_path / "custom_nodes" / "comfyui-video-denoise"
    node.mkdir(parents=True)
    (node / "__init__.py").write_bytes(loader)
    monkeypatch.setenv("COMFYUI_ROOT", str(tmp_path))
    with pytest.raises(SystemExit) as stop:
        main(["install-node", *(["--comfyui", str(tmp_path)] if given else [])])
    assert stop.value.code == 2  # argparse's usage error
    message = f"{node} exists and was not written by this installer; move it away first"
    assert f"comfyui-video-denoise install-node: error: {message}\n" in capsys.readouterr().err
    assert (node / "__init__.py").read_bytes() == loader


@pytest.mark.parametrize(
    ("script", "mode", "reason"),
    [("#!/nonexistent/interpreter\n", 0o755, "No such file or directory"), ("#!/bin/sh\n", 0o644, "Permission denied")],
    ids=["no-interpreter", "not-executable"],
)
def test_install_node_says_when_it_cannot_run_the_checkouts_python(
    script: str,
    mode: int,
    reason: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Check that a .venv Python that cannot be run is reported after the loader is written, not as a usage error.

    The checkout is the default one, COMFYUI_ROOT, and it is right: install-node writes the loader, says that it cannot
    run the checkout's Python and why, and ends normally, without the hint to give another checkout. Without the check,
    the OSError of starting it would end the command in a usage error, with that hint where the interpreter is missing.

    """
    (tmp_path / "main.py").write_text("")
    py = tmp_path / ".venv" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text(script)
    py.chmod(mode)
    monkeypatch.setenv("COMFYUI_ROOT", str(tmp_path))
    main(["install-node"])
    init = tmp_path / "custom_nodes" / "comfyui-video-denoise" / "__init__.py"
    expected = (
        f"wrote {init}\ncannot run {py} ({reason}): make sure ComfyUI's Python can `import comfyui_video_denoise`\n"
    )
    assert capsys.readouterr().out == expected


def test_install_node_reports_a_folder_it_cannot_write_to(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Check that a custom_nodes folder this user may not write to stops install-node with a usage error naming it.

    Without the check, the PermissionError would end the command in a traceback.

    """
    if os.name != "posix" or os.geteuid() == 0:
        pytest.skip("needs a folder this user cannot write to: POSIX permissions, and not the superuser")
    (tmp_path / "main.py").write_text("")
    nodes = tmp_path / "custom_nodes"
    nodes.mkdir(mode=0o555)
    try:
        with pytest.raises(SystemExit) as stop:
            main(["install-node", "--comfyui", str(tmp_path)])
    finally:
        nodes.chmod(0o755)  # so that the folder can be cleared away
    assert stop.value.code == 2  # argparse's usage error
    expected = (
        "comfyui-video-denoise install-node: error: [Errno 13] Permission denied: "
        f"'{nodes / 'comfyui-video-denoise'}'\n"
    )
    assert expected in capsys.readouterr().err
    assert list(nodes.iterdir()) == []


def test_install_node_refuses_a_name_that_is_not_one_folder_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Check that a --name that would put the loader outside custom_nodes is a usage error, and nothing is written.

    Without the check, install_node's own check_name would end the command in a ValueError traceback.

    """
    (tmp_path / "main.py").write_text("")
    with pytest.raises(SystemExit) as stop:
        main(["install-node", "--comfyui", str(tmp_path), "--name", "../escape"])
    assert stop.value.code == 2  # argparse's usage error
    message = "'../escape' is not a folder name: give one name, without / or \\, for the folder in custom_nodes"
    assert f"comfyui-video-denoise install-node: error: argument --name: {message}\n" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == [tmp_path / "main.py"]
