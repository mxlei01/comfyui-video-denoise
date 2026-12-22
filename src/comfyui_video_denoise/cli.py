"""The ``comfyui-video-denoise`` command.

Videos are given as ``[LABEL=]PATH[@FIRST]``: an optional label (default: the file name without extension) and
the frame in the file where the compared window starts (default 0). evaluate and identity name each version's results
by its label, so their versions need labels of their own (and evaluate keeps "base" for the reference). Examples::

    comfyui-video-denoise stabilize restored.mov graded.mov stabilized.mp4
    comfyui-video-denoise evaluate graded.mov@120 restored.mov@120 stable=stabilized.mp4@120 --frames 60
    comfyui-video-denoise identity graded.mov@120 restored.mov@120 stable=stabilized.mp4@120 --frames 60
    comfyui-video-denoise review sbs REFERENCE=graded.mov@120 STABILIZED=stabilized.mp4@120 --frames 60 --out sbs.mp4
    comfyui-video-denoise install-node --comfyui /path/to/ComfyUI
"""

import argparse
import importlib.util
import json
import math
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING

from . import __version__, config

if TYPE_CHECKING:
    from .video import VideoInfo


def parse_video(spec: str) -> tuple[str, Path, int]:
    """Split ``[LABEL=]PATH[@FIRST]`` into (label, path, first frame).

    A spec that names an existing file, with or without its ``@FIRST``, is a path: an ``=`` in it is part of the name.

    """
    label = None
    head, eq, tail = spec.partition("=")
    if eq and "/" not in head and not any(Path(s).exists() for s in (spec, re.sub(r"@\d+$", "", spec))):
        label, spec = head, tail
    first = 0
    m = re.match(r"^(.*)@(\d+)$", spec)
    if m and not Path(spec).exists():
        spec, first = m[1], int(m[2])
    path = Path(spec)
    return label or path.stem, path, first


def _probe(args: argparse.Namespace, specs: list[tuple[str, Path, int]]) -> dict[Path, "VideoInfo"]:
    """Return each video's size, length and rate, by path, each file read with ffprobe once.

    Stop with a usage error that names the first file ffprobe cannot read, with ffprobe's reason, or that has no video
    stream.

    Args:
        args: the parsed command line; its ``parser`` reports the error.
        specs: the videos, the reference first.

    """
    from .video import probe

    infos = {}
    for path in dict.fromkeys(p for _, p, _ in specs):
        try:
            infos[path] = probe(path)
        except ValueError as e:
            args.parser.error(str(e))
    return infos


def _check_sizes(
    args: argparse.Namespace, specs: list[tuple[str, Path, int]], infos: dict[Path, "VideoInfo"], n: int | None
) -> None:
    """Stop with a usage error naming the first video whose frames are not the reference's size.

    Given a window of ``n`` frames, stop too at the first that does not have them from its first frame.

    Args:
        args: the parsed command line; its ``parser`` reports the error.
        specs: the videos, the reference first.
        infos: each file's size and length, from :func:`_probe`.
        n: the window's frames; None checks the sizes only.

    """
    from .metrics import Source, check_sizes

    ref = infos[specs[0][1]]
    try:
        check_sizes([Source(p, first) for _, p, first in specs], ref.width, ref.height, n, infos)
    except ValueError as e:
        args.parser.error(str(e))


def _window(args: argparse.Namespace, specs: list[tuple[str, Path, int]], least: int) -> tuple["VideoInfo", int]:
    """Return the reference's size, length and rate, and the window length; stop with a usage error on a bad window.

    The window is ``--frames``, or else the longest that every video can supply from its first frame, but at least
    ``least`` frames. Each file is read with ffprobe once. The usage error names the first video ffprobe cannot read,
    else the first whose frames are not the reference's size, else the first that does not have the window's frames
    from its first frame.

    Args:
        args: the parsed command line; its ``parser`` reports the error.
        specs: the videos, the reference first.
        least: the fewest frames the command can measure.

    """
    infos = _probe(args, specs)
    n = args.frames or max(least, min(infos[p].frames - first for _, p, first in specs))
    _check_sizes(args, specs, infos, n)
    return infos[specs[0][1]], n


def _check_regions(args: argparse.Namespace, keys: Iterable[str], frames: Iterable[int]) -> None:
    """Stop with a usage error unless ``--regions`` holds a map in each of the arrays ``keys`` for every frame read."""
    from .metrics import check_region_maps

    try:
        check_region_maps(args.regions, keys, frames)
    except (OSError, ValueError) as e:
        args.parser.error(f"argument --regions: {e}")


def _check_output(
    args: argparse.Namespace,
    option: str,
    file: str | None,
    inputs: Iterable[str | os.PathLike],
    suffix: str | None = None,
) -> None:
    """Stop with a usage error if the output ``file`` could not be written or would replace an input, before any work.

    The file needs a name, a folder that exists and that a file can be made in, and a name that is not a folder's or
    a read-only file's. The folder is tried with a temporary file, which is gone again at once. Then the name must end
    in ``suffix``, given one, and must not be one of ``inputs`` under any spelling (see
    :func:`~comfyui_video_denoise.video.check_output`).

    Args:
        args: the parsed command line; its ``parser`` reports the error.
        option: the option or argument that names the file, as the usage error names it (``--json``, ``out``).
        file: the output file; None (an option not given) is not checked.
        inputs: the files the command reads.
        suffix: the ending the name must have, such as ``.mp4``; None takes any.

    """
    from .video import check_output

    if file is None:
        return
    if not file:  # as an unset shell variable in quotes gives
        args.parser.error(f"argument {option}: the name is empty")
    path = Path(file)
    folder = path.parent
    problem = None
    try:
        if not folder.exists():
            problem = f"the folder {folder} does not exist"
        elif not folder.is_dir():
            problem = f"{folder} is not a folder"
        elif path.is_dir():
            problem = f"{path} is a folder"
        elif path.exists() and not os.access(path, os.W_OK):
            problem = f"{path} cannot be written to"
        else:
            with tempfile.TemporaryFile(dir=folder):
                pass
    except OSError:  # no permission to look into the folder, or to make a file in it
        problem = f"the folder {folder} cannot be written to"
    if problem is None:
        try:
            check_output(file, inputs, suffix=suffix)
        except ValueError as e:
            problem = str(e)
    if problem is not None:
        args.parser.error(f"argument {option}: {problem}")


def _check_labels(args: argparse.Namespace, specs: list[tuple[str, Path, int]], reserved: str | None = None) -> None:
    """Stop with a usage error unless every video has a label of its own, as the results are keyed by label.

    Args:
        args: the parsed command line; its ``parser`` reports the error.
        specs: the videos whose results are keyed by their labels.
        reserved: a label that names another row (evaluate's "base", the reference), which no video may take.

    """
    paths: dict[str, list[str]] = {}
    for label, path, _ in specs:
        paths.setdefault(label, []).append(str(path))
    for label, clash in paths.items():
        if label == reserved:
            args.parser.error(f"{', '.join(clash)}: the label {label!r} names the reference; label it with LABEL=PATH")
        if len(clash) > 1:
            args.parser.error(f"{', '.join(clash)} share the label {label!r}; label them with LABEL=PATH")


_FLOW_SCALES = (0.25, 1.0)  # the flow_scale values the ComfyUI node takes, ends included


def _flow_scale(text: str) -> float:
    """Parse ``--flow-scale``: a number from 0.25 to 1, the range the ComfyUI node takes."""
    lo, hi = _FLOW_SCALES
    try:
        value = float(text)
    except ValueError:
        value = None
    if value is None or not lo <= value <= hi:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number from {lo:g} to {hi:g}")
    return value


# The least sigma stabilize_video takes: 2*sigma*sigma is then the smallest normal single-precision number, 2**-126.
_LEAST_SIGMA = math.sqrt(2.0**-126 / 2)


def _sigma(text: str) -> float:
    """Parse ``--sigma``: a finite number above 0, too large for ``2*sigma*sigma`` to underflow in single precision."""
    try:
        value = float(text)
    except ValueError:
        value = None
    if value is None or not 0 < value < math.inf:  # NaN fails both comparisons
        raise argparse.ArgumentTypeError(f"{text!r} is not a finite number above 0")
    if value < _LEAST_SIGMA:
        raise argparse.ArgumentTypeError(
            f"{text!r} is too small: below about {_LEAST_SIGMA:.2g}, 2*sigma*sigma underflows in single precision and "
            "the weights can come out NaN, which makes the frames black"
        )
    return value


def _integer(least: int) -> Callable[[str], int]:
    """Return the parser of an option that takes an integer of at least ``least``."""

    def parse(text: str) -> int:
        """Parse an integer of at least ``least``."""
        try:
            value = int(text)
        except ValueError:
            value = None
        if value is None or value < least:
            raise argparse.ArgumentTypeError(f"{text!r} is not an integer of at least {least}")
        return value

    return parse


def _path(text: str) -> str:
    """Parse a path option, with a leading ``~`` expanded: shells do not expand it after ``=``, as in ``--json=~/r``.

    A value without a leading ``~`` is kept as written.

    Raises:
        argparse.ArgumentTypeError: if the ``~`` cannot be expanded (no home directory, or an unknown user).

    """
    if not text.startswith("~"):
        return text
    try:
        return str(Path(text).expanduser())
    except RuntimeError:
        reason = "no home directory, or an unknown user"
        raise argparse.ArgumentTypeError(f"cannot expand the ~ in {text} ({reason}): give a full path") from None


def _node_name(text: str) -> str:
    """Parse install-node's ``--name``: one folder name, which ComfyUI loads from ``custom_nodes``."""
    from .install import check_name

    try:
        check_name(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None
    return text


def _check_extra(args: argparse.Namespace, extra: str, modules: Iterable[str]) -> None:
    """Stop with a usage error that names the extra to install if a module the command needs from it is missing.

    A base install has none of the extras' modules, and the command would otherwise end in a traceback that does not
    say what to install. The modules are only looked for, not imported.

    Args:
        args: the parsed command line; its ``parser`` reports the error, and ``cmd`` names the command.
        extra: the extra that installs the modules.
        modules: the modules the command imports from that extra.

    """
    for module in modules:
        if importlib.util.find_spec(module) is None:
            package = f'"comfyui-video-denoise[{extra}]"'
            args.parser.error(
                f"{args.cmd} needs the {extra} extra, and there is no module named {module!r}: "
                f"pip install {package}, or uv add {package} in a uv project"
            )


def _default(args: argparse.Namespace, location: Callable[[], Path]) -> Path:
    """Return a default location from ``config``; stop with a usage error if it cannot be worked out.

    It cannot be when its ``~`` cannot be expanded (no home directory, or an unknown user); the usage error names
    the variable to set to a full path. The command would otherwise end in a traceback where it first needs the
    location.

    Args:
        args: the parsed command line; its ``parser`` reports the error.
        location: the ``config`` function that gives the location, such as ``config.cache_dir``.

    """
    parser: argparse.ArgumentParser = args.parser
    try:
        return location()
    except RuntimeError as e:
        parser.error(str(e))


def _check_ffmpeg(args: argparse.Namespace) -> None:
    """Stop with a usage error that names what is missing unless ffmpeg and ffprobe are on the ``PATH``.

    Every command that reads or writes video runs them, and would otherwise end in a FileNotFoundError traceback where
    it first runs one of them.

    Args:
        args: the parsed command line; its ``parser`` reports the error, and its ``cmd`` names the command.

    """
    missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if missing:
        args.parser.error(
            f"{args.cmd} needs ffmpeg and ffprobe on the PATH, and there is no {' and no '.join(missing)}: install "
            "ffmpeg 5.1 or newer"
        )


def cmd_stabilize(args: argparse.Namespace) -> None:
    """Run the whole-file, resumable stabilizer; stop with a usage error first if it could not run or finish.

    Before anything is read or written, or RAFT's weights downloaded, it checks that torch finds a CUDA GPU, that the
    folder of RAFT's weights can be worked out, that ffmpeg and ffprobe are on the ``PATH`` and ffmpeg has the
    encoder, OUT (see :func:`_check_output`), that the list joining OUT's segments can name them, and that SRC and REF
    are apart from the files the run keeps next to OUT (see
    :func:`~comfyui_video_denoise.stabilize_video.check_working_files`); then that SRC and REF can be read and have one
    frame size and length.

    """
    import torch

    if not torch.cuda.is_available():  # before anything is read or written, or RAFT's weights downloaded
        args.parser.error(
            "stabilize needs a CUDA GPU, and torch finds none (torch.cuda.is_available() is False, as on a machine "
            "without an NVIDIA GPU, with a driver too old for torch's CUDA build, or with a build of torch without "
            "CUDA)"
        )
    _default(args, config.raft_dir)  # where stabilize_video loads RAFT from, once it has written its first files
    from .stabilize_video import check_inputs, check_working_files, stabilize_video
    from .video import NVENC_HEVC, X265_MAIN10, ffmpeg_has, probe

    _check_ffmpeg(args)
    encoder = X265_MAIN10 if args.cpu_encoder else NVENC_HEVC
    codec = encoder[encoder.index("-c:v") + 1]
    if not ffmpeg_has("encoders", codec):  # else the first segment fails, after RAFT has been loaded
        need, fix = "stabilize's default encoder", "use an ffmpeg built with NVENC, or pass --cpu-encoder for libx265"
        if args.cpu_encoder:
            need, fix = "stabilize --cpu-encoder", "use an ffmpeg built with libx265"
        args.parser.error(f"{need} needs ffmpeg's {codec}, and {shutil.which('ffmpeg')} has none: {fix}")
    _check_output(args, "out", args.out, (args.src, args.ref), suffix=".mp4")
    try:
        check_working_files(args.src, args.ref, args.out)
        check_inputs(probe(args.src), probe(args.ref))
    except ValueError as e:
        args.parser.error(str(e))
    stabilize_video(
        args.src,
        args.ref,
        args.out,
        radius=args.radius,
        sigma=args.sigma,
        flow_scale=args.flow_scale,
        segment=args.segment,
        max_frames=args.max_frames,
        torch_threads=args.torch_threads,
        encoder=encoder,
    )


def cmd_evaluate(args: argparse.Namespace) -> None:
    """Print the noise and detail metrics of every video against the first one, under the versions' labels."""
    from .metrics import Source, evaluate, report

    _check_extra(args, "metrics", ("cv2",))  # which the measuring processes import, after decoding every video
    specs = [parse_video(s) for s in args.videos]
    _check_labels(args, specs[1:], reserved="base")
    inputs = [p for _, p, _ in specs] + ([args.regions] if args.regions else [])
    _check_output(args, "--json", args.json or None, inputs)  # an empty --json is as none: no file is written
    if args.frames == 1:
        args.parser.error("argument --frames: evaluate measures frame pairs, so the window needs at least 2 frames")
    _check_ffmpeg(args)
    info, n = _window(args, specs, least=2)
    if args.regions:  # one map per frame pair
        _check_regions(args, ("P", "Hd"), range(args.region_first, args.region_first + n - 1))
    cache_dir = args.cache or _default(args, config.cache_dir)
    if os.path.exists(cache_dir) and not os.path.isdir(cache_dir):  # else a decoding process fails to make it
        if args.cache:
            args.parser.error(f"argument --cache: {cache_dir} is not a folder")
        args.parser.error(
            f"the default cache {cache_dir} is not a folder: set COMFYUI_VIDEO_DENOISE_CACHE to a folder, "
            "or pass --cache"
        )
    sources = {"base": Source(specs[0][1], specs[0][2])}
    sources.update({label: Source(p, first) for label, p, first in specs[1:]})
    res = evaluate(
        sources,
        n=n,
        width=info.width,
        height=info.height,
        cache_dir=cache_dir,
        regions=args.regions,
        region_first=args.region_first,
        workers=args.workers,
    )
    try:  # the JSON first, so that the measurements are kept whatever happens to the report
        if args.json:
            Path(args.json).write_text(json.dumps(res))
    finally:  # and the report even when the JSON cannot be written; that error still ends the command
        print(report(res["summary"], f"Metrics: {specs[0][1].name} frames {specs[0][2]}-{specs[0][2] + n - 1}"))


def cmd_identity(args: argparse.Namespace) -> None:
    """Score the ArcFace face similarity of every video against the first one, under the versions' labels.

    After the window and the region maps, and before any frame is decoded, it checks that the folder of the face
    models can be worked out and holds both. A window in which the reference shows no face it can score is a usage
    error that says how to choose another.

    """
    from .identity import MODEL_FILES, NoFaceError, identity_scores
    from .metrics import Source

    _check_extra(args, "identity", ("cv2", "onnxruntime"))
    if len(args.videos) < 2:
        args.parser.error(f"identity takes at least two videos, the reference and a version; got {len(args.videos)}")
    specs = [parse_video(s) for s in args.videos]
    _check_labels(args, specs[1:])
    inputs = [p for _, p, _ in specs] + ([args.regions] if args.regions else [])
    _check_output(args, "--json", args.json or None, inputs)  # an empty --json is as none: no file is written
    _check_ffmpeg(args)
    info, n = _window(args, specs, least=1)
    if args.regions:  # the maps of the sampled frames
        _check_regions(args, ("Hd",), range(args.region_first, args.region_first + n, args.step))
    models = _default(args, config.insightface_dir)  # the folder identity_scores loads the face models from
    for name in MODEL_FILES:
        if not (models / name).is_file():
            args.parser.error(
                f"identity needs InsightFace's buffalo_l models, and there is no {name} in {models}: put det_10g.onnx "
                "and w600k_r50.onnx from its v0.7 release there (see Models and their terms in the README), or set "
                "COMFYUI_VIDEO_DENOISE_MODELS to the folder that holds insightface/buffalo_l"
            )
    try:
        res = identity_scores(
            Source(specs[0][1], specs[0][2]),
            {lb: Source(p, f) for lb, p, f in specs[1:]},
            n=n,
            width=info.width,
            height=info.height,
            regions=args.regions,
            region_first=args.region_first,
            step=args.step,
        )
    except NoFaceError as e:  # the window's doing; any other error is not, and ends in its traceback
        hint = "choose a window that shows a face (@FIRST, --frames, --step)"
        args.parser.error(f"{e}: {hint}" if args.regions else f"{e}: {hint}, or give --regions")
    if args.json:
        Path(args.json).write_text(json.dumps(res))


def _check_first_frames(
    args: argparse.Namespace, specs: list[tuple[str, Path, int]], infos: dict[Path, "VideoInfo"]
) -> None:
    """Stop with a usage error naming the first video whose ``@FIRST`` is at or past the end of its file.

    An excerpt that starts inside its file but runs past its end is not an error: it plays what there is.

    Args:
        args: the parsed command line; its ``parser`` reports the error.
        specs: the videos, the reference first.
        infos: each file's length, from :func:`_probe`.

    """
    for _, path, first in specs:
        if first and first >= infos[path].frames:
            args.parser.error(f"{path} has {infos[path].frames} frames, too few for a review from frame {first}")


def cmd_review(args: argparse.Namespace) -> None:
    """Make a review video in which the first video is the reference panel (ab, split: two videos; sbs: two or more).

    Before any video is read, it checks the caption font, that ffmpeg and ffprobe are on the ``PATH`` and ffmpeg has
    the drawtext filter, and ``--out`` (see :func:`_check_output`). Then it reads every video with ffprobe once, and
    checks that each has the reference's frame size and its ``@FIRST`` frame.

    """
    from . import review
    from .video import ffmpeg_has

    if args.kind in ("ab", "split") and len(args.videos) != 2:
        args.parser.error(f"{args.kind} takes exactly two videos, the reference and a version; got {len(args.videos)}")
    if args.kind == "sbs" and len(args.videos) < 2:
        args.parser.error(f"sbs takes at least two videos, the reference and a version; got {len(args.videos)}")
    try:  # the caption font, before any video is read
        review.font_file()
    except (FileNotFoundError, RuntimeError) as e:
        args.parser.error(str(e))
    _check_ffmpeg(args)
    if not ffmpeg_has("filters", "drawtext"):  # which draws the captions
        args.parser.error(
            f"review needs ffmpeg's drawtext filter for its captions, and {shutil.which('ffmpeg')} has none: install "
            "an ffmpeg built with it (ffmpeg -filters lists it)"
        )
    specs = [parse_video(s) for s in args.videos]
    _check_output(args, "--out", args.out, [p for _, p, _ in specs], suffix=".mp4")
    infos = _probe(args, specs)
    _check_sizes(args, specs, infos, None)
    _check_first_frames(args, specs, infos)
    info = infos[specs[0][1]]
    panels = [review.Panel(p, label, first) for label, p, first in specs]
    n = args.frames or None
    if args.kind == "sbs":
        out = review.side_by_side(panels, args.out, width=info.width, height=info.height, n=n, fps=info.fps)
    elif args.kind == "ab":
        out = review.ab(panels[0], panels[1], args.out, n=n, fps=info.fps)
    elif args.kind == "split":
        out = review.split(panels[0], panels[1], args.out, width=info.width, height=info.height, n=n, fps=info.fps)
    else:
        out = review.grid(panels, args.out, n=n, fps=info.fps)
    print(out)


def cmd_install_node(args: argparse.Namespace) -> None:
    """Install the ComfyUI loader; stop with a usage error when no checkout is given and there is no default.

    install_node's errors (no ComfyUI checkout there, a node folder it did not write, a folder it cannot write to)
    are usage errors too. When the checkout is the default one, a missing checkout adds how to give another.

    """
    from .install import install_node

    if args.comfyui is None:  # see _default_checkout
        args.parser.error(
            "the default ComfyUI checkout cannot be worked out (its ~ cannot be expanded): pass --comfyui or set "
            "COMFYUI_ROOT to a full path"
        )
    try:
        msgs = install_node(args.comfyui, name=args.name)
    except OSError as e:  # the name is checked as --name is parsed
        hint = ""
        # the default checkout, from COMFYUI_ROOT or ~/ComfyUI, or the same folder given with --comfyui
        if isinstance(e, FileNotFoundError) and args.comfyui == args.parser.get_default("comfyui"):
            hint = ": pass --comfyui with the ComfyUI checkout (the folder with main.py), or set COMFYUI_ROOT to it"
        args.parser.error(f"{e}{hint}")
    for msg in msgs:
        print(msg)


def _default_checkout() -> str | None:
    """Return the checkout install-node uses without ``--comfyui``, or None when its ``~`` cannot be expanded.

    Every command builds the parser, so a default that cannot be worked out (no home directory) must not stop the
    others; install-node then asks for ``--comfyui``.

    """
    try:
        return str(config.comfyui_root())
    except RuntimeError:
        return None


def _plain(doc: str) -> str:
    """Return a docstring as plain text for the terminal: names without their double backquotes, ``::`` as ``:``."""
    return re.sub(r"``(.*?)``", r"\1", doc).replace("::\n", ":\n")


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser (exposed for tests and documentation)."""
    ap = argparse.ArgumentParser(
        prog="comfyui-video-denoise",
        description=__doc__ and _plain(__doc__),  # no docstring when Python runs with -OO
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--version", action="version", version=f"comfyui-video-denoise {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("stabilize", help="stabilize a whole file (streaming, resumable, GPU)")
    p.add_argument("src", help="the version to stabilize, e.g. a noise-reduced render")
    p.add_argument("ref", help="the original it was made from: motion is read from it and its audio is copied")
    p.add_argument("out", help="output .mp4 (HEVC Main 10)")
    p.add_argument("--radius", type=_integer(1), default=6, help="neighbours on each side (default 6)")
    p.add_argument("--sigma", type=_sigma, default=3.0, help="mismatch tolerance in 8-bit levels (default 3)")
    p.add_argument(
        "--flow-scale",
        type=_flow_scale,
        default=0.5,
        help="resolution RAFT runs at, relative to the frames, from 0.25 to 1 (default 0.5): lower is faster and "
        "needs less GPU memory, higher follows the motion more precisely",
    )
    p.add_argument("--segment", type=_integer(1), default=600, help="frames per resumable segment (default 600)")
    p.add_argument(
        "--max-frames", type=_integer(0), default=0, help="test on the first N frames (default 0: every frame)"
    )
    p.add_argument(
        "--torch-threads", type=_integer(1), default=4, help="torch CPU threads (default 4; the CPU only feeds the GPU)"
    )
    p.add_argument("--cpu-encoder", action="store_true", help="encode with libx265 instead of NVENC")
    p.set_defaults(func=cmd_stabilize, parser=p)

    for name, fn, hlp in (
        ("evaluate", cmd_evaluate, "noise/detail metrics against the first video"),
        ("identity", cmd_identity, "ArcFace face similarity against the first video"),
    ):
        p = sub.add_parser(name, help=hlp)
        p.add_argument("videos", nargs="+", help="[LABEL=]PATH[@FIRST]; the first one is the reference")
        p.add_argument(
            "--frames",
            type=_integer(0),
            default=0,
            help="window length (default 0: the longest that every video has from its @FIRST)",
        )
        maps = "person (P) and head (Hd) maps" if name == "evaluate" else "head (Hd) maps"
        p.add_argument("--regions", type=_path, help=f".npz with {maps} per clip frame, from 0 to 255")
        p.add_argument(
            "--region-first",
            type=_integer(0),
            default=0,
            help="number of the map of the window's first frame (default 0, also where the videos start at an @FIRST)",
        )
        p.add_argument("--json", type=_path, help="also write the results to this JSON file")
        if name == "evaluate":
            p.add_argument(
                "--cache",
                type=_path,
                help="luma decode cache folder (default: COMFYUI_VIDEO_DENOISE_CACHE, else "
                "<ComfyUI>/output/video_denoise_cache)",
            )
            p.add_argument(
                "--workers",
                type=_integer(0),
                default=0,
                help="measuring processes (default: a quarter of the CPUs it may use, at most 48)",
            )
        else:
            p.add_argument("--step", type=_integer(1), default=1, help="use every N-th frame")
        p.set_defaults(func=fn, parser=p)

    p = sub.add_parser("review", help="review videos for people (the first video is the reference)")
    p.add_argument("kind", choices=["sbs", "ab", "split", "grid"])
    p.add_argument(
        "videos", nargs="+", help="[LABEL=]PATH[@FIRST]; the first is the reference (ab, split: two; sbs: two or more)"
    )
    p.add_argument("--out", type=_path, required=True, help="output .mp4")
    p.add_argument("--frames", type=_integer(0), default=0, help="excerpt length (looped, silent); 0 = whole clips")
    p.set_defaults(func=cmd_review, parser=p)

    p = sub.add_parser("install-node", help="install the ComfyUI nodes into a ComfyUI checkout")
    p.add_argument(
        "--comfyui",
        type=_path,
        default=_default_checkout(),
        help="the ComfyUI checkout (default: COMFYUI_ROOT, else ~/ComfyUI)",
    )
    p.add_argument(
        "--name",
        type=_node_name,
        default="comfyui-video-denoise",
        help="folder name under custom_nodes (default comfyui-video-denoise)",
    )
    p.set_defaults(func=cmd_install_node, parser=p)
    return ap


def main(argv: list[str] | None = None) -> None:
    """Run the ``comfyui-video-denoise`` command."""
    args = build_parser().parse_args(argv)
    if getattr(args, "workers", None) == 0:
        args.workers = None
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
