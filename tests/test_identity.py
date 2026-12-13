"""Test the face-identity helpers and the scorer, with stand-ins for the InsightFace models and on the real ones."""

import json
import os
import re
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NoReturn, cast

import numpy as np
import pytest
import torch
from conftest import found, needs_ffmpeg

from comfyui_video_denoise import config, identity
from comfyui_video_denoise.cli import main
from comfyui_video_denoise.identity import (
    ARCFACE_DST,
    NoFaceError,
    _iou,
    crops_from_regions,
    embed,
    identity_scores,
    load_sessions,
    scrfd,
)
from comfyui_video_denoise.metrics import Source
from comfyui_video_denoise.video import read_rgb8, write_prores

if TYPE_CHECKING:
    from onnxruntime import InferenceSession

needs_models = pytest.mark.skipif(
    not found(lambda: config.insightface_dir() / "det_10g.onnx"), reason="needs the InsightFace buffalo_l models"
)


class AnchorDetector:
    """Stands in for SCRFD: confident faces at the given anchors, nothing anywhere else."""

    def __init__(self, faces: list[tuple[float, int, int, int]]) -> None:
        self.faces = faces  # (score, stride, row, column) of an anchor on the 640x640 canvas
        self.blobs: list[np.ndarray] = []

    def get_inputs(self) -> list[SimpleNamespace]:
        """Return the input description onnxruntime would give."""
        return [SimpleNamespace(name="input.1")]

    def run(self, output_names: list[str] | None, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        """Record the input; return SCRFD's nine outputs: scores, boxes and landmarks for strides 8, 16 and 32."""
        self.blobs.append(feed["input.1"])
        strides = (8, 16, 32)
        anchors = [(640 // stride) ** 2 * 2 for stride in strides]  # two anchors per grid cell
        scores = [np.zeros((a, 1), np.float32) for a in anchors]
        boxes = [np.zeros((a, 4), np.float32) for a in anchors]
        kps = [np.zeros((a, 10), np.float32) for a in anchors]
        for score, stride, row, col in self.faces:
            i, j = strides.index(stride), (row * (640 // stride) + col) * 2
            scores[i][j] = score
            boxes[i][j] = [2, 3, 4, 5]  # distances to the left, top, right and bottom sides, in strides
            kps[i][j] = [-1, -1, 1, -1, 0, 0, -1, 1, 1, 1]  # eyes, nose and mouth corners, in strides
        return scores + boxes + kps


class PixelRecognizer:
    """Stands in for ArcFace: the "embedding" is the aligned face itself, so equal faces score 1."""

    def __init__(self) -> None:
        self.blobs: list[np.ndarray] = []

    def get_inputs(self) -> list[SimpleNamespace]:
        """Return the input description onnxruntime would give."""
        return [SimpleNamespace(name="input.1")]

    def run(self, output_names: list[str] | None, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        """Record the input; return it flattened as a batch of one embedding."""
        blob = feed["input.1"]
        self.blobs.append(blob)
        return [blob.reshape(1, -1)]


@needs_models
def test_load_sessions_runs_both_models_on_the_cpu_with_the_given_threads() -> None:
    """Check that the detector, then the recognizer, run on the CPU with the given number of intra-op threads."""
    det, rec = load_sessions(threads=3)
    for sess in (det, rec):
        assert sess.get_providers() == ["CPUExecutionProvider"]
        assert sess.get_session_options().intra_op_num_threads == 3
    assert len(det.get_outputs()) == 9  # SCRFD: scores, boxes and landmarks at three strides
    assert rec.get_inputs()[0].shape[1:] == [3, 112, 112]  # ArcFace: an aligned face


@pytest.mark.parametrize(
    ("usable", "cpus", "threads"),
    [(4, 96, 4), (16, 96, 16), (64, 96, 16), (None, 8, 8), (None, 32, 16), (None, None, 16)],
)
def test_load_sessions_gives_each_model_the_usable_cpus_at_most_16_threads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, usable: int | None, cpus: int | None, threads: int
) -> None:
    """Check the default threads of both sessions for a few CPU affinities, and without one, on CPU counts.

    A number given is used as it is.

    """
    import onnxruntime as ort

    monkeypatch.setattr(os, "cpu_count", lambda: cpus)
    if usable is None:  # a platform that cannot tell the CPUs a process may use (macOS, Windows)
        monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    else:  # a process pinned to ``usable`` of the machine's CPUs, as with taskset
        monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(usable)), raising=False)
    sessions: list[tuple[str, int]] = []

    def session(path: str, options: ort.SessionOptions, providers: list[str]) -> str:
        """Record the model file and its threads, as a stand-in for loading it."""
        sessions.append((Path(path).name, options.intra_op_num_threads))
        return path

    monkeypatch.setattr(ort, "InferenceSession", session)
    for name in ("det_10g.onnx", "w600k_r50.onnx"):  # the model files, which the stand-in does not read
        (tmp_path / name).touch()
    load_sessions(tmp_path)
    assert sessions == [("det_10g.onnx", threads), ("w600k_r50.onnx", threads)]
    load_sessions(tmp_path, threads=3)
    assert sessions[2:] == [("det_10g.onnx", 3), ("w600k_r50.onnx", 3)]


@pytest.mark.parametrize(
    ("present", "missing"),
    [([], "det_10g.onnx"), (["det_10g.onnx"], "w600k_r50.onnx"), (["w600k_r50.onnx"], "det_10g.onnx")],
    ids=["neither", "no-recognizer", "no-detector"],
)
def test_load_sessions_names_a_missing_model_file_before_loading_either(
    present: list[str], missing: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that a folder without one of the two model files raises FileNotFoundError naming it and the folder.

    No model is loaded. Without the check, onnxruntime's own error would be raised, after the detector is loaded when
    only the recognizer is missing.

    """
    import onnxruntime as ort

    sessions: list[str] = []
    monkeypatch.setattr(ort, "InferenceSession", lambda path, options, providers: sessions.append(path))
    for name in present:
        (tmp_path / name).touch()
    expected = f"no {missing} in {tmp_path}: put det_10g.onnx and w600k_r50.onnx from InsightFace's v0.7 buffalo_l"
    with pytest.raises(FileNotFoundError, match=re.escape(expected)):
        load_sessions(tmp_path)
    assert sessions == []


def test_iou() -> None:
    """Check the overlap of identical, disjoint and half-overlapping boxes."""
    a = np.array([0.0, 0.0, 10.0, 10.0])
    assert _iou(a, a) == pytest.approx(1.0)
    assert _iou(a, np.array([20.0, 20.0, 30.0, 30.0])) == 0.0
    assert _iou(a, np.array([5.0, 0.0, 15.0, 10.0])) == pytest.approx(1 / 3)


def test_scrfd_decodes_boxes_and_landmarks_into_image_pixels() -> None:
    """Check SCRFD on a portrait image: boxes and landmarks back in image pixels, best first, overlaps dropped."""
    img = np.full((480, 320, 3), 255, np.uint8)
    det = AnchorDetector([(0.6, 8, 10, 30), (0.8, 8, 10, 31), (0.9, 32, 15, 5)])  # decoded in this order
    faces = scrfd(cast("InferenceSession", det), img)
    [blob] = det.blobs
    assert blob.shape == (1, 3, 640, 640)
    # the long side fills the canvas: the white picture covers its 426 left columns, black padding the rest
    assert (blob[0, :, :, :426] == (255 - 127.5) / 128).all()
    assert (blob[0, :, :, 426:] == -127.5 / 128).all()
    assert [f[0] for f in faces] == pytest.approx([0.9, 0.8])  # the 0.6 one overlaps the 0.8 one
    s, offsets = 640 / 480, np.array([[-1, -1], [1, -1], [0, 0], [-1, 1], [1, 1]])
    # anchor (row 15, column 5) of stride 32 is centred on canvas pixel (160, 480)
    np.testing.assert_allclose(faces[0][1], np.array([160 - 64, 480 - 96, 160 + 128, 480 + 160]) / s, rtol=1e-6)
    np.testing.assert_allclose(faces[0][2], (np.array([160, 480]) + 32 * offsets) / s, rtol=1e-6)
    # anchor (row 10, column 31) of stride 8 is centred on canvas pixel (248, 80)
    np.testing.assert_allclose(faces[1][1], np.array([248 - 16, 80 - 24, 248 + 32, 80 + 40]) / s, rtol=1e-6)
    np.testing.assert_allclose(faces[1][2], (np.array([248, 80]) + 8 * offsets) / s, rtol=1e-6)


def test_embed_aligns_the_landmarks_onto_the_arcface_template() -> None:
    """Check that a face twice the template size is warped so its landmarks land on the template, in -1..1."""
    kps = ARCFACE_DST * 2 + np.array([50, 60], np.float32)
    img = np.zeros((400, 400, 3), np.uint8)
    for x, y in kps.round().astype(int):
        img[y - 3 : y + 4, x - 3 : x + 4] = 255  # a white dot on each landmark
    rec = PixelRecognizer()
    e = embed(cast("InferenceSession", rec), img, kps)
    [blob] = rec.blobs
    assert blob.shape == (1, 3, 112, 112)
    np.testing.assert_allclose(e, blob.ravel() / np.linalg.norm(blob), rtol=1e-6)  # the recognizer's output, scaled
    assert np.linalg.norm(e) == pytest.approx(1.0, rel=1e-5)  # to unit length (in float32)
    assert blob.min() == pytest.approx(-1.0)  # black
    for x, y in ARCFACE_DST.round().astype(int):
        assert blob[0, :, y, x].min() == pytest.approx(1.0)  # white: the dot of that landmark


def test_crops_follow_the_head_and_stay_inside_the_frame(tmp_path: Path) -> None:
    """Check that frames without a head are skipped and that crops are centred on the head but kept in frame."""
    hd = np.zeros((6, 48, 64), np.uint8)  # head maps at a quarter of the 256x192 frame size
    hd[2, 20:30, 30:40] = 255  # a head around (138, 98) in frame pixels
    hd[3, 0:10, 54:64] = 255  # a head in the top right corner
    regions = tmp_path / "regions.npz"
    np.savez(regions, Hd=hd)
    frames, origins = crops_from_regions(regions, 1, 4, 256, 192, 1, 64)
    assert frames == [1, 2]  # window frames, counted from region_first = 1
    assert origins == [(106, 66), (192, 0)]  # the second crop is pushed back inside the frame


def test_crops_ignore_faint_head_map_values(tmp_path: Path) -> None:
    """Check that faint head-map values, however many, do not pull the crop off the confident head."""
    hd = np.zeros((2, 48, 64), np.uint8)
    hd[:, 20:30, 30:40] = 255  # the head, around (138, 98) in frame pixels
    hd[:, 30:48, 0:20] = 100  # an unsure blob, larger than the head
    np.savez(tmp_path / "regions.npz", Hd=hd)
    assert crops_from_regions(tmp_path / "regions.npz", 0, 2, 256, 192, 1, 64) == ([0, 1], [(106, 66), (106, 66)])


@needs_ffmpeg
def test_identity_scores_compare_each_version_at_its_own_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check with stand-in models that each version is read from its own first frame and compared with the original."""
    pictures = torch.rand(6, 192, 256, 3, generator=torch.Generator().manual_seed(4))  # a new picture every frame
    write_prores(pictures, tmp_path / "ref.mov", "25/1")
    write_prores(pictures[1:], tmp_path / "excerpt.mov", "25/1")  # clip frames 1-5
    det, rec = object(), PixelRecognizer()  # the detector is only handed on to the scrfd stand-in
    loaded: list[str | os.PathLike | None] = []
    detected: list[tuple[object, tuple[int, ...]]] = []

    def load_stand_ins(
        models_dir: str | os.PathLike | None = None, threads: int = 16
    ) -> tuple[object, PixelRecognizer]:
        """Record where the models would come from; return the stand-in detector and recognizer (no threads to set)."""
        loaded.append(models_dir)
        return det, rec

    def detect(sess: object, img: np.ndarray) -> list[tuple[float, np.ndarray, np.ndarray]]:
        """Record the session and the image size; find a confident face 100 px wide, inside a 128-px crop."""
        detected.append((sess, img.shape))
        return [(0.95, np.array([10.0, 10.0, 110.0, 110.0]), ARCFACE_DST * 0.8 + 10)]

    monkeypatch.setattr(identity, "load_sessions", load_stand_ins)
    monkeypatch.setattr(identity, "scrfd", detect)
    res = identity_scores(
        Source(tmp_path / "ref.mov", 1),
        {"excerpt": Source(tmp_path / "excerpt.mov"), "one_late": Source(tmp_path / "ref.mov", 2)},
        n=3,
        width=256,
        height=192,
        crop=128,
        models_dir=tmp_path / "models",
        log=lambda m: None,
    )
    assert loaded == [tmp_path / "models"]
    assert detected == [(det, (192, 256, 3))] * 3 + [(det, (128, 128, 3))] * 3  # whole frames, then crops
    assert set(res) == {"excerpt", "one_late"}
    assert set(res["excerpt"]) == {"mean", "p10", "min", "frames", "sims"}
    assert res["excerpt"]["frames"] == [0, 1, 2]  # region_first (0) + window frame
    assert min(res["excerpt"]["sims"]) > 0.99  # clip frames 1-3 in both: the same pictures
    # clip frames 2-4 against 1-3: unrelated noise, whose cosine is 0 give or take about 1 / sqrt(3 x 112 x 112)
    assert max(abs(s) for s in res["one_late"]["sims"]) < 0.1


FACE = (0.95, np.array([10.0, 10.0, 110.0, 110.0]), ARCFACE_DST * 0.8 + 10)  # confident, 100 px wide, in a crop


@needs_ffmpeg
def test_identity_command_scores_videos_whose_names_ffmpeg_would_misread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check with stand-in models that identity scores ``-clip.mov`` and ``clip:1.mov`` as it scores the clip.

    ``-clip.mov`` is given as ``./-clip.mov`` and after ``--``, ``clip:1.mov`` as it is and as ``./clip:1.mov``, and the
    reference as ``-ref.mov`` or ``ref:1.mov``. The command reads them with ffprobe, and the scorer their frames with
    ffmpeg. Without ``./``, ffprobe would take ``-clip.mov`` for an option and ``clip:1.mov`` for the protocol
    "clip", and the command would stop with a usage error.

    """
    monkeypatch.chdir(tmp_path)
    pictures = torch.rand(6, 192, 256, 3, generator=torch.Generator().manual_seed(4))  # a new picture every frame
    write_prores(pictures, Path("ref.mov"), "25/1")
    write_prores(pictures.roll(1, 0), Path("clip.mov"), "25/1")  # the same pictures, one frame later
    for name, source in (("-clip.mov", "clip.mov"), ("clip:1.mov", "clip.mov"), ("-ref.mov", "ref.mov")):
        shutil.copyfile(source, Path(name))
    shutil.copyfile("ref.mov", Path("ref:1.mov"))
    models = tmp_path / "models" / "insightface" / "buffalo_l"
    models.mkdir(parents=True)
    for name in identity.MODEL_FILES:  # which the command looks for, and the stand-ins do not read
        (models / name).touch()
    monkeypatch.setenv("COMFYUI_VIDEO_DENOISE_MODELS", str(tmp_path / "models"))
    monkeypatch.setattr(identity, "load_sessions", lambda models_dir=None, threads=16: (object(), PixelRecognizer()))
    monkeypatch.setattr(identity, "scrfd", lambda sess, img: [FACE])

    def scores(*videos: str, label: str = "new") -> dict[str, Any]:
        """Return the command's JSON for ``videos``, with the version's ``label`` as ``new``."""
        main(["identity", "--json", "res.json", *videos])
        return {"new" if lb == label else lb: v for lb, v in json.loads(Path("res.json").read_text()).items()}

    expected = scores("ref.mov", "new=clip.mov")
    assert set(expected) == {"new"}
    assert scores("./-ref.mov", "new=./-clip.mov") == expected
    assert scores("--", "-ref.mov", "-clip.mov", label="-clip") == expected
    assert scores("ref:1.mov", "new=clip:1.mov") == expected
    assert scores("./ref:1.mov", "./clip:1.mov", label="clip:1") == expected


@needs_ffmpeg
def test_identity_command_scores_a_file_named_file_colon_name_as_that_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check with stand-in models that identity scores a file literally named ``file:clip.mov`` as that file.

    The file is a copy of the reference, beside ``clip.mov``, which shows the same pictures one frame later. Given as
    ``file:clip.mov`` and as ``./file:clip.mov``, it scores as another copy of the reference does. Without ``./``,
    ffmpeg's file protocol would read clip.mov.

    """
    monkeypatch.chdir(tmp_path)
    pictures = torch.rand(6, 192, 256, 3, generator=torch.Generator().manual_seed(4))  # a new picture every frame
    write_prores(pictures, Path("ref.mov"), "25/1")
    write_prores(pictures.roll(1, 0), Path("clip.mov"), "25/1")  # the same pictures, one frame later
    for name in ("copy.mov", "file:clip.mov"):
        shutil.copyfile("ref.mov", name)
    models = tmp_path / "models" / "insightface" / "buffalo_l"
    models.mkdir(parents=True)
    for name in identity.MODEL_FILES:  # which the command looks for, and the stand-ins do not read
        (models / name).touch()
    monkeypatch.setenv("COMFYUI_VIDEO_DENOISE_MODELS", str(tmp_path / "models"))
    monkeypatch.setattr(identity, "load_sessions", lambda models_dir=None, threads=16: (object(), PixelRecognizer()))
    monkeypatch.setattr(identity, "scrfd", lambda sess, img: [FACE])

    def scores(version: str) -> dict[str, Any]:
        """Return the command's JSON for the reference and ``version``, labelled new."""
        main(["identity", "--json", "res.json", "ref.mov", f"new={version}"])
        return json.loads(Path("res.json").read_text())

    expected = scores("copy.mov")
    assert scores("clip.mov") != expected
    for version in ("file:clip.mov", "./file:clip.mov"):
        assert scores(version) == expected


@needs_ffmpeg
def test_identity_scores_look_for_the_face_where_the_head_maps_show_a_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check with stand-in models that head maps pick the sampled frames and place the crops, at clip frame numbers.

    Frames whose map shows no head are left out, and the detector never sees a whole frame.

    """
    pictures = torch.rand(4, 192, 256, 3, generator=torch.Generator().manual_seed(10))  # a new picture every frame
    write_prores(pictures, tmp_path / "ref.mov", "25/1")
    hd = np.zeros((6, 48, 64), np.uint8)  # head maps at a quarter of the frame size, for clip frames 0-5
    hd[3, 20:30, 30:40] = 255  # clip frame 3, window frame 1: a head around (138, 98) in frame pixels
    hd[5, 0:10, 54:64] = 255  # clip frame 5, window frame 3: a head in the top right corner
    np.savez(tmp_path / "regions.npz", Hd=hd)
    crops: list[np.ndarray] = []

    def detect(sess: object, img: np.ndarray) -> list[tuple[float, np.ndarray, np.ndarray]]:
        """Record the image; find a confident face in it."""
        crops.append(img.copy())
        return [FACE]

    monkeypatch.setattr(identity, "load_sessions", lambda models_dir=None, threads=None: (object(), PixelRecognizer()))
    monkeypatch.setattr(identity, "scrfd", detect)
    res = identity_scores(
        Source(tmp_path / "ref.mov"),
        {"same": Source(tmp_path / "ref.mov")},
        n=4,
        width=256,
        height=192,
        regions=tmp_path / "regions.npz",
        region_first=2,  # the file holds clip frames 2-5
        crop=128,
        log=lambda m: None,
    )
    assert res["same"]["frames"] == [3, 5]
    assert min(res["same"]["sims"]) > 0.99
    frames = read_rgb8(tmp_path / "ref.mov", [1, 3], 256, 192)
    # crops centred on each head, the second pushed back inside the frame
    np.testing.assert_array_equal(np.stack(crops), np.stack([frames[0, 34:162, 74:202], frames[1, 0:128, 128:256]]))


@needs_ffmpeg
def test_identity_scores_skip_sampled_frames_without_a_face(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check with stand-in models that sampled frames where the detector finds no face are not scored.

    Without a face in any sampled frame, the scores are refused, naming the original.

    """
    levels = torch.tensor([0.8, 0.2, 0.8, 0.2]).view(4, 1, 1, 1)  # the detector stand-in finds faces on light frames
    texture = 0.1 * torch.rand(4, 192, 256, 3, generator=torch.Generator().manual_seed(11))
    write_prores(levels + texture, tmp_path / "ref.mov", "25/1")
    write_prores(torch.full((4, 192, 256, 3), 0.2), tmp_path / "dark.mov", "25/1")

    def detect(sess: object, img: np.ndarray) -> list[tuple[float, np.ndarray, np.ndarray]]:
        """Find a confident face in a light image and none in a dark one."""
        return [FACE] if img.mean() > 128 else []

    monkeypatch.setattr(identity, "load_sessions", lambda models_dir=None, threads=None: (object(), PixelRecognizer()))
    monkeypatch.setattr(identity, "scrfd", detect)
    ref = Source(tmp_path / "ref.mov")
    kw: dict[str, Any] = {"n": 4, "width": 256, "height": 192, "crop": 128, "log": lambda m: None}
    res = identity_scores(ref, {"same": ref}, **kw)
    assert res["same"]["frames"] == [0, 2]
    dark = Source(tmp_path / "dark.mov")
    with pytest.raises(NoFaceError, match=re.escape(f"no face found in the sampled frames of {dark.path}")):
        identity_scores(dark, {"same": ref}, **kw)
    assert issubclass(NoFaceError, ValueError)  # as callers that catch ValueError expect


@needs_ffmpeg
@pytest.mark.parametrize(
    "face",
    [
        (0.7, np.array([10.0, 10.0, 110.0, 110.0]), ARCFACE_DST * 0.8 + 10),  # 100 px wide, not confident enough
        (0.95, np.array([10.0, 10.0, 70.0, 110.0]), ARCFACE_DST * 0.5 + 10),  # confident, but 60 px wide: too narrow
    ],
    ids=["unsure", "narrow"],
)
def test_identity_scores_need_a_confident_frontal_face_in_the_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, face: tuple[float, np.ndarray, np.ndarray]
) -> None:
    """Check with stand-in models that faces found, but none confident and wide enough, refuse the scores by name."""
    write_prores(torch.rand(3, 192, 256, 3, generator=torch.Generator().manual_seed(12)), tmp_path / "ref.mov", "25/1")
    messages: list[str] = []
    monkeypatch.setattr(identity, "load_sessions", lambda models_dir=None, threads=None: (object(), PixelRecognizer()))
    monkeypatch.setattr(identity, "scrfd", lambda sess, img: [face])
    ref = Source(tmp_path / "ref.mov")
    refused = f"no confident, frontal-enough face in the sampled frames of {ref.path}"
    with pytest.raises(NoFaceError, match=re.escape(refused)):
        identity_scores(ref, {"same": ref}, n=3, width=256, height=192, crop=128, log=messages.append)
    assert messages == ["0 of 3 sampled frames have a confident face"]


@needs_ffmpeg
@needs_models
def test_scores_need_a_face(two_versions: dict[str, Path], tmp_path: Path) -> None:
    """Check that footage without a face is refused with a clear error, with and without head maps."""
    base, clean = Source(two_versions["base"]), Source(two_versions["clean"])
    with pytest.raises(ValueError, match="no face found"):
        identity_scores(base, {"clean": clean}, n=6, width=256, height=192, log=lambda m: None)
    hd = np.zeros((6, 48, 64), np.uint8)
    hd[:, 20:30, 30:40] = 255  # a "head" where the picture has only noise
    np.savez(tmp_path / "regions.npz", Hd=hd)
    with pytest.raises(ValueError, match="no confident"):
        identity_scores(
            base,
            {"clean": clean},
            n=6,
            width=256,
            height=192,
            regions=tmp_path / "regions.npz",
            crop=128,
            log=lambda m: None,
        )


@pytest.mark.parametrize(
    ("width", "height", "origin"),
    [(256, 192, (0, 0)), (1280, 480, (768, 0)), (480, 1280, (0, 768))],
    ids=["smaller", "shorter", "narrower"],
)
def test_crops_on_frames_smaller_than_the_crop_start_inside_the_frame(
    tmp_path: Path, width: int, height: int, origin: tuple[int, int]
) -> None:
    """Check that on an axis where the frame is smaller than the crop, the crop starts at 0, not before the frame."""
    hd = np.zeros((1, height // 4, width // 4), np.uint8)  # head maps at a quarter of the frame size
    hd[0, -10:, -10:] = 255  # a head in the bottom right corner
    np.savez(tmp_path / "regions.npz", Hd=hd)
    assert crops_from_regions(tmp_path / "regions.npz", 0, 1, width, height, 1, 512) == ([0], [origin])


@needs_ffmpeg
@pytest.mark.parametrize(
    ("width", "height", "origin"), [(854, 480, (171, 0)), (360, 640, (0, 32))], ids=["854x480", "portrait"]
)
def test_identity_scores_frames_smaller_than_the_crop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, width: int, height: int, origin: tuple[int, int]
) -> None:
    """Check with stand-in models that a frame smaller than the crop is scored on a crop clamped to the frame."""
    # a new grey picture every frame (grey: no colour for the chroma subsampling to smear into black pixels), never
    # black, so the picture and the detector's black padding can be told apart
    grey = 0.25 + 0.75 * torch.rand(4, height, width, 1, generator=torch.Generator().manual_seed(5))
    pictures = grey.expand(-1, -1, -1, 3)
    write_prores(pictures, tmp_path / "ref.mov", "25/1")
    det, rec = AnchorDetector([(0.9, 32, 8, 9)]), PixelRecognizer()  # one face, centred on canvas pixel (288, 256)
    monkeypatch.setattr(identity, "load_sessions", lambda models_dir=None, threads=16: (det, rec))
    res = identity_scores(
        Source(tmp_path / "ref.mov"),
        {"same": Source(tmp_path / "ref.mov"), "one_late": Source(tmp_path / "ref.mov", 1)},
        n=3,
        width=width,
        height=height,
        log=lambda m: None,
    )
    assert res["same"]["frames"] == [0, 1, 2]
    assert min(res["same"]["sims"]) > 0.99
    # other pictures (not centred on 0, so their cosine is about 0.4); a crop off the picture would score about 1
    assert max(res["one_late"]["sims"]) < 0.7
    # the detector saw three whole frames, then three crops as large as the frame on its short side
    w, h = min(width, 512), min(height, 512)
    s = 640 / max(w, h)
    for blob in det.blobs[3:]:
        assert (blob[0, :, : round(h * s), : round(w * s)] > -0.6).all()  # the picture
        assert (blob[0, :, round(h * s) :] == -127.5 / 128).all()  # black padding below it
        assert (blob[0, :, :, round(w * s) :] == -127.5 / 128).all()  # and to its right
    # the original's first face was aligned on the crop at the expected origin, with the landmarks found in the crop
    x0, y0 = origin
    first = read_rgb8(tmp_path / "ref.mov", [0], width, height)[0, y0 : y0 + h, x0 : x0 + w]
    kps = (np.array([288, 256]) + 32 * np.array([[-1, -1], [1, -1], [0, 0], [-1, 1], [1, 1]])) / s
    expected = PixelRecognizer()
    embed(cast("InferenceSession", expected), first, kps)
    np.testing.assert_array_equal(rec.blobs[0], expected.blobs[0])


@needs_ffmpeg
@pytest.mark.parametrize(
    ("wrong", "size"),
    [("version", (320, 240)), ("version", (128, 96)), ("version", (192, 256)), ("ref", (320, 240))],
    ids=["larger", "smaller", "transposed", "ref"],
)
def test_identity_scores_refuse_a_video_of_another_frame_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wrong: str, size: tuple[int, int]
) -> None:
    """Check with stand-in models that a video whose frames are not the given size is refused by name."""
    w, h = size
    good, odd = tmp_path / "good.mov", tmp_path / "odd.mov"
    write_prores(torch.rand(3, 192, 256, 3, generator=torch.Generator().manual_seed(6)), good, "25/1")
    write_prores(torch.rand(3, h, w, 3, generator=torch.Generator().manual_seed(7)), odd, "25/1")
    det, rec = AnchorDetector([(0.9, 32, 8, 9)]), PixelRecognizer()
    monkeypatch.setattr(identity, "load_sessions", lambda models_dir=None, threads=16: (det, rec))
    ref, version = (odd, good) if wrong == "ref" else (good, odd)
    with pytest.raises(ValueError, match=re.escape(f"{odd}: frames are {w}x{h}, expected 256x192")):
        identity_scores(Source(ref), {"version": Source(version)}, n=3, width=256, height=192, log=lambda m: None)
    assert det.blobs == []  # refused before any frame was read


class Loading(Exception):
    """Raised by a stand-in for the model loading, to show that identity_scores got that far."""


@needs_ffmpeg
def test_identity_scores_refuse_a_window_they_cannot_score(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that no version, a window or step below 1, or a window past a file or its head maps is refused by name.

    Each is refused before a model is loaded or a frame read, as are a negative ``region_first`` and a region file
    that is not an ``.npz``, lacks the head maps or has them without frames; head maps for every sampled frame, and no
    person maps, go on to the model loading.

    """

    def no_models(models_dir: str | os.PathLike | None = None, threads: int = 16) -> NoReturn:
        """Stop where the models would be loaded."""
        raise Loading

    monkeypatch.setattr(identity, "load_sessions", no_models)
    clip, maps = tmp_path / "clip.mov", tmp_path / "maps.npz"
    write_prores(torch.rand(4, 48, 64, 3, generator=torch.Generator().manual_seed(8)), clip, "25/1")
    np.savez(maps, Hd=np.zeros((5, 12, 16), np.uint8))  # head maps 0-4
    person_only, single, npy = tmp_path / "person.npz", tmp_path / "single.npz", tmp_path / "maps.npy"
    np.savez(person_only, P=np.zeros((5, 12, 16), np.uint8))
    np.savez(single, Hd=np.array(0, np.uint8))
    empty = tmp_path / "empty.npz"
    np.savez(empty, Hd=np.zeros((5, 0, 16), np.uint8))
    np.save(npy, np.zeros((5, 12, 16), np.uint8))
    version = {"version": Source(clip)}
    cases: list[tuple[dict[str, Source], dict[str, Any], str]] = [
        ({}, {"n": 4}, "versions is empty: there is no version to compare with ref"),
        (version, {"n": 0}, "n must be at least 1, got 0"),
        (version, {"n": 4, "step": 0}, "step must be at least 1, got 0"),
        (version, {"n": 4, "region_first": -1}, "region_first must be at least 0, got -1"),
        ({"version": Source(clip, 1)}, {"n": 4}, f"{clip} has 4 frames, too few for a window of 4 from frame 1"),
        (
            version,
            {"n": 4, "regions": maps, "region_first": 2},  # clip frames 2-5 need maps 2-5
            f"{maps} has 5 Hd maps, but the window needs map 5",
        ),
        (version, {"n": 4, "regions": person_only}, f"{person_only} has no Hd array"),
        (version, {"n": 4, "regions": single}, f"the Hd array in {single} is a single value, with no frame axis"),
        (version, {"n": 4, "regions": empty}, f"the Hd array in {empty} has shape (5, 0, 16)"),
        (version, {"n": 4, "regions": npy}, f"{npy} is not an .npz file"),
    ]
    for versions, change, message in cases:
        with pytest.raises(ValueError, match=re.escape(message)):
            identity_scores(Source(clip), versions, width=64, height=48, log=lambda m: None, **change)
    with pytest.raises(Loading):  # every second frame of clip frames 2-5 is sampled: maps 2 and 4, which the file has
        identity_scores(Source(clip), version, n=4, width=64, height=48, regions=maps, region_first=2, step=2)
