"""Does a restored version still show the same face? ArcFace similarity to the original, frame by frame.

For each sampled frame where a face is visible, SCRFD (InsightFace ``det_10g``) finds the face and its five
landmarks in the ORIGINAL. Each version is aligned with those same landmarks and embedded with ArcFace (InsightFace
``w600k_r50``). The score is the cosine similarity to the original's embedding at the same frame.

For scale: two different photos of one person usually score about 0.5-0.8 with this model, and different people
below about 0.3. A version that keeps the face scores well above that range. The scores say most when the versions
of one clip are compared with each other: a clearly lower score than the rest means the face was changed.

Models: the InsightFace v0.7 ``buffalo_l`` release, in ``<models>/insightface/buffalo_l`` (see ``config``).
Needs the ``identity`` extra (OpenCV + onnxruntime).
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from . import config
from .metrics import Source, check_region_maps, check_sizes
from .video import read_rgb8

if TYPE_CHECKING:
    from onnxruntime import InferenceSession

# InsightFace v0.7's arcface_dst (utils/face_align.py, MIT): its notice is in THIRD_PARTY_NOTICES.txt.
ARCFACE_DST = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]], np.float32
)

MODEL_FILES = ("det_10g.onnx", "w600k_r50.onnx")  # the SCRFD detector and the ArcFace recognizer, in buffalo_l


class NoFaceError(ValueError):
    """Raised by :func:`identity_scores` when no sampled frame of the original shows a face it can score."""


def default_threads() -> int:
    """Return the default number of threads of each model session: the CPUs this process may use, at most 16.

    The CPUs it may use are those of its affinity (as set with ``taskset``) where the platform reports it, and all
    the machine's CPUs elsewhere; 16 when neither is known.

    """
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    return min(16, cpus or 16)


def load_sessions(
    models_dir: str | os.PathLike | None = None, threads: int | None = None
) -> tuple[InferenceSession, InferenceSession]:
    """Load the SCRFD detector and the ArcFace recognizer as onnxruntime CPU sessions.

    Args:
        models_dir: the ``buffalo_l`` folder (default from ``config``).
        threads: onnxruntime's intra-op threads for each session (default: :func:`default_threads`).

    Raises:
        FileNotFoundError: if the folder lacks one of the two model files (:data:`MODEL_FILES`), naming the first
            one missing and the folder, before either model is loaded.

    """
    import onnxruntime as ort

    d = Path(models_dir or config.insightface_dir())
    for name in MODEL_FILES:
        if not (d / name).is_file():
            raise FileNotFoundError(
                f"no {name} in {d}: put det_10g.onnx and w600k_r50.onnx from InsightFace's v0.7 buffalo_l release there"
            )
    so = ort.SessionOptions()
    so.intra_op_num_threads = default_threads() if threads is None else threads
    det = ort.InferenceSession(str(d / "det_10g.onnx"), so, providers=["CPUExecutionProvider"])
    rec = ort.InferenceSession(str(d / "w600k_r50.onnx"), so, providers=["CPUExecutionProvider"])
    return det, rec


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    """Return the intersection over union of two ``(x1, y1, x2, y2)`` boxes."""
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def scrfd(sess: InferenceSession, img: np.ndarray) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """Detect faces in an RGB image; return ``(score, box[4], landmarks[5, 2])`` in image pixels, best first."""
    import cv2

    # Decoded as InsightFace v0.7's model_zoo/scrfd.py does (MIT): its notice is in THIRD_PARTY_NOTICES.txt.
    s = 640 / max(img.shape[:2])
    rs = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)))
    canvas = np.zeros((640, 640, 3), np.uint8)
    canvas[: rs.shape[0], : rs.shape[1]] = rs
    blob = ((canvas.astype(np.float32) - 127.5) / 128.0).transpose(2, 0, 1)[None]
    # both models return dense arrays (onnxruntime also types sparse tensors, lists and maps)
    outs = cast(list[np.ndarray], sess.run(None, {sess.get_inputs()[0].name: blob}))
    dets = []
    for i, stride in enumerate((8, 16, 32)):
        scores, bbox, kps = outs[i][:, 0], outs[i + 3] * stride, outs[i + 6] * stride
        g = 640 // stride
        cy, cx = np.mgrid[:g, :g]
        centers = np.repeat(np.stack([cx.ravel(), cy.ravel()], 1).astype(np.float32) * stride, 2, axis=0)
        for j in np.nonzero(scores > 0.5)[0]:
            c = centers[j]
            b = np.array([c[0] - bbox[j, 0], c[1] - bbox[j, 1], c[0] + bbox[j, 2], c[1] + bbox[j, 3]]) / s
            k = (c + kps[j].reshape(5, 2)) / s
            dets.append((float(scores[j]), b, k))
    dets.sort(key=lambda d: -d[0])
    keep: list[tuple[float, np.ndarray, np.ndarray]] = []
    for d in dets:  # greedy non-maximum suppression
        if all(_iou(d[1], k[1]) < 0.4 for k in keep):
            keep.append(d)
    return keep


def embed(sess: InferenceSession, img: np.ndarray, kps: np.ndarray) -> np.ndarray:
    """Return the ArcFace embedding (unit length) of the face at landmarks ``kps`` in RGB image ``img``."""
    import cv2

    m, _ = cv2.estimateAffinePartial2D(kps.astype(np.float32), ARCFACE_DST, method=cv2.LMEDS)
    face = cv2.warpAffine(img, m, (112, 112), borderValue=0)
    blob = ((face.astype(np.float32) - 127.5) / 127.5).transpose(2, 0, 1)[None]
    e = cast(list[np.ndarray], sess.run(None, {sess.get_inputs()[0].name: blob}))[0][0]
    return e / np.linalg.norm(e)


def crops_from_regions(
    regions: str | os.PathLike, region_first: int, n: int, width: int, height: int, step: int, crop: int
) -> tuple[list[int], list[tuple[int, int]]]:
    """Return the window frames where the head map shows a head, and a crop origin around each head.

    The frames are counted from the start of the window. Each crop is kept inside the frame; on an axis where the
    frame is smaller than ``crop``, it starts at 0 and covers the whole frame.

    """
    hd = np.load(regions)["Hd"]
    sy, sx = height / hd.shape[1], width / hd.shape[2]
    frames, origins = [], []
    for rel in range(0, n, step):
        ys, xs = np.nonzero(hd[region_first + rel] > 150)
        if len(xs) < 50:
            continue
        cx, cy = int(xs.mean() * sx), int(ys.mean() * sy)
        frames.append(rel)
        origins.append((max(min(cx - crop // 2, width - crop), 0), max(min(cy - crop // 2, height - crop), 0)))
    return frames, origins


def identity_scores(
    ref: Source,
    versions: dict[str, Source],
    *,
    n: int,
    width: int,
    height: int,
    regions: str | os.PathLike | None = None,
    region_first: int = 0,
    step: int = 1,
    crop: int = 512,
    models_dir: str | os.PathLike | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, dict[str, Any]]:
    """Score the face similarity of each version to ``ref`` over an ``n``-frame window.

    Args:
        ref: the original (or any version to compare against).
        versions: label -> :class:`Source`; at least one.
        n: frames in the window, at least 1.
        width: frame width, which ``ref`` and every version must have.
        height: frame height, which ``ref`` and every version must have.
        regions: optional ``.npz`` with a head map ``Hd`` (as in :mod:`comfyui_video_denoise.metrics`); without it the
            face is located by running the detector on the whole frame. The maps of the sampled frames are read.
        region_first: the clip frame number of the window's first frame, for indexing ``regions``; 0 or more.
        step: use every ``step``-th frame; 1 or more.
        crop: side of the square crop around the face that detection and alignment run on; on an axis where the
            frame is smaller, the crop is the whole frame.
        models_dir: the ``buffalo_l`` folder (default from ``config``).
        log: where progress messages go.

    Returns:
        label -> ``{"mean", "p10", "min", "frames", "sims"}``; ``frames`` are clip frame numbers
        (``region_first`` + window frame).

    Raises:
        ValueError: if ``versions`` is empty, ``n`` or ``step`` below 1 or ``region_first`` below 0, if a video's
            frames are not ``width`` x ``height``, if a video's file ends before its window does, or if
            :func:`~comfyui_video_denoise.metrics.check_region_maps` refuses ``regions``, which needs the array ``Hd``
            with a map for each sampled frame (all checked before anything is read or a model loaded).
        NoFaceError: a ValueError, if no sampled frame of ``ref`` shows a confident face.
        OSError: if ``regions`` cannot be read, as when it does not exist (also before anything is read).
        FileNotFoundError: an OSError, if the models folder lacks a model file (see :func:`load_sessions`), before
            any frame is read.

    """
    if not versions:
        raise ValueError("versions is empty: there is no version to compare with ref")
    for name, value, least in (("n", n, 1), ("step", step, 1), ("region_first", region_first, 0)):
        if value < least:
            raise ValueError(f"{name} must be at least {least}, got {value}")
    check_sizes([ref, *versions.values()], width, height, n)
    if regions:
        check_region_maps(regions, ("Hd",), range(region_first, region_first + n, step))
    det, rec = load_sessions(models_dir)
    if regions:
        frames, origins = crops_from_regions(regions, region_first, n, width, height, step, crop)
    else:
        frames = list(range(0, n, step))
        full = read_rgb8(ref.path, [ref.first + t for t in frames], width, height)
        keep, origins = [], []
        for t, img in zip(frames, full, strict=True):
            d = scrfd(det, img)
            if d:
                cx, cy = (d[0][1][:2] + d[0][1][2:]) / 2
                keep.append(t)
                origins.append(
                    (max(min(int(cx) - crop // 2, width - crop), 0), max(min(int(cy) - crop // 2, height - crop), 0))
                )
        frames = keep
    if not frames:
        raise NoFaceError(f"no face found in the sampled frames of {ref.path}")

    def load(src: Source) -> np.ndarray:
        """Read the sampled frames of ``src`` as 8-bit RGB."""
        return read_rgb8(src.path, [t + src.first for t in frames], width, height)

    base = load(ref)
    faces = {}
    for i, (x0, y0) in enumerate(origins):
        d = scrfd(det, base[i, y0 : y0 + crop, x0 : x0 + crop])
        # frontal-enough faces only: a confident detection at least 60 px wide
        if d and d[0][0] > 0.7 and (d[0][1][2] - d[0][1][0]) > 60:
            faces[i] = d[0][2]
    log(f"{len(faces)} of {len(frames)} sampled frames have a confident face")
    if not faces:
        raise NoFaceError(f"no confident, frontal-enough face in the sampled frames of {ref.path}")
    ref_emb = {
        i: embed(rec, base[i, origins[i][1] : origins[i][1] + crop, origins[i][0] : origins[i][0] + crop], k)
        for i, k in faces.items()
    }
    res = {}
    for label, src in versions.items():
        imgs = load(src)
        sims = []
        for i, k in faces.items():
            x0, y0 = origins[i]
            sims.append(float(ref_emb[i] @ embed(rec, imgs[i, y0 : y0 + crop, x0 : x0 + crop], k)))
        a = np.array(sims)
        res[label] = {
            "mean": float(a.mean()),
            "p10": float(np.percentile(a, 10)),
            "min": float(a.min()),
            "frames": [region_first + frames[i] for i in faces],
            "sims": a.round(4).tolist(),
        }
        log(f"{label:16s} mean {a.mean():.3f}   p10 {np.percentile(a, 10):.3f}   min {a.min():.3f}")
    return res
