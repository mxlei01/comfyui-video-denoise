"""Default locations. Each can be overridden with an environment variable.

=========================  ===================================  ========================================================
Setting                    Environment variable                 Default
=========================  ===================================  ========================================================
ComfyUI checkout           ``COMFYUI_ROOT``                     ``~/ComfyUI``
Model folder               ``COMFYUI_VIDEO_DENOISE_MODELS``     ``<ComfyUI>/models``
ComfyUI server URL         ``COMFY_URL``                        ``http://127.0.0.1:8188``
Metrics decode cache       ``COMFYUI_VIDEO_DENOISE_CACHE``      ``<ComfyUI>/output/video_denoise_cache``
Review caption font        ``COMFYUI_VIDEO_DENOISE_FONT``       ``/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf``
=========================  ===================================  ========================================================

Set ``COMFYUI_ROOT`` (or the more specific variables) to point to the local paths. A variable that is set but empty
(``COMFYUI_ROOT=``, as a compose file or a service unit may set it) counts as unset. In the four paths, a leading
``~`` stands for the home directory. When it cannot be expanded (there is no home directory, or ``~name`` names an
unknown user), asking for the path raises RuntimeError, which names the variable to set to a full path: kept as
written, the path would be relative and put a folder named ``~`` in the current directory. A default is worked out
only when its own variable is unset, so a model folder or cache set as a full path works without a home directory.

RAFT is looked up in ``models/optical_flow``, where ComfyUI's ``Load Optical Flow Model`` reads it too, so one
download serves both; the InsightFace face models in ``models/insightface/buffalo_l``.
"""

import os
from collections.abc import Callable
from pathlib import Path


def _path(variable: str, default: Callable[[], Path]) -> Path:
    """Return the path in the environment variable ``variable``, else ``default()``, with a leading ``~`` expanded.

    ``default`` is called only when ``variable`` is unset or empty.

    Raises:
        RuntimeError: if the leading ``~`` cannot be expanded: there is no home directory (no ``HOME``, and a user
            the password database does not know, as in some containers), or ``~name`` names an unknown user.

    """
    value = os.environ.get(variable)
    path = Path(value) if value else default()
    try:
        return path.expanduser()
    except RuntimeError:
        reason = "no home directory, or an unknown user"
        raise RuntimeError(f"cannot expand the ~ in {path} ({reason}): set {variable} to a full path") from None


def comfyui_root() -> Path:
    """Return the ComfyUI checkout: ``COMFYUI_ROOT``, else ``~/ComfyUI``."""
    return _path("COMFYUI_ROOT", lambda: Path("~/ComfyUI"))


def models_dir() -> Path:
    """Return the model folder (ComfyUI's ``models`` folder by default)."""
    return _path("COMFYUI_VIDEO_DENOISE_MODELS", lambda: comfyui_root() / "models")


def raft_dir() -> Path:
    """Return the RAFT optical-flow weights folder, which ComfyUI's ``Load Optical Flow Model`` also reads."""
    return models_dir() / "optical_flow"


def insightface_dir() -> Path:
    """Return where the InsightFace ``buffalo_l`` face detector and recognizer live."""
    return models_dir() / "insightface" / "buffalo_l"


def comfy_url() -> str:
    """Return the ComfyUI server to talk to: ``COMFY_URL``, unless it is unset or empty."""
    return os.environ.get("COMFY_URL") or "http://127.0.0.1:8188"


def cache_dir() -> Path:
    """Return where decoded luma for the metrics is cached (regenerable; it can be large)."""
    return _path("COMFYUI_VIDEO_DENOISE_CACHE", lambda: comfyui_root() / "output" / "video_denoise_cache")


def caption_font() -> Path:
    """Return the font file of the review videos' captions: ``COMFYUI_VIDEO_DENOISE_FONT``, else DejaVu Sans Bold."""
    return _path("COMFYUI_VIDEO_DENOISE_FONT", lambda: Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"))
