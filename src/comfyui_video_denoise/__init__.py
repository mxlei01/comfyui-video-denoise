"""comfyui-video-denoise: denoising and restoration tools for noisy video.

The package is plain Python on top of torch, so it works on its own (the ``comfyui-video-denoise`` command) and inside
ComfyUI (``comfyui_video_denoise.nodes``):

- ``stabilize``: the motion-compensated temporal stabilizer (RAFT optical flow + mismatch-weighted averaging).
- ``stabilize_video``: whole-file, streaming and resumable version of it.
- ``video``: ffmpeg reading/writing helpers.
- ``metrics`` and ``identity``: how much noise a version removed and whether the face stayed the same.
- ``review``: side-by-side, A/B, split and grid review videos.
- ``comfy_client``: a minimal client for ComfyUI's HTTP API.
- ``nodes`` and ``install``: the ComfyUI nodes and how to install them into a ComfyUI checkout.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("comfyui-video-denoise")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "0.0.0"
