# Security

To report a vulnerability, use GitHub's private vulnerability reporting for this repository:
<https://github.com/mxlei01/comfyui-video-denoise/security/advisories/new>. Please keep it out of public issues until a
fix is out. Give the version you found it in (`comfyui-video-denoise --version`, or the commit), what it lets someone
do, and the steps, or a small file, that show it. A fix comes in a new release; older releases do not get fixes.

## What is worth reporting

These are the places where comfyui-video-denoise handles input that may come from someone else:

- **Video files, through ffmpeg.** The package does not decode video itself: it runs `ffmpeg` and `ffprobe` as
  separate programs, with argument lists and never through a shell, and reads raw frames and ffprobe's report from
  their output. The review videos' filter graphs carry the labels and the caption font's path, escaped for ffmpeg's
  parsers. A file name, label or font path that makes ffmpeg or ffprobe do anything other than read the given inputs
  and write the given output is worth reporting, and so is a file whose report makes the package itself write where
  it was not asked to. A crash or a hang in ffmpeg's own decoding of a crafted file is for FFmpeg to fix.
- **Region files.** `--regions`, and the `regions` argument of the Python API, name an `.npz` file, which NumPy
  reads without unpickling objects. A region file that runs code, or makes the package read or write any other file,
  is worth reporting.
- **The ComfyUI server.** `ComfyClient` talks to the server at `COMFY_URL`, or at the URL it is given (http or https
  only), and trusts its answers: the prompt ids, the history and the output file names it returns are the server's,
  so use it with a server you trust. An answer that makes the client do more than return it or raise an error is
  worth reporting.
- **Model files.** The RAFT-large weights are downloaded over https and kept only if their SHA-256 starts with the
  prefix in their file name, and are loaded with `torch.load(..., weights_only=True)`. The InsightFace models are run
  by onnxruntime. Both are read from the model folder (`COMFYUI_VIDEO_DENOISE_MODELS`), so anyone who can write to that
  folder can replace them. A weights file that runs code although it is loaded this way is for PyTorch to fix. PyTorch
  before 2.10 has known flaws in this way of loading (CVE-2025-32434, CVE-2026-24747), so use 2.10 or newer where others
  can write to that folder.
