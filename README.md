# comfyui-video-denoise

Denoising and restoration tools for noisy video. They work as a Python package, as the `comfyui-video-denoise` command
and as ComfyUI nodes:

- **Temporal stabilizer.** Every frame is averaged with its motion-aligned neighbours.
  - The motion comes from RAFT optical flow (RAFT-large with torchvision's weights), measured on a reference: the
    original the frames were made from, or the frames themselves.
  - The averaging is mismatch-weighted: per pixel, each aligned neighbour is weighted by a Gaussian (of width sigma,
    in 8-bit levels) of how far it differs from the frame in the reference's blurred luma, and is left out where the
    forward and backward flow disagree. Moving or occluded parts therefore fall back to the frame itself and do not
    ghost at the default sigma of 3. A looser sigma trades that for more smoothing: at sigma 10, fine moving detail,
    such as hair or eyes, can smear.
  - It runs on frames in memory, on a whole file (streaming, resumable after a crash) or as a ComfyUI node.
- **Evaluation.** Noise and detail metrics against the original (crawl, phone-scale crawl, grain, texture and drift,
  per region when region maps are given), ArcFace face-identity scores, and side-by-side, A/B, split and grid review
  videos.
- **ComfyUI plumbing.** The node, an installer that makes ComfyUI load it, and a small client for ComfyUI's HTTP API.

## Install

Requirements:
- Python 3.12 or newer, on Linux (x86_64 or aarch64) or on macOS with Apple silicon. Intel Macs cannot install the
  package: PyTorch publishes no macOS x86_64 wheels for torch 2.4 or newer. Windows is untested, and `evaluate` cannot
  run there: it measures in processes started from a fork server, which Windows lacks.
- ffmpeg and ffprobe 5.1 or newer on the `PATH` for everything that reads or writes video files: the readers use
  `-fps_mode`, which 5.1 added. Both should be of one version, as ffprobe counts the frames that ffmpeg gives, and
  versions differ on damaged and cut files. The package is tested with ffmpeg 6.1, 7.1, 8.1 and 9.0 (7.1 and 9.0 next to
  ffprobe 8.1). Without them, `stabilize`, `evaluate`, `identity` and `review` stop with a usage error that names what
  is missing. The ComfyUI node works on ComfyUI's frames and needs neither.
- For the review videos, which caption every panel and are H.264: ffmpeg's `drawtext` filter and `libx264` encoder,
  which some builds leave out (`ffmpeg -filters` and `ffmpeg -encoders` list them when they are there), and a font file.
  Set `COMFYUI_VIDEO_DENOISE_FONT` to the font path if the default DejaVu Sans Bold is unavailable. Without a file at
  that path, a review stops before it writes anything, with an error that names the path. Without `drawtext`, the
  `review` command stops with a usage error before it reads anything; without `libx264`, it stops with ffmpeg's error,
  in a traceback, once it has read the videos with ffprobe.
- For the `stabilize` command: a CUDA GPU, and an ffmpeg with NVENC for its default encoder (`--cpu-encoder` uses
  libx265 instead). Where torch finds no CUDA GPU, or ffmpeg does not list the encoder the command would use
  (`hevc_nvenc`, or `libx265` with `--cpu-encoder`), the command stops with a usage error before it reads, writes or
  downloads anything (an encoder that ffmpeg lists can still fail to start, if the GPU or its driver lacks NVENC).
  The reference's sound is copied into the MP4 output unchanged, so it must be one an MP4 can hold: uncompressed PCM of
  16 or 24 bits needs ffmpeg 6.1 or newer, the first whose MP4 muxer takes it, and some sounds, such as WMA, A-law or
  8-bit PCM, cannot go into an MP4 at all. `stabilize` does not check this before it starts, and such a run fails at its
  final join.

The base package needs numpy, torch and torchvision. The extras add what the other parts need:

| Extra | Adds | Needed by |
|---|---|---|
| `metrics` | OpenCV | `comfyui_video_denoise.metrics`, `comfyui-video-denoise evaluate` |
| `identity` | OpenCV, onnxruntime | `comfyui_video_denoise.identity`, `comfyui-video-denoise identity` |
| `all` | Both of the above | |

Without its extra, `evaluate` or `identity` stops with a usage error that names the extra to install. onnxruntime
publishes wheels only, no source distribution, so the `identity` extra (and with it `all`) installs only on a Python
for which onnxruntime has published wheels.

Install the base package from PyPI with pip, or add it to a uv project:

```bash
python -m pip install comfyui-video-denoise
uv add comfyui-video-denoise
```

Use `python -m pip install "comfyui-video-denoise[all]"` or `uv add "comfyui-video-denoise[all]"` for both extras, or
name one, as in `comfyui-video-denoise[metrics]`.

To follow changes that are not released yet, install it from its repository,
<https://github.com/mxlei01/comfyui-video-denoise>, with pip or uv:

```bash
python -m pip install "comfyui-video-denoise[all] @ git+https://github.com/mxlei01/comfyui-video-denoise"
uv add git+https://github.com/mxlei01/comfyui-video-denoise --extra all
```

`--tag`, `--branch` or `--rev` pin a uv git dependency to a release, a branch or a commit.

To work on the package, clone the repository outside the uv project that will use it, then add the clone to that
project from the project's folder:

```bash
git clone https://github.com/mxlei01/comfyui-video-denoise /path/to/comfyui-video-denoise
cd /path/to/project
uv add /path/to/comfyui-video-denoise                          # a copy of the clone as it is now
uv add --editable /path/to/comfyui-video-denoise               # follows the clone: changes apply on the next start
uv add --editable --extra all /path/to/comfyui-video-denoise   # the same, with every extra
```

A clone inside the project's folder would become a workspace member instead, which is always editable, unless
`uv add` is given `--no-workspace`.

With pip, in the clone's root: `python -m pip install .`, or `python -m pip install ".[all]"` with every extra. pip
also installs the wheel that `make build` writes to `dist/`.

However it is installed, the package asks for plain `torch` and `torchvision`, so pip and uv take them from the
installing environment's package indexes. On Linux, PyPI's torch is a CUDA 13 build, which needs an NVIDIA driver of
version 580 or newer to use the GPU. For another build, name one of PyTorch's own indexes in your project, as
[uv's guide to PyTorch](https://docs.astral.sh/uv/guides/integration/pytorch/) shows.

## Use it in ComfyUI

ComfyUI loads nodes only from folders in its `custom_nodes/`, and its Python must be able to import the package. For a
uv-managed ComfyUI checkout:

1. List the package in the checkout's `pyproject.toml` dependencies, so that `uv sync` keeps it:
   ```bash
   cd /path/to/ComfyUI
   uv add comfyui-video-denoise   # or uv add --editable /path/to/a/clone, to follow a clone of the repository
   ```
   `uv sync` makes the environment match that file exactly. Upstream ComfyUI's `pyproject.toml` lists no
   dependencies, so add ComfyUI's own requirements to it first (`uv add -r requirements.txt`), or a sync removes them.
   It also allows Python 3.10 and newer, while this package needs 3.12, so uv refuses the `uv add` until the
   checkout narrows its range: `requires-python = ">=3.12"`, or `[tool.uv] environments` limited to Python 3.12+.
2. Write `custom_nodes/comfyui-video-denoise/__init__.py`, a short loader that imports the nodes from the package:
   ```bash
   comfyui-video-denoise install-node --comfyui /path/to/ComfyUI
   ```
   The command comes with the package, so after step 1 it is in the checkout's `.venv/bin/`. It also checks that the
   checkout's Python can import the package, and says what to do if it cannot.
3. Restart ComfyUI. With an editable install, code changes in the clone apply on the next restart.

For a ComfyUI that uv does not manage, install the package with that ComfyUI's Python
(`<python> -m pip install comfyui-video-denoise`, or the path of a clone in place of the name), then run step 2.

In ComfyUI, connect **Load Optical Flow Model** (a core node; pick `raft_large_C_T_SKHT_V2-ff5fadd5.pth` from
`models/optical_flow`) to **Temporal Stabilize (RAFT, motion-compensated)**. The command line downloads those weights
there on first use. ComfyUI 0.46.0 and later load them into ComfyUI's own RAFT, which the node runs one frame pair at
a time, in the precision ComfyUI picks for the device (float16 where it uses half precision); earlier releases load
them into torchvision's RAFT-large, which the node runs in float32, as the command line does. When stabilizing a
restored or generated version, give the node the original it was made from as `reference`, so that motion and
mismatch are read from the original.

## Command line

```bash
comfyui-video-denoise stabilize SRC REF OUT [--radius 6] [--sigma 3] [--flow-scale 0.5] [--segment 600] [--max-frames N] [--torch-threads 4] [--cpu-encoder]
comfyui-video-denoise evaluate BASE[@FIRST] [LABEL=]VERSION[@FIRST]... [--frames N] [--regions NPZ --region-first T] \
    [--json OUT] [--cache DIR] [--workers N]
comfyui-video-denoise identity BASE[@FIRST] [LABEL=]VERSION[@FIRST]... [--frames N] [--regions NPZ --region-first T] \
    [--json OUT] [--step N]
comfyui-video-denoise review {sbs,ab,split,grid} [LABEL=]REF[@FIRST] [LABEL=]VERSION[@FIRST]... --out OUT.mp4 \
    [--frames N]
comfyui-video-denoise install-node [--comfyui DIR] [--name NAME]
comfyui-video-denoise --version
```

- **`stabilize`:** stabilizes SRC with motion read from REF and copies REF's audio. It encodes HEVC Main 10 with
  NVENC, at a variable bitrate that aims at 80 Mbps with peaks of 100 Mbps. OUT must end in `.mp4`, be in a folder that
  exists and takes new files, not hold both a line break and `#` or `?` in its path (the list that joins its segments,
  which ffmpeg reads line by line, could not name them), and be neither SRC nor REF under any spelling (`./graded.mp4`
  is `graded.mp4`, and so is `file:graded.mp4`, ffmpeg's spelling of it where nothing is named so), and SRC and REF must
  have one frame size and length; otherwise the command stops with a usage error before it reads a frame.
  The frames are written at one steady rate, SRC's (its average rate if they come unevenly or some were dropped, as in
  many recordings of phones and screens), and REF's sound is copied as it is, from REF's first frame on, so after a gap
  in REF's timestamps the picture runs ahead of the sound. With `--max-frames N` above zero, longer sound is cut at an
  audio packet boundary near the end of the picture. Shorter sound leaves the remaining frames silent.
  OUT is limited-range Rec.709 video with square pixels and without fields. Full-range and BT.601 video is converted.
  Convert HDR video, deinterlace interlaced video and scale video with other pixels (DV, HDV, DVD) yourself first.
  Give a video that was merged from cuts without encoding a steady rate before you denoise it, for example with
  `ffmpeg -i merged.mp4 -fps_mode cfr -r 25 -c:v libx264 -crf 10 -c:a copy steady.mp4`: some frames at its joins come
  at odd times, so its average rate can be far from its own.
  If it is interrupted, run the same command again: it continues after its last complete segment. A rerun with another
  `--radius`, `--sigma`, `--flow-scale`, `--max-frames` or encoder, or after SRC or REF has changed, stops with an
  error that names the setting (`frames` for `--max-frames`) or the file, as its frames would not match the finished
  segments; delete `OUT.segments` (OUT without `.mp4`) to start again with new settings or files. SRC and REF are
  compared by size and by their first and last mebibyte, not by path: a moved or copied file still continues, and a
  change that keeps the size and falls between those parts goes unnoticed, as does any change to an input that is not
  a local file (a URL, for example).
  The run keeps its segments in the folder `OUT.segments` and writes OUT as `OUT.partial.mp4` until it is complete (OUT
  without `.mp4` in both). In that folder it deletes only files of its own names (on a disk that ignores case, also in
  another letter case): segments (`NNNNNN-NNNNNN.mp4`, with more digits from frame 1000000 on) outside the chain of
  complete ones from the first frame, partial segments (`NNNNNN-NNNNNN.partial.mp4`) and an old join list
  (`concat.txt`), and at the end its segments, join list and settings (`settings.json`). Anything else in the folder
  stays as it is, and so does the folder then (as does an `OUT.segments` that is a link to a folder), which the run says
  in its log; otherwise it removes the folder at the end. A SRC or REF that is one of the files in `OUT.segments` (a
  link there counts only under one of the run's names) or is `OUT.partial.mp4`, under any spelling, and an
  `OUT.segments` that is not a folder, stop the command with a usage error before it reads a frame: move or rename that
  file, or choose another OUT.
  `--flow-scale` sets the resolution RAFT runs at, relative to the frames (0.25 to 1, default 0.5). Lower is
  faster and needs less GPU memory; higher follows the motion more precisely. For 1920x1080 frames at radius 6, the
  stabilizer alone (without decoding and encoding) needs about 2.4 GiB of GPU memory at 0.25 and 11.5 GiB at 0.5,
  and 0.25 runs about four times as fast as 0.5; 0.75 and 1 need far more, so they suit smaller frames. `--radius`,
  `--segment` and `--torch-threads` take an integer of at least 1, `--max-frames` one of at least 0 (0, the default,
  takes every frame) and `--sigma` a finite number of at least about 7.7e-20 (below that, `2*sigma*sigma` underflows
  in single precision and frames can come out black); any other value stops the command before it starts, with a
  usage error that names the option.
- **`[LABEL=]PATH[@FIRST]`:** the label defaults to the file name without extension. `@FIRST` is the frame where the
  compared window starts in that file. For example, `graded.mov@120 excerpt.mov --frames 60` compares frames 120-179
  of a full-length original with a 60-frame excerpt. A spec that names an existing file, with or without its
  `@FIRST`, is a path, even if the name contains `=`.
- **Video tracks and frame counts:** the commands use the first video track even when another track is marked as the
  default; a cover picture does not count as one. Frame numbers start at zero in display order. The frames counted are
  the ones that ffmpeg gives. They leave out those that a cut keeps only for decoding, those at the start of a cut or a
  recording that need the part before it, an AVI's dropped frames and VP8's hidden ones. Where the container gives no
  count, or one that may hold such frames, the whole file is read to count them, and its first packets are decoded, or
  all of them for VP8 and for video coded in fields. A file that broke off or is damaged can give fewer frames than are
  counted: `stabilize`, `evaluate` and `identity` then stop with an error, and `review` plays the frames there are and
  reports success; only ffmpeg's own messages hint at the damage.
- **File names:** a file whose name ffmpeg and ffprobe would read as an option or a protocol reaches them as that file.
  A relative name that starts with `-`, such as `-clip.mov`, goes after `--`, which ends the options
  (`comfyui-video-denoise evaluate --frames 60 -- graded.mov -clip.mov`), or is written `./-clip.mov`; both work, and so
  do `--out=-review.mp4` and `--out ./-review.mp4`. A name that ffmpeg would read as a protocol, such as `clip:1.mov` or
  `file:clip.mov`, is the file, folder or link of that name where there is one, so a video that is a folder is reported
  as `Is a directory`, and one that is a link to a missing file as `No such file or directory`. A video of such a name
  where there is none is left for ffmpeg to read as the URL or protocol it names: a missing `clip:1.mov` is reported in
  ffprobe's words for a protocol, such as `Protocol not found`, and `file:clip.mov` is ffmpeg's spelling of the file
  `clip.mov`. OUT, `--out` and the files `stabilize` keeps next to OUT are written as the local files their names say,
  `o:1.mp4` and `take#2.mp4` among them, except a name in ffmpeg's `file:` spelling where nothing is named so, which
  reaches it as written: `file:NAME` writes NAME. `stabilize` refuses an OUT whose path holds a line break together with
  `#` or `?` (see above), and cannot write an OUT whose name starts with `file:`, also given as `./file:NAME.mp4`: its
  run fails after RAFT is loaded.
- **Videos that cannot be read:** a video that ffprobe cannot read (a missing file, a folder, a file that is not a
  video) stops `stabilize`, `evaluate`, `identity` and `review` before they write anything, with a usage error that
  names it and gives ffprobe's reason, such as `No such file or directory`; so does a file without a video stream,
  with a usage error that says so.
- **Labels in `evaluate` and `identity`:** each version's results are named by its label, so the versions need labels
  of their own (and `evaluate` keeps `base` for the reference). Give clashing files a label, e.g.
  `run1=run1/out.mov run2=run2/out.mov`; otherwise the command stops with an error that names them.
- **Frame sizes in `evaluate`, `identity` and `review`:** every video must have the reference's frame size. Otherwise
  the command stops before decoding anything, with a usage error that names the video, its size and the expected size.
  Scale or crop a version to the reference's size first. A video with rotation metadata counts at the size it is shown
  at, turned upright, as ffmpeg decodes it.
- **Windows in `evaluate` and `identity`:** the window is `--frames` frames from each video's `@FIRST` frame, by
  default the longest that every video has. `evaluate` measures frame pairs, so its window needs at least 2 frames,
  and `identity` needs a version besides the reference. A video that ends before its window does, a `--regions` file
  that is missing, is not an `.npz` file or lacks an array or a map the window needs, a `--json` file that could not
  be written (its folder is missing or read-only, or the name is a folder's or a read-only file's) or that is one of
  the videos or the `--regions` file under any spelling, or an option value out of range stops the command before it
  decodes anything, with a usage error that names the video, the file or the option.
- **Region maps:** `--regions` names an `.npz` file with the arrays `P` (person) and `Hd` (head), of which `identity`
  reads only `Hd`. Each holds one map per frame of the clip, shape (frames, height, width), of a height and width of at
  least 1, with numbers from 0 (outside) to 255 (inside). A mask of booleans is refused. One of 0 and 1 is not, but
  reads as empty (multiply it by 255): `evaluate` then gives `nan` for the body, the head and the face, and `identity`
  finds no face.
  `identity` also skips a frame whose head covers fewer than 50 pixels of its map. The window's first map is number
  `--region-first` (default 0), whatever `@FIRST` is: for a window that starts at frame 120 of the clip, give
  `--region-first 120`.
- **Decode cache of `evaluate`:** the decoded luma of each video and window goes into a file of its own in the cache
  folder (`--cache`, or see Configuration below), 2 bytes per pixel per frame (about 2.3 GiB for 600 frames of
  1920x1080), and is used again as long as the video's file is unchanged. Any change has it decoded again, a copy of an
  older video over it included, and so has a change of its metadata alone, such as its permissions or a file manager's
  tag. Finished cache files are never deleted, neither those of a video's earlier versions nor those of earlier
  releases, which later ones may not read: empty the folder when it grows too large and no `evaluate` is running.
- **Measuring processes in `evaluate`:** `--workers N` sets them. The default is a quarter of the CPUs the command
  may use (all of them, or the ones `taskset` allows), at most 48. If they cannot start, as when the arrays in the
  `--regions` file are corrupt or cut off (the checks before decoding read only their headers), the command stops
  with an error that says what failed. An error in one of them, or Ctrl-C, stops the others at once, and if the
  command is killed, they end too.
- **Threads in `identity`:** each of its two face models runs on as many threads as the CPUs the command may use (all
  of them, or the ones `taskset` allows), at most 16.
- **Report of `evaluate`:** the values are 8-bit levels of limited-range Rec.709 luma. RGB, full-range video and video
  tagged with another colour matrix (BT.601, BT.2020) are converted to it; video without such a tag is taken for
  Rec.709. A version's change against the reference reads n/a where it cannot be computed: where the reference's value
  is 0, or either value is NaN.
- **`review`:** the first video is the reference panel, and its frame rate is used for all panels. `ab` and `split`
  take exactly two videos, `sbs` two or more. `split` divides the picture in the middle; `grid` shows a centred crop
  of half the frame size from every video. Without `--frames`, every video plays from its `@FIRST` frame to its end
  (in `sbs` and `grid`, until the shortest one ends), with the reference's sound from the same point until the picture
  ends (in `ab`, under each video until that video ends), or silent if the reference has none; with `--frames N`, each
  plays its frames FIRST to FIRST+N-1, looped and silent. The sound is lined up by time (FIRST/fps seconds after the
  reference's first frame), the picture by frame number, so a reference with a gap in its timestamps gets its sound out
  of step from the gap on (from the start, if the gap comes before `@FIRST`). A `@FIRST` past the end of its file stops
  the command before it writes anything, with a usage error that names the file. `--out` must end in `.mp4`, be in a
  folder that exists and takes new files, and not be one of the videos under any spelling; otherwise the command stops
  with a usage error before it reads a video. Labels are only captions here and may repeat.

`comfyui-video-denoise --help` and `comfyui-video-denoise <command> --help` list every option. The known limits are
listed in [issue #1](https://github.com/mxlei01/comfyui-video-denoise/issues/1).

## Python API

| Module | What |
|---|---|
| `comfyui_video_denoise.stabilize` | `stabilize` and `stabilize_iter`: the stabilizer on (N, H, W, 3) float frames in 0..1 |
| `comfyui_video_denoise.stabilize_video` | `stabilize_video`: whole files, streaming and resumable; `check_working_files`: its checks that the list joining OUT's segments can name them and that SRC and REF are apart from the files it keeps next to OUT |
| `comfyui_video_denoise.raft` | `load_raft`: RAFT-large, with its weights downloaded into the model folder on first use |
| `comfyui_video_denoise.video` | ffmpeg I/O: `probe`, `read_frames`, `write_prores`, `StreamFrames`, `SegmentWriter`, `retag_bt709` |
| `comfyui_video_denoise.metrics` | `evaluate` and `report`: the noise and detail metrics; `check_sizes` and `check_region_maps`: input checks |
| `comfyui_video_denoise.identity` | `identity_scores`: ArcFace similarity to the original |
| `comfyui_video_denoise.review` | `side_by_side`, `ab`, `split`, `grid`: review videos |
| `comfyui_video_denoise.comfy_client` | `ComfyClient`: queue API-format graphs on a ComfyUI server and wait for them; `PartiallyQueuedError` when ComfyUI queued only the outputs that validated |
| `comfyui_video_denoise.nodes`, `install` | The ComfyUI node, and `install_node` |
| `comfyui_video_denoise.config` | Default locations (see Configuration) |

```python
from pathlib import Path

from comfyui_video_denoise import config
from comfyui_video_denoise.metrics import Source, evaluate, report
from comfyui_video_denoise.stabilize_video import stabilize_video
from comfyui_video_denoise.video import probe

stabilize_video("restored.mov", "graded.mov", "stabilized.mp4")

info = probe("graded.mov")
res = evaluate(
    {"base": Source(Path("graded.mov")), "stabilized": Source(Path("stabilized.mp4"))},
    n=60,
    width=info.width,
    height=info.height,
    cache_dir=config.cache_dir(),
)
print(report(res["summary"], "stabilized against graded"))
```

With its defaults (`device="cuda"`, `encoder=video.NVENC_HEVC`), `stabilize_video` needs what the `stabilize` command
needs, a CUDA GPU and an ffmpeg with NVENC, and unlike the command it does not check for them first. Elsewhere, pass
`device="cpu"` and `encoder=video.X265_MAIN10` (`from comfyui_video_denoise import video`), which is much slower.

To measure motion on the frames being stabilized, pass the same `StreamFrames` reader as both arguments to
`stabilize_iter`. Each frame is read once. A `SegmentWriter` can start at any frame when resuming, then expects
consecutive frame numbers across segment boundaries. Both it and `write_prores` accept float16 and bfloat16
frames. For a review excerpt, `loops` is the total number of plays and must be at least one.

`evaluate`'s processes do not run your program again, so a script that calls it needs no
`if __name__ == "__main__":` guard. `evaluate` does not replace or change your program's main module: its other threads
can use it, pickle what it defines and start processes of their own while `evaluate` runs.

## Configuration

Default locations and the caption font come from `comfyui_video_denoise.config`, and each can be set with an environment
variable:

| Setting | Environment variable | Default |
|---|---|---|
| ComfyUI checkout | `COMFYUI_ROOT` | `~/ComfyUI` |
| Model folder | `COMFYUI_VIDEO_DENOISE_MODELS` | `<ComfyUI>/models` |
| ComfyUI server URL | `COMFY_URL` | `http://127.0.0.1:8188` |
| Metrics decode cache | `COMFYUI_VIDEO_DENOISE_CACHE` | `<ComfyUI>/output/video_denoise_cache` |
| Caption font of the review videos | `COMFYUI_VIDEO_DENOISE_FONT` | `/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf` |

Set `COMFYUI_ROOT` if your checkout lives elsewhere. In `COMFYUI_ROOT`, `COMFYUI_VIDEO_DENOISE_MODELS`,
`COMFYUI_VIDEO_DENOISE_CACHE` and `COMFYUI_VIDEO_DENOISE_FONT`, a leading `~` stands for your home directory. Without
one (as for some container users), anything that needs such a path, the default `~/ComfyUI` included, stops with an
error that names the variable to set to a full path: in the commands, a usage error, before they decode anything. A
leading `~` in `--cache`, `--comfyui`, `--json`, `--out` and `--regions` stands for your home directory too, also after
`=` (as in `--cache=~/cache`, which the shell leaves as written); without one, they stop with a usage error.
`COMFYUI_ROOT`, `COMFYUI_VIDEO_DENOISE_MODELS`, `COMFYUI_VIDEO_DENOISE_CACHE`, `COMFY_URL` and
`COMFYUI_VIDEO_DENOISE_FONT` count as unset when they are set but empty. The models are kept in the model folder:
- RAFT-large in `<models>/optical_flow`, where ComfyUI's Load Optical Flow Model reads it too, so one download serves
  both. It is downloaded on first use and kept only if its SHA-256 starts with the `ff5fadd5` in its file name;
  otherwise the command stops with an `invalid hash value` error, and the next run downloads it again.
- InsightFace's `buffalo_l` (`det_10g.onnx` and `w600k_r50.onnx`, from its v0.7 release) in
  `<models>/insightface/buffalo_l`. These are not downloaded automatically. ComfyUI custom nodes that load them with
  InsightFace's own package keep them one folder deeper, in `<models>/insightface/models/buffalo_l`: copy or link the
  two files from there. Without the two files in its folder, `identity` stops with a usage error that says where to put
  them, before it decodes anything.

## Models and their terms

The package's licence covers its own code, not the model files it runs, which come with terms of their own. Check
them for your use:

- **RAFT-large** (`raft_large_C_T_SKHT_V2-ff5fadd5.pth`): torchvision's weights, which `comfyui-video-denoise stabilize`
  and `load_raft` download from `download.pytorch.org` on first use. torchvision trained them on FlyingChairs and
  FlyingThings3D and fine-tuned them on Sintel, KITTI, HD1K and FlyingThings3D. Its documentation says that its
  pre-trained models "may have their own licenses or terms and conditions derived from the dataset used for training"
  and that "It is your responsibility to determine whether you have permission to use the models for your use case"
  ([torchvision's models](https://docs.pytorch.org/vision/stable/models.html)). FlyingChairs and FlyingThings3D are
  offered for research purposes only, KITTI under a non-commercial Creative Commons licence, and Sintel for
  non-commercial scientific research.
- **InsightFace's `buffalo_l`** (`det_10g.onnx` and `w600k_r50.onnx`), which only `comfyui_video_denoise.identity` and
  `comfyui-video-denoise identity` use. The package does not download them: you place them in
  `<models>/insightface/buffalo_l`. InsightFace offers the models it trained for non-commercial research purposes only,
  and, for its open-sourced face recognition models such as the `buffalo_l` package, asks to be contacted for
  licensing ([InsightFace's licence](https://github.com/deepinsight/insightface#license)).

## Development

In a clone of the repository, on Linux x86_64 or on macOS with Apple silicon (`uv.lock` leaves out Linux on aarch64,
where uv refuses to set up the environment):

```bash
make dev           # uv sync --all-extras: Python 3.13, every extra, the dev tools (torch on Linux is a CUDA build)
make check         # every gate below, without changing files
make lint          # ruff check (E, F, PL, D, C90, I, PT, ANN; line length 120)
make format        # ruff import sorting + ruff format (format-check only checks)
make ty            # ty type check of src and tests
make bandit        # security lint
make pytest        # the tests that run anywhere, with a coverage report
make pytest-gpu    # every test, including the ones that need CUDA, NVENC and the RAFT weights
make all           # format, then every gate
make build         # wheel + sdist in dist/
make release-requirements  # rewrite .github/requirements/twine.txt from twine.in (needs the network)
```

- All code, tests included, has Google-style docstrings and full type hints.
- Warnings fail the tests, which need ffmpeg 6.0 or newer (one uses `-display_rotation`).
- Checks inherit the caller's CPU affinity. On Linux, set `CPUS` to an allowed CPU list to pin a check, e.g.
  `make pytest CPUS=0-3`. An optional, untracked `local.mk` next to the Makefile is read first, for one machine's
  settings such as `CPUS ?= 0-3`.
- CI (`.github/workflows/ci.yml`) runs `make dev` and every gate except the GPU tests on GitHub's runners (Ubuntu
  24.04, no GPU): on pull requests, on pushes to `master`, weekly and on demand. The face-identity test runs there on
  InsightFace's `buffalo_l` models, fetched from their release and checked by sha256. A separate job runs `make dev`
  and the tests on Python 3.12 and 3.14 too, and merging does not wait for it. `make pytest-gpu` runs the GPU tests on
  a machine with CUDA.

### Releasing

A release is made from `master` by publishing a GitHub release, which runs `.github/workflows/release.yaml`. The
version is the one in `pyproject.toml`, and the release's tag is `v` and that version, such as `v0.1.0`. The one-time
setup on GitHub and on PyPI that the workflow relies on is described at the top of that file.

1. **A pull request for the release**, after an issue, as for any change. It sets the version unless it is set
   already (`uv version X.Y.Z --no-sync` updates `pyproject.toml` and `uv.lock`), and gives the version its section in
   `CHANGELOG.md`: `## Unreleased` becomes `## X.Y.Z` and the date, under a new, empty `## Unreleased`. Before it is
   merged, run the workflow by hand on its branch (Actions, Release, Run workflow). This dry run builds, checks and
   tests the files as a release would, uploads nothing, and says whether the changelog has the version's section.
2. **The GitHub release.** Once the pull request is merged, draft a new release on the repository's Releases page: type
   the new tag `vX.Y.Z` (created on publish), keep the target `master`, and paste the version's changelog section as
   the notes. Tick "Set as a pre-release" only for a pre-release, whose tag ends in `a`, `b` or `rc` and a number, such
   as `v0.2.0rc1`. Then publish it.

Publishing runs the workflow:

1. It checks the release: the repository is public, the release is not immutable, the tag is `v` and a version as
   PEP 440 spells it, the pre-release box matches the tag, the tag names the version in `pyproject.toml`,
   `CHANGELOG.md` has a section for that version, and the tagged commit is one of `master`'s own commits, not one
   merged in from a branch.
2. It builds the source distribution and the wheel once, with the uv that CI uses, and records their sha256 sums.
   Every later job compares the files it is given with that record before it uses them.
3. It checks the files: a pure-Python wheel of the version, the licence files in both archives and named by their
   metadata, and `twine check --strict`. It installs the wheel with every extra on Python 3.12, 3.13 and 3.14, next to
   the versions `uv.lock` pins, and runs the tests that need no GPU against it, from a folder without the sources.
4. It uploads both files to PyPI through trusted publishing: PyPI trusts this repository's `release.yaml` running in
   the `pypi` environment, which only `v*` tags may use, so no token is stored. Each file gets an attestation that
   names the workflow. Just before the upload, the job checks again that it holds the recorded files, and that the
   release is still published and its tag still names the commit the run built.
5. It attaches the same files to the GitHub release and confirms by sha256 that the release and PyPI hold exactly the
   files it built.

Keep the repository's immutable releases off: an immutable release takes no files once published. PyPI never takes a
file name twice, even after the file, the release or the whole project has been deleted, so a version's files can
never be replaced: a broken release can be yanked or deleted, and the fix is a new version. Hence the dry run.

If a run stops before "Publish to PyPI", nothing was uploaded. A failure that a re-run need not repeat, such as a
failed download or a lost runner, needs only "Re-run failed jobs". For a refusal of the release check or any other
failure, a re-run sees the release as it was first published, and editing a release starts no run, so follow the
failed job's message: usually, delete the release (and its tag, if the tag is wrong or must move), make the fix it
asks for, and publish again. Deleting a release does not stop its run: cancel the run before publishing again.

Once "Publish to PyPI" has started, use "Re-run failed jobs" on the same run. If the upload failed, the re-run sends
the files it built to PyPI again: PyPI accepts a file it already holds with the same bytes, and refuses one that
differs. GitHub allows re-runs for 30 days, and PyPI takes no new files for a version 14 days after its first upload.
Do not delete or unpublish the release meanwhile: both upload jobs check first that it is still published. If it
happens anyway, publish the release again on the same tag, at the same commit, cancel the run that starts, and re-run
the first run's failed jobs. If the tag was deleted too, first push it again at the commit the run built
(`git tag vX.Y.Z <commit>`, then `git push origin vX.Y.Z`): a tag that the release form creates lands on the tip of
`master`, which may be a later commit, and the re-run then stops because the tag moved. If "Attach to the release and
compare" finds a file on the release that differs from the build, delete that file from the release and re-run the
job. After GitHub's 30 days, the files PyPI lists for the version can still be attached to the release by hand.

## Contributing

Bug reports and questions are welcome as issues. Before you open a pull request, read
[CONTRIBUTING.md](https://github.com/mxlei01/comfyui-video-denoise/blob/master/CONTRIBUTING.md): a change starts with an
issue, and every commit subject names it, `Issue #N: <summary>`, which CI checks. Report a security problem
privately, as [SECURITY.md](https://github.com/mxlei01/comfyui-video-denoise/blob/master/SECURITY.md) explains.

## Layout

| Path | What |
|---|---|
| `src/comfyui_video_denoise/` | The package (see Python API) |
| `tests/` | pytest on synthetic clips; CPU unless marked `gpu`. ComfyUI and its server are replaced by stand-ins |
| `.github/` | The CI and release workflows (see Releasing), twine's hashed list and its input, and Dependabot |
| [`CHANGELOG.md`](https://github.com/mxlei01/comfyui-video-denoise/blob/master/CHANGELOG.md) | Changes |
| `CONTRIBUTING.md`, `SECURITY.md` | How to contribute, and how to report a vulnerability (see Contributing) |
| `LICENSE`, `THIRD_PARTY_NOTICES.txt` | The package's licence, and the notice of the code it follows (see Licence) |

## Licence

The package's own code is under the licence in
[`LICENSE`](https://github.com/mxlei01/comfyui-video-denoise/blob/master/LICENSE), which its metadata names. Two parts
of `comfyui_video_denoise.identity` follow InsightFace's MIT-licensed code, whose notice is kept in
[`THIRD_PARTY_NOTICES.txt`](https://github.com/mxlei01/comfyui-video-denoise/blob/master/THIRD_PARTY_NOTICES.txt).
ffmpeg, which the package runs as a separate program, and the model files (see Models and their terms) come with
licences and terms of their own.
