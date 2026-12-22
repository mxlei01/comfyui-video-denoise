"""How much noise a version removed, and what it did to detail, measured against the original.

All metrics are in 8-bit code values on luma, computed per frame pair and averaged. The luma is that of limited-range
Rec.709 video, to which other video is converted. Flow comes from the BASE (OpenCV DIS, forward-backward checked), so
every version is judged along the same true motion.

- ``crawl``: motion-compensated frame-to-frame change in flat areas (the "boiling").
- ``crawl_lf``: the same after a sigma-2.5 blur: the blotchy, slow crawl that still shows on a phone.
- ``grain``: fine high-pass in flat areas of a single frame.
- ``texture``: fine high-pass on edges and texture. Below the base = softer, above = sharper or invented.
- ``drift``: change of the sigma-4 blurred picture against the base: shape and tone changes, not noise.
- ``spikes``: 95th percentile of per-frame crawl; catches jumps such as batch boundaries.

Regions come from an optional ``.npz`` with ``P`` (person) and ``Hd`` (head) maps, uint8 (frames, h, w) from 0 to 255,
indexed by the clip's frame number: ``all``, ``bg``, ``body``, ``head`` and ``face`` (head and person). Without one,
only ``all`` is measured.

Needs the ``metrics`` extra (OpenCV).
"""

import _thread
import contextlib
import functools
import hashlib
import math
import multiprocessing
import multiprocessing.context
import multiprocessing.process
import multiprocessing.spawn
import os
import queue
import threading
import tokenize
import traceback
import zipfile
from collections.abc import Generator, Iterable, Mapping
from concurrent.futures import CancelledError, Future, ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .video import VideoInfo, _file_name, decode_luma, probe

REGIONS = ("all", "bg", "body", "head", "face")
METRICS = ("crawl", "crawl_lf", "grain", "texture", "drift")


@dataclass(frozen=True)
class Source:
    """A video and the frame in it where the compared window starts.

    Raises:
        ValueError: "<path>: the window cannot start at frame <first>, before frame 0", if ``first`` is negative.

    """

    path: Path
    first: int = 0

    def __post_init__(self) -> None:
        """Refuse a window that starts before the file does, which ffmpeg would read from frame 0."""
        if self.first < 0:
            raise ValueError(f"{self.path}: the window cannot start at frame {self.first}, before frame 0")


def default_workers() -> int:
    """Return the default number of measuring processes: a quarter of the CPUs this process may use, at most 48.

    The CPUs it may use are those of its affinity (as set with ``taskset``) where the platform reports it, and all
    the machine's CPUs elsewhere.

    """
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    return max(1, min(48, (cpus or 4) // 4))


def check_sizes(
    sources: Iterable[Source],
    width: int,
    height: int,
    n: int | None = None,
    infos: Mapping[Path, VideoInfo] | None = None,
) -> None:
    """Check that the frames of every source are ``width`` x ``height``, reading each file's size with ffprobe.

    Given ``n``, check too that every source has the window's frames: ``n`` from its first frame. Each file is read
    once, for its size and its length.

    Args:
        sources: the videos, each with the frame where its window starts.
        width: the frame width every file must have.
        height: the frame height every file must have.
        n: frames in the window; None checks the frame sizes only.
        infos: what :func:`~comfyui_video_denoise.video.probe` gave for files read already, by path; they are not
            read again.

    Raises:
        ValueError: naming the first file that ffprobe cannot read or that has no video stream (see
            :func:`~comfyui_video_denoise.video.probe`), or whose frames are of another size, with its size and the
            expected one; else, given ``n``, the first source whose file ends before its window does, with the file's
            length, the first frame and ``n``.

    """
    sources = list(sources)
    known = dict(infos or {})
    for path in dict.fromkeys(Path(s.path) for s in sources):
        if path not in known:
            known[path] = probe(path)
        info = known[path]
        if (info.width, info.height) != (width, height):
            raise ValueError(f"{path}: frames are {info.width}x{info.height}, expected {width}x{height}")
    if n is None:
        return
    for s in sources:
        frames = known[Path(s.path)].frames
        if s.first + n > frames:
            raise ValueError(f"{s.path} has {frames} frames, too few for a window of {n} from frame {s.first}")


_MAP_AXES = 3  # a region array has a map for each frame: frames, height, width


def _map_count(regions: str | os.PathLike, key: str) -> int:
    """Return how many maps the array ``key`` of the ``.npz`` file ``regions`` holds, reading only its header.

    Raises:
        OSError: if ``regions`` cannot be read, as when it does not exist.
        ValueError: naming the file, and the array where it is the one at fault, if ``regions`` is not an ``.npz``
            file, has no array ``key``, or that array is not a NumPy array of numbers with one map (a height and a
            width, both positive) for each frame.

    """
    try:
        with zipfile.ZipFile(regions) as z:
            name = f"{key}.npy" if f"{key}.npy" in z.namelist() else key  # numpy.load takes either name
            with z.open(name) as f:
                version = np.lib.format.read_magic(f)
                one, two = np.lib.format.read_array_header_1_0, np.lib.format.read_array_header_2_0
                shape, _, dtype = (one if version == (1, 0) else two)(f)
    except zipfile.BadZipFile:
        raise ValueError(f"{regions} is not an .npz file") from None
    except KeyError:  # what ZipFile.open raises for a name the archive does not hold
        raise ValueError(f"{regions} has no {key} array") from None
    except (ValueError, SyntaxError, tokenize.TokenError):  # what NumPy raises for a member that is no array file
        raise ValueError(f"the {key} array in {regions} is not a NumPy array") from None
    if not shape:
        raise ValueError(f"the {key} array in {regions} is a single value, with no frame axis")
    if len(shape) != _MAP_AXES:
        raise ValueError(f"the {key} array in {regions} has shape {shape}, not one map (height, width) per frame")
    if min(shape[1:]) < 1:
        raise ValueError(f"the {key} array in {regions} has shape {shape}. Each map needs a positive height and width")
    if dtype.kind not in "iuf":  # integers and floating-point numbers; True would count as 1 of 255, so as outside
        raise ValueError(f"the {key} array in {regions} holds {dtype}, not numbers from 0 to 255")
    return shape[0]


def check_region_maps(regions: str | os.PathLike, keys: Iterable[str], frames: Iterable[int]) -> None:
    """Check that the ``.npz`` file ``regions`` holds a map in each of the arrays ``keys`` for each of ``frames``.

    Only the arrays' headers are read, not the maps.

    Args:
        regions: the region maps (see the module docstring).
        keys: the arrays that are read, such as ``("P", "Hd")``.
        frames: the clip frame numbers whose maps are read.

    Raises:
        OSError: if ``regions`` cannot be read, as when it does not exist.
        ValueError: naming the file, and the array where it is the one at fault, if it is not an ``.npz`` file, lacks
            one of the arrays ``keys``, or one is not a NumPy array of numbers with a map, of a height and width of
            at least 1, for each frame; else naming the array with the fewest maps, how many it holds and the first map
            it lacks.

    """
    counts = {key: _map_count(regions, key) for key in keys}
    key = min(counts, key=counts.__getitem__)
    missing = next((t for t in frames if t >= counts[key]), None)
    if missing is not None:
        raise ValueError(f"{regions} has {counts[key]} {key} maps, but the window needs map {missing}")


def rstd(x: np.ndarray) -> float:
    """Robust standard deviation (1.4826 x median absolute deviation); NaN under 500 samples."""
    if x.size < 500:
        return float("nan")
    m = np.median(x)
    return float(1.4826 * np.median(np.abs(x - m)))


def _summarize(values: list[float], percentile: float | None = None) -> float:
    """Return the mean of the ``values`` that are not NaN, or their ``percentile``; NaN if every one is NaN.

    Where every value is NaN, NumPy's ``nanmean`` and ``nanpercentile`` give NaN with a RuntimeWarning ("Mean of empty
    slice", "All-NaN slice encountered"); this gives it without one. Otherwise it gives what they give.

    """
    if all(math.isnan(x) for x in values):
        return math.nan
    return float(np.nanmean(values) if percentile is None else np.nanpercentile(values, percentile))


_G: dict = {}


class _RemoteTraceback(Exception):
    """The traceback of an error in a measuring process, as text: the cause given to the error raised for it.

    A traceback cannot go from one process to another, but its text can: it is shown between triple quotes, as
    concurrent.futures shows the traceback of a task's error.

    """

    def __str__(self) -> str:
        """Return the traceback between triple quotes, each on a line of its own."""
        return f'\n"""\n{self.args[0]}"""'


def _init(caches: dict[str, str], regions: str | None, width: int, height: int, region_first: int) -> None:
    """Set up a measuring process: what :func:`_work` reads, and the region maps, loaded once.

    An error is kept, with its traceback as text, for :func:`_start_error` and :func:`_work` to report, not raised
    here: the process would end, and its pool would say only that a process had ended, not why.

    """
    _G.update(caches=caches, W=width, H=height, region_first=region_first, P=None, Hd=None, error=None, trace=None)
    step = "start"
    try:
        import cv2

        cv2.setNumThreads(1)
        if regions:
            step = f"load the region maps in {regions}"
            z = np.load(regions)
            _G["P"], _G["Hd"] = z["P"], z["Hd"]
    except Exception as e:  # every error: one that escaped would end the process, and the pool would not say why
        _G["error"] = f"a measuring process could not {step}: {type(e).__name__}: {e}"
        _G["trace"] = "".join(traceback.format_exception(e))


def _start_error() -> tuple[str, str] | None:
    """Return the error :func:`_init` kept in this measuring process and its traceback, or None if it was set up."""
    return None if _G["error"] is None else (_G["error"], _G["trace"])


def _work(t: int) -> dict:
    """Return the metrics of the frame pair (t, t+1), t counted from the start of the window.

    Raises:
        RuntimeError: with the error :func:`_init` kept, if the process could not be set up, chained from that error's
            traceback.

    """
    if _G["error"]:
        raise RuntimeError(_G["error"]) from _RemoteTraceback(_G["trace"])
    import cv2

    w, h = _G["W"], _G["H"]
    y = {v: np.load(p, mmap_mode="r") for v, p in _G["caches"].items()}

    def frame(v: str, i: int) -> np.ndarray:
        return y[v][i].astype(np.float32) / 4.0

    b0, b1 = frame("base", t), frame("base", t + 1)
    g0 = np.clip(b0, 0, 255).astype(np.uint8)
    g1 = np.clip(b1, 0, 255).astype(np.uint8)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)  # ty: ignore[missing-attribute]
    f = dis.calc(g0, g1, None)
    bw = dis.calc(g1, g0, None)
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mx, my = xx + f[..., 0], yy + f[..., 1]
    b_at = cv2.remap(bw, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    err = np.hypot(f[..., 0] + b_at[..., 0], f[..., 1] + b_at[..., 1])
    inb = (mx >= 1) & (mx <= w - 2) & (my >= 1) & (my <= h - 2)
    gb = cv2.GaussianBlur(b0, (0, 0), 1.2)
    gm = np.hypot(cv2.Sobel(gb, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gb, cv2.CV_32F, 0, 1, ksize=3))
    q60, q85 = np.quantile(gm[::4, ::4], [0.6, 0.85])
    flat, tex = gm < q60, gm > q85
    border = np.zeros((h, w), bool)
    border[24:-24, 24:-24] = True
    ok = inb & (err < 0.5) & flat & border
    frame_no = _G["region_first"] + t  # region maps are indexed on the full clip
    regs = {"all": border}
    if _G["P"] is not None:
        p = cv2.resize(_G["P"][frame_no].astype(np.float32) / 255, (w, h))
        hd = cv2.resize(_G["Hd"][frame_no].astype(np.float32) / 255, (w, h))
        regs.update(
            {
                "bg": (p < 0.2) & border,
                "body": (p > 0.6) & (hd < 0.3) & border,
                "head": (hd > 0.6) & border,
                "face": (hd > 0.6) & (p > 0.5) & border,
            }
        )
    lp_b = cv2.GaussianBlur(b0, (0, 0), 4.0)
    out: dict = {"t": frame_no}
    for v in y:
        y0, y1 = frame(v, t), frame(v, t + 1)
        y1w = cv2.remap(y1, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        d = y0 - y1w
        dl = cv2.GaussianBlur(y0, (0, 0), 2.5) - cv2.GaussianBlur(y1w, (0, 0), 2.5)
        hp = y0 - cv2.GaussianBlur(y0, (0, 0), 2.0)
        lp = cv2.GaussianBlur(y0, (0, 0), 4.0)
        r = {}
        for k, m in regs.items():
            r[k] = {
                "crawl": rstd(d[ok & m]),
                "crawl_lf": rstd(dl[ok & m]),
                "grain": rstd(hp[flat & m]),
                "texture": float(np.sqrt(np.mean(hp[tex & m] ** 2))) if (tex & m).sum() > 500 else float("nan"),
                "drift": float(np.mean(np.abs(lp - lp_b)[m])) if m.sum() > 500 else float("nan"),
            }
        out[v] = r
    return out


# The number of the luma caches' format, a part of their names: raised whenever what a cache holds changes.
_CACHE_FORMAT = 3  # every video as limited-range Rec.709 luma


def cache_name(source: Source, n: int) -> str:
    """Return the file name of a source's luma cache.

    Include the file's inode number, size and modification time as well as the path, window and format. The inode number
    tells a file apart that was moved over another one where a move leaves the change time alone (HFS+). Leave out the
    device number: a disk can get another one each time it is mounted, and the cache of an unchanged video would not be
    found again. The change time can move when a file manager adds metadata: check it when reusing the file (see
    :func:`~comfyui_video_denoise.video.decode_luma`), so that the cache name stays stable.

    """
    p = Path(_file_name(source.path)).resolve()
    stat = p.stat()
    key = f"{_CACHE_FORMAT}|{p}|{source.first}|{n}|{stat.st_ino}|{stat.st_size}|{stat.st_mtime_ns}"
    return f"{p.stem[:40]}-{hashlib.sha1(os.fsencode(key), usedforsecurity=False).hexdigest()[:12]}.y.npy"


def _decode_jobs(
    sources: dict[str, Source], caches: dict[str, str], width: int, height: int, n: int
) -> list[tuple[str, str, int, int, int, int]]:
    """Return the :func:`decode_luma` arguments of each distinct cache in ``caches`` (label -> cache file).

    Labels that share a file and window share its cache, which is decoded once rather than once per label. The path
    is an exact ``str`` and the numbers exact ``int`` s, which a decoding process reads back whatever kinds of path and
    number the caller gave (classes of the caller's main module included).

    """
    jobs = {
        c: (str(os.fspath(sources[v].path)), c, int(width), int(height), int(sources[v].first), int(n))
        for v, c in caches.items()
    }
    return list(jobs.values())


_MAIN_KEYS = ("init_main_from_name", "init_main_from_path")  # what tells a new process to import the main module
_STARTING = threading.Lock()  # one start at a time, so that each puts back the function it replaced
_THIS_THREAD = threading.local()  # .starting: whether this thread is starting one of evaluate's processes


def _end_with_parent() -> None:
    """Wait until the process that started this one has ended, then end this one at once."""
    parent = multiprocessing.parent_process()
    if parent is not None:
        parent.join()
        os._exit(1)


# The private parts of multiprocessing that these classes rely on, which
# test_multiprocessing_names_the_main_module_as_evaluate_expects checks:
# - the classes ForkServerProcess and ForkServerContext of multiprocessing.context. Where there is no fork server, as
#   on Windows, they are missing: these classes then stand on multiprocessing's base classes, and evaluate raises
#   before it uses them.
# - multiprocessing.spawn.get_preparation_data, which a process that starts calls as an attribute of that module, in
#   the thread that starts it, for what it sends the new process; and that function's keys init_main_from_name and
#   init_main_from_path, which name the main module the new process imports.
# And of concurrent.futures: that a ProcessPoolExecutor makes its processes with its context's Process, which the
# tests of a program without a main guard and of a killed caller would show if it stopped.
class _Process(getattr(multiprocessing.context, "ForkServerProcess", multiprocessing.process.BaseProcess)):
    """A process of :func:`evaluate`'s: it does not run the caller's main module again, and it ends with the caller.

    multiprocessing starts each new process (other than by fork) by running the main module of the program that
    started it again: a script without an ``if __name__ == "__main__":`` guard would run again in each one, and a
    program read from standard input, which has no file, would end each one before it starts. These processes need
    nothing from it, so what they are sent does not name it. The main module itself is left as it is.

    """

    def start(self) -> None:
        """Start the process; from the main thread, in a thread of its own, killing the process if the wait stops.

        Ctrl-C raises KeyboardInterrupt in the main thread. Raised while that thread itself starts a process, once
        the fork server has made the process but before its id is known here, it would leave the process running,
        unknown to its pool and to :meth:`_Context.killed_on_error`. So a start from the main thread runs to its end in
        another thread, which Ctrl-C does not interrupt; if the main thread stops waiting for it (Ctrl-C, or any other
        error), the process is killed as soon as it has started, and the error is raised on. The program waits for
        that start as it ends: one that hangs takes a further Ctrl-C there. Any other thread, which Ctrl-C does not
        interrupt either, starts the process itself: a daemon thread's start does not keep the program from ending.

        """
        if threading.current_thread() is not threading.main_thread():
            self._start_without_main()
            return
        given_up: list[bool] = []  # appended to, which a second Ctrl-C cannot leave half done
        errors: list[BaseException] = []
        # Waited for, not joined: on Python 3.12, a join() that Ctrl-C interrupts takes the thread for ended, and the
        # program then no longer waits for it as it ends.
        ended = threading.Event()

        def start_here() -> None:
            """Start the process in this thread, keeping its error; kill it if the waiting thread has given up."""
            try:
                self._start_without_main()
            except BaseException as error:  # every error, to be raised in the thread that waits
                errors.append(error)
            else:
                if given_up:
                    self.kill()
            finally:
                ended.set()

        try:
            threading.Thread(target=start_here, daemon=False).start()  # not a daemon: the program waits for it
            ended.wait()
            if errors:
                raise errors.pop()
        except BaseException:
            given_up.append(True)
            if self.pid is not None:  # started before start_here could see that this thread had given up
                self.kill()
            raise

    def _start_without_main(self) -> None:
        """Start the process, sending it what multiprocessing sends a new one, except the name of the main module.

        While it starts, ``multiprocessing.spawn.get_preparation_data`` is replaced by a function that leaves the main
        module out of what it returns in this thread only: in every other thread it returns what it always does.

        """
        with _STARTING:
            prepare = multiprocessing.spawn.get_preparation_data

            def without_main(name: str) -> dict[str, Any]:
                """Return what ``prepare`` does, without the main module while this thread starts one of these."""
                data = prepare(name)
                if getattr(_THIS_THREAD, "starting", False):
                    for key in _MAIN_KEYS:
                        data.pop(key, None)
                return data

            try:
                # setattr: ty types the attribute as that one function, and would refuse another of the same signature
                setattr(multiprocessing.spawn, "get_preparation_data", without_main)
                _THIS_THREAD.starting = True
                super().start()
            finally:
                _THIS_THREAD.starting = False
                if multiprocessing.spawn.get_preparation_data is without_main:  # else replaced by someone else since
                    multiprocessing.spawn.get_preparation_data = prepare

    def run(self) -> None:
        """Do the process's work, and end the process at once if the process that started it ends first.

        A pool's process waits for its next task for as long as its pool lives, and nothing else would tell it that
        the caller has gone (killed, say): it would wait for ever, and keep the fork server and the resource tracker
        running too.

        """
        threading.Thread(target=_end_with_parent, daemon=True).start()
        super().run()


class _Context(getattr(multiprocessing.context, "ForkServerContext", multiprocessing.context.BaseContext)):
    """The fork-server context of one :func:`evaluate`: its processes are :class:`_Process` es, which it keeps."""

    def __init__(self) -> None:
        self._processes: list[_Process] = []

    def Process(self, *args: Any, **kwargs: Any) -> _Process:
        """Return a new process, from the arguments :class:`multiprocessing.Process` takes, and keep it."""
        process = _Process(*args, **kwargs)
        self._processes.append(process)
        return process

    @contextlib.contextmanager
    def killed_on_error(self) -> Generator[None]:
        """Kill this context's processes at once if the block raises, Ctrl-C included, and raise on.

        A pool that ends with its block waits for the tasks its processes run, which can take as long as decoding a
        whole window.

        """
        try:
            yield
        except BaseException:
            for process in self._processes:
                if process.is_alive():
                    process.kill()
            raise


def _results(futures: list[Future]) -> list:
    """Return the results of ``futures`` in their order; raise the first error among them as soon as one fails.

    A future that was cancelled fails with CancelledError.

    Ctrl-C raises KeyboardInterrupt in the main thread between two bytecodes (as a function starts, a loop goes round
    or a call returns) or in a call that waits (a lock's acquire, the queue's get below), and one raised just after a
    lock was taken leaves that lock held for ever. The pool's manager thread takes a future's lock to end it, also when
    the pool breaks as :meth:`_Context.killed_on_error` kills its processes, and the pool's shutdown waits for that
    thread; every public method of a future takes that lock, and concurrent.futures.wait takes the locks of all. So
    the thread that waits here takes no future's lock. Each future, once done, puts its outcome into a
    queue.SimpleQueue from a callback, which runs in the thread that ends the future, or at once in the thread that
    adds it if the future has ended already. A thread started with _thread.start_new_thread adds those callbacks:
    threading.Thread.start takes threading's locks in the thread that calls it, which a Ctrl-C can leave held (the
    lock of the event it waits on until the new thread runs, and on Python 3.14 one that every thread takes as it
    starts and as it ends). This thread only takes the outcomes from the queue. On Python 3.13 and 3.14 the queue's
    get and put take no lock that a KeyboardInterrupt can leave held; on 3.12 a get that Ctrl-C interrupts leaves the
    queue's own lock held, but put only releases that lock and never waits for it, and the queue belongs to this
    call. Only those other threads, which Ctrl-C does not interrupt, take the futures' locks.

    What is left is outside this function, in the standard library code that the calling thread runs to hand a task to
    a pool (ProcessPoolExecutor.submit, which also starts the pool's manager thread and, through
    :meth:`_Process.start`, its processes) and, on Python 3.14, to shut the pool down. A KeyboardInterrupt raised there
    just after a lock is taken, before the ``with`` statement that would release it is set up, leaves the lock held,
    and the program then waits, in the pool's shutdown or as it ends, until one to three further Ctrl-Cs end it. On
    every version that is the lock of the pool's queue of work ids (the manager thread and the pool's shutdown wait
    for it) and the lock of the event that threading.Thread.start, or :meth:`_Process.start`, waits on (the new thread
    can then neither start nor end, and the program waits for it as it ends); on Python 3.14, where a ``with``
    statement takes its lock through a call after which Ctrl-C is taken, also the pool's shutdown and wake-up locks,
    threading's lock of its threads and the lock of multiprocessing's resource tracker. Each of these windows is a few
    bytecodes wide.

    Raises:
        BaseException: the first error among the futures, as soon as it comes; CancelledError for a future that was
            cancelled.

    """
    outcomes: queue.SimpleQueue[tuple[int, BaseException | None, Any]] = queue.SimpleQueue()

    def report(index: int, future: Future) -> None:
        """Put the outcome of ``future``, which is done, into ``outcomes``: ``index``, then its error or its result."""
        if future.cancelled():
            outcomes.put((index, CancelledError(), None))
        elif (error := future.exception()) is not None:
            outcomes.put((index, error, None))
        else:
            outcomes.put((index, None, future.result()))

    def add_callbacks() -> None:
        """Have each future report its outcome once it is done (at once, if it is done already)."""
        for index, future in enumerate(futures):
            future.add_done_callback(functools.partial(report, index))

    _thread.start_new_thread(add_callbacks, ())
    results: list = [None] * len(futures)
    for _ in futures:
        index, error, result = outcomes.get()
        if error is not None:
            raise error
        results[index] = result
    return results


def evaluate(
    sources: dict[str, Source],
    *,
    n: int,
    width: int,
    height: int,
    cache_dir: str | os.PathLike,
    regions: str | os.PathLike | None = None,
    region_first: int = 0,
    workers: int | None = None,
) -> dict:
    """Measure every source against ``sources["base"]`` over ``n`` frames.

    The decoding and measuring processes do not import the caller's main module, so a script that calls this needs
    no ``if __name__ == "__main__":`` guard, and a program read from standard input can call it too, also from two
    threads at once. The main module itself is left as it is: only what each process is sent as it starts leaves it
    out (one start at a time), so other threads can still use it, pickle what it defines and start processes of their
    own. An error in one of the processes, or an interrupt (Ctrl-C), kills the others at once instead of waiting for
    their tasks, also one that is still starting. If the caller is killed, its processes end too, as do the fork
    server and the resource tracker.

    Args:
        sources: label -> :class:`Source`; must include ``"base"``.
        n: frames in the window, at least 2 (n - 1 frame pairs are measured).
        width: frame width, which every source must have.
        height: frame height, which every source must have.
        cache_dir: where decoded luma is cached (regenerable, can be large).
        regions: optional ``.npz`` with person/head maps (see the module docstring); one map per frame pair is read,
            the maps ``region_first`` to ``region_first + n - 2``.
        region_first: the clip frame number of the window's first frame, for indexing ``regions``; 0 or more.
        workers: measuring processes (default, and for 0: :func:`default_workers`).

    Returns:
        ``{"summary": {label: {region: {metric: value}}}, "per_frame_crawl_all": {label: [...]},
        "per_frame_crawl_face": {label: [...]}, "frames": [frame numbers]}``.

    Raises:
        ValueError: if ``sources`` has no ``"base"``, if ``n`` is below 2, ``region_first`` or ``workers`` below 0,
            if a source's frames are not ``width`` x ``height``, if a source's file ends before its window does, or
            if :func:`check_region_maps` refuses ``regions``, which needs the arrays ``P`` and ``Hd`` with a map for
            each frame of the window (all checked before anything is decoded).
        OSError: if ``regions`` cannot be read, as when it does not exist (also before anything is decoded).
        RuntimeError: if a measuring process cannot start, as when the arrays of ``regions`` cannot be loaded although
            their headers read (corrupt data, for example), naming what failed: "a measuring process could not load
            the region maps in <regions>: <the error>"; its cause shows the traceback of that error in the process.
        concurrent.futures.process.BrokenProcessPool: a RuntimeError, if a decoding or measuring process ends
            without its result, as when it is killed for using too much memory: "A process in the process pool was
            terminated abruptly while the future was running or pending."

    """
    if "base" not in sources:
        raise ValueError("sources must include 'base'")
    if n < 2:
        raise ValueError(f"n must be at least 2, as evaluate measures frame pairs; got {n}")
    if region_first < 0:
        raise ValueError(f"region_first must be at least 0, got {region_first}")
    if workers is not None and workers < 0:
        raise ValueError(f"workers must be at least 0 (0 or None: the default count), got {workers}")
    labels = ["base"] + [v for v in sources if v != "base"]
    cache_dir = Path(cache_dir)
    caches = {v: str(cache_dir / cache_name(sources[v], n)) for v in labels}
    check_sizes((sources[v] for v in labels), width, height, n)
    if regions:
        check_region_maps(regions, ("P", "Hd"), range(region_first, region_first + n - 1))
    jobs = _decode_jobs(sources, caches, width, height, n)
    # What the measuring processes call each label: its position. The labels themselves stay here, so that one of a
    # class of the caller's own, or one that reads like the frame number's key in a result, "t", cannot go wrong.
    sent = {v: "base" if v == "base" else str(i) for i, v in enumerate(labels)}
    # The workers start from a fork server, not as forks of this process: a fork of a process whose thread pools
    # (OpenCV, torch, onnxruntime) are running can wait forever on a lock one of those threads held.
    multiprocessing.get_context("forkserver")  # a ValueError where there is no fork server (Windows)
    ctx = _Context()
    ctx.set_forkserver_preload([__name__])  # this module, not the default __main__, which may be any script
    # A pool's processes end by themselves when its block ends, after their tasks: a pool that terminated them would
    # lose a coverage run's data, which each saves as it exits. After an error or an interrupt they are killed at once
    # instead. A process that dies (killed for using too much memory, say) breaks its pool, which raises
    # BrokenProcessPool instead of waiting for ever for that process's result.
    with ProcessPoolExecutor(min(8, len(jobs)), mp_context=ctx) as pool, ctx.killed_on_error():
        _results([pool.submit(decode_luma, *job) for job in jobs])
    with (
        ProcessPoolExecutor(
            workers or default_workers(),
            mp_context=ctx,
            initializer=_init,
            # plain values, as in the decoding jobs; each label goes as the position kept for it above
            initargs=(
                {sent[v]: c for v, c in caches.items()},
                str(regions) if regions else None,
                int(width),
                int(height),
                int(region_first),
            ),
        ) as pool,
        ctx.killed_on_error(),
    ):
        # The processes all start the same way, and start only as tasks come, so one is asked first: after an error,
        # no frames are sent and no other process starts.
        failed = _results([pool.submit(_start_error)])[0]
        per = [] if failed else _results([pool.submit(_work, t) for t in range(n - 1)])
    if failed:
        error, trace = failed
        raise RuntimeError(error) from _RemoteTraceback(trace)
    regs = [k for k in REGIONS if k in per[0]["base"]]
    of = {v: [r[sent[v]] for r in per] for v in labels}  # each label's result for every frame pair
    summary = {v: {k: {m: _summarize([r[k][m] for r in of[v]]) for m in METRICS} for k in regs} for v in labels}
    for v in labels:
        for k in regs:
            summary[v][k]["spikes"] = _summarize([r[k]["crawl"] for r in of[v]], 95)
    return {
        "summary": summary,
        "per_frame_crawl_all": {v: [r["all"]["crawl"] for r in of[v]] for v in labels},
        "per_frame_crawl_face": {v: [r["face"]["crawl"] for r in of[v]] for v in labels} if "face" in regs else {},
        "frames": [r["t"] for r in per],
    }


def table(summary: dict, labels: list[str], metric: str, ratio: bool = True) -> str:
    """Markdown table of one metric for each label and region; ratios are relative to ``base``.

    A change that cannot be computed, against a base value of 0 or NaN or from a NaN value, reads n/a.

    """
    regs = [k for k in REGIONS if k in summary["base"]]
    head = "| version | " + " | ".join(regs) + " |\n|---|" + "---|" * len(regs) + "\n"
    rows = []
    for v in labels:
        cells = []
        for k in regs:
            x = summary[v][k][metric]
            if ratio:
                base = summary["base"][k][metric]
                if v == "base":
                    cells.append(f"{base:.2f}")
                elif base == 0 or math.isnan(base) or math.isnan(x):
                    cells.append("n/a")
                else:
                    cells.append(f"{(x / base - 1) * 100:+.0f}%")
            else:
                cells.append(f"{x:.2f}")
        rows.append(f"| {v} | " + " | ".join(cells) + " |")
    return head + "\n".join(rows) + "\n"


def report(summary: dict, title: str) -> str:
    """Return the standard markdown report: one table per metric, base first."""
    labels = ["base"] + [v for v in summary if v != "base"]
    md = [
        f"# {title}\n",
        "Change vs the original (first row = original's absolute value, 8-bit code values).",
        "Lower is better for crawl, crawl_lf, grain, spikes. texture: below 0% softer, above 0% sharper/invented.",
        "drift is absolute (code values of blurred-picture change).\n",
    ]
    for m, name in (
        ("crawl", "Crawl (frame-to-frame boiling)"),
        ("crawl_lf", "Phone-scale crawl (blotchy, sigma 2.5)"),
        ("grain", "Grain within each frame"),
        ("spikes", "Crawl spikes (95th percentile frame)"),
        ("texture", "Edge/texture energy"),
    ):
        md.append(f"## {name}\n\n" + table(summary, labels, m))
    md.append("## Drift from the original (absolute)\n\n" + table(summary, labels, "drift", ratio=False))
    return "\n".join(md)
