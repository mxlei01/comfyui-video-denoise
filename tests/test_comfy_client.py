"""Test the ComfyUI API client against a small stand-in for a ComfyUI server."""

import json
import re
import socket
import threading
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, cast

import pytest

from comfyui_video_denoise.comfy_client import ComfyClient, PartiallyQueuedError

OUTPUTS = {
    "9": {
        "images": [
            {"filename": "a.png", "subfolder": "x", "type": "output"},
            {"filename": "preview.png", "subfolder": "", "type": "temp"},
        ]
    },
    "12": {"gifs": [{"filename": "clip.mp4", "subfolder": "", "type": "output"}]},
}
# ComfyUI's node errors for an output node whose input is not connected
NODE_ERRORS = {
    "9": {
        "errors": [
            {
                "type": "required_input_missing",
                "message": "Required input is missing",
                "details": "images",
                "extra_info": {"input_name": "images"},
            }
        ],
        "dependent_outputs": ["9"],
        "class_type": "PreviewImage",
    }
}


class FakeComfy(ThreadingHTTPServer):
    """Answers the calls the client makes the way ComfyUI does, and records them."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.calls: list[tuple[str, str, Any]] = []
        self.polls_left = 2  # history polls that report the prompt p1 as unfinished; the queue holds it until it is
        self.late_reads = 0  # history reads of the prompt "late", which finishes after the first one
        self.stats_code = 200  # the HTTP status /system_stats answers with
        self.hang_up = False  # read and record each request, then close the connection without an answer

    @property
    def url(self) -> str:
        """Return the server's base URL."""
        return f"http://127.0.0.1:{self.server_address[1]}"


class _Handler(BaseHTTPRequestHandler):
    """Routes one request of the fake ComfyUI server."""

    def _reply(self, code: int, body: object | None) -> None:
        data = b"" if body is None else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        """Answer /system_stats, /queue and /history/<id>."""
        server = cast(FakeComfy, self.server)
        server.calls.append(("GET", self.path, None))
        if server.hang_up:
            return
        if self.path == "/system_stats":
            self._reply(server.stats_code, {"system": {}})
        elif self.path == "/queue":  # p1 while the history polls find it unfinished: waiting at the first, then running
            item = [0, "p1", {}, {}, ["9"]]  # as ComfyUI lists a prompt: number, id, graph, extra data, outputs
            running = server.polls_left == 0
            self._reply(200, {"queue_running": [item] if running else [], "queue_pending": [] if running else [item]})
        elif self.path == "/history/nostatus":  # an entry whose status ComfyUI recorded as null
            self._reply(200, {"nostatus": {"status": None, "outputs": OUTPUTS}})
        elif self.path == "/history/late":  # finished, and in neither the history nor the queue, on the first read
            server.late_reads += 1
            entry = {"status": {"status_str": "success", "completed": True}, "outputs": OUTPUTS}
            self._reply(200, {"late": entry} if server.late_reads > 1 else {})
        elif self.path == "/history/failed":
            messages = [
                ["execution_start", {}],
                ["execution_error", {"node_type": "KSampler", "exception_message": "OOM"}],
            ]
            self._reply(200, {"failed": {"status": {"status_str": "error", "messages": messages}}})
        elif self.path == "/history/interrupted":  # cancelled by the user: an error without an execution_error
            interrupted = {"prompt_id": "interrupted", "node_id": "3", "node_type": "KSampler", "executed": []}
            messages = [["execution_start", {"prompt_id": "interrupted"}], ["execution_interrupted", interrupted]]
            status = {"status_str": "error", "completed": False, "messages": messages}
            self._reply(200, {"interrupted": {"status": status, "outputs": {}}})
        elif self.path == "/history/p1" and server.polls_left == 0:
            self._reply(200, {"p1": {"status": {"status_str": "success", "completed": True}, "outputs": OUTPUTS}})
        else:
            server.polls_left -= 1
            self._reply(200, {})

    def do_POST(self) -> None:
        """Answer /prompt (queue or reject a graph) and /free."""
        server = cast(FakeComfy, self.server)
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        server.calls.append(("POST", self.path, payload))
        if server.hang_up:
            return
        graph = payload.get("prompt", {})
        if self.path == "/free":
            self._reply(200, None)
        elif "invalid" in graph:  # no output node validated: ComfyUI refuses the graph and queues nothing
            error = {
                "type": "prompt_outputs_failed_validation",
                "message": "Prompt outputs failed validation",
                "details": "Required input is missing: images",
                "extra_info": {},
            }
            self._reply(400, {"error": error, "node_errors": NODE_ERRORS})
        elif "partial" in graph:  # some output nodes validated: ComfyUI queues those and lists the others' errors
            self._reply(200, {"prompt_id": "p2", "number": 1, "node_errors": NODE_ERRORS})
        elif "unqueued" in graph:  # node errors and no prompt id: nothing was queued (not an answer ComfyUI gives)
            self._reply(200, {"number": 1, "node_errors": NODE_ERRORS})
        else:
            self._reply(200, {"prompt_id": "p1", "number": 0, "node_errors": {}})

    def log_message(self, format: str, *args: object) -> None:
        """Keep the test output quiet."""


@pytest.fixture
def comfy() -> Iterator[FakeComfy]:
    """Run the fake ComfyUI server in a thread for one test."""
    server = FakeComfy()
    # a short poll interval: shutdown() waits for the serving loop's next check, 0.5 s by default
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()
    thread.join()


def test_queue_wait_and_output_files(comfy: FakeComfy) -> None:
    """Check a whole run: queue a graph, poll its history until it is done, list its output files."""
    client = ComfyClient(comfy.url + "/")
    assert client.alive()
    prompt_id = client.queue({"1": {"class_type": "LoadImage", "inputs": {}}})
    assert prompt_id == "p1"
    ticks: list[int] = []
    entry = client.wait(prompt_id, poll=0.01, on_tick=lambda: ticks.append(1))
    assert len(ticks) == 2  # two polls found it still running
    assert ComfyClient.output_files(entry) == [("x", "a.png"), ("", "clip.mp4")]  # temp previews are left out
    posted = [c for c in comfy.calls if c[1] == "/prompt"]
    assert posted[0][2]["client_id"] == client.client_id


def test_output_files_lists_every_saved_file() -> None:
    """Check that saved images and videos are all listed, several per node, also without a type or subfolder."""
    entry = {
        "outputs": {
            "3": {
                "images": [
                    {"filename": "f_0001.png", "subfolder": "seq", "type": "output"},
                    {"filename": "f_0002.png", "subfolder": "seq", "type": "output"},
                ]
            },
            "7": {"video": [{"filename": "a.mp4"}]},
            "8": {"videos": [{"filename": "b.mp4", "subfolder": "v", "type": "output"}]},
        }
    }
    files = ComfyClient.output_files(entry)
    assert files == [("seq", "f_0001.png"), ("seq", "f_0002.png"), ("", "a.mp4"), ("v", "b.mp4")]


def test_rejected_graphs_raise_with_the_node_errors(comfy: FakeComfy) -> None:
    """Check that a graph ComfyUI refuses (HTTP 400, nothing queued) raises with its error and the node errors."""
    with pytest.raises(RuntimeError, match="HTTP 400.*Prompt outputs failed validation.*node_errors") as err:
        ComfyClient(comfy.url).queue({"invalid": {}})
    assert not isinstance(err.value, PartiallyQueuedError)


def test_an_http_error_is_closed_after_it_is_read(comfy: FakeComfy, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that the client closes the response an HTTP error holds once it has read it into its own error.

    Left open, the response stays so until the error is collected, which Python 3.14 warns about.

    """
    errors: list[urllib.error.HTTPError] = []
    urlopen = urllib.request.urlopen

    def keep_the_error(*args: Any, **kwargs: Any) -> Any:
        """Open the URL as urlopen does, and keep the HTTP error it raises."""
        try:
            return urlopen(*args, **kwargs)
        except urllib.error.HTTPError as e:
            errors.append(e)
            raise

    monkeypatch.setattr(urllib.request, "urlopen", keep_the_error)
    with pytest.raises(RuntimeError, match="HTTP 400.*Prompt outputs failed validation"):
        ComfyClient(comfy.url).queue({"invalid": {}})
    [error] = errors
    assert error.fp.closed


def test_a_partly_queued_graph_raises_with_its_prompt_id(comfy: FakeComfy) -> None:
    """Check that a graph ComfyUI queued with node errors raises a RuntimeError that carries the prompt id."""
    with pytest.raises(RuntimeError, match="queued the outputs that validated as prompt p2") as err:
        ComfyClient(comfy.url).queue({"partial": {}})
    assert isinstance(err.value, PartiallyQueuedError)
    assert err.value.prompt_id == "p2"
    assert err.value.node_errors == NODE_ERRORS
    assert "Required input is missing" in str(err.value)


def test_node_errors_without_a_prompt_id_raise_as_a_rejected_graph(comfy: FakeComfy) -> None:
    """Check that node errors in an answer without a prompt id, so with nothing queued, raise a plain RuntimeError."""
    with pytest.raises(RuntimeError, match="graph rejected") as err:
        ComfyClient(comfy.url).queue({"unqueued": {}})
    assert not isinstance(err.value, PartiallyQueuedError)
    assert "Required input is missing" in str(err.value)


def test_a_failed_prompt_raises_the_execution_error(comfy: FakeComfy) -> None:
    """Check that a prompt that failed in ComfyUI raises with the failing node and its message."""
    with pytest.raises(RuntimeError, match="KSampler: OOM"):
        ComfyClient(comfy.url).wait("failed", poll=0.01)


def test_an_interrupted_prompt_raises_instead_of_polling_forever(comfy: FakeComfy) -> None:
    """Check that a prompt that ended in error without an execution error (interrupted) raises with its status."""
    client = ComfyClient(comfy.url)
    with pytest.raises(RuntimeError, match="prompt failed") as err:
        client.wait("interrupted", poll=0.01, on_tick=lambda: pytest.fail("wait() kept polling an ended prompt"))
    assert "execution_interrupted" in str(err.value)


def _paths(comfy: FakeComfy) -> list[str]:
    """Return the paths the fake ComfyUI was asked for, in order."""
    return [path for _, path, _ in comfy.calls]


def test_wait_reads_the_queue_while_the_history_lacks_the_prompt(comfy: FakeComfy) -> None:
    """Check that a prompt not in the history yet is looked for in the queue, waiting and then running, until done."""
    entry = ComfyClient(comfy.url).wait("p1", poll=0.01)
    assert ComfyClient.output_files(entry) == [("x", "a.png"), ("", "clip.mp4")]
    assert _paths(comfy) == ["/history/p1", "/queue", "/history/p1", "/queue", "/history/p1"]


def test_wait_raises_for_a_prompt_neither_queued_nor_in_the_history(comfy: FakeComfy) -> None:
    """Check that a prompt in neither the queue nor the history (removed, or lost in a restart) raises after one poll.

    The history is read once more after the queue, in case the prompt finished in between. Without the queue, wait
    would poll such a prompt for ever.

    """
    message = (
        "prompt gone is neither queued nor in ComfyUI's history: it was removed from the queue or the history, or "
        "lost when the server restarted"
    )
    with pytest.raises(RuntimeError, match=f"^{re.escape(message)}$"):
        ComfyClient(comfy.url).wait(
            "gone", poll=0.01, on_tick=lambda: pytest.fail("wait() polled a prompt that is gone")
        )
    assert _paths(comfy) == ["/history/gone", "/queue", "/history/gone"]


def test_wait_returns_a_prompt_that_finished_between_its_history_and_queue_reads(comfy: FakeComfy) -> None:
    """Check that a prompt the history lacked and the queue no longer holds is found by a second read of the history.

    ComfyUI moves a finished prompt out of the queue and into the history at once, so it can be in neither of two
    reads made one after the other. Its entry comes back at once, without another poll.

    """
    client = ComfyClient(comfy.url)
    entry = client.wait("late", poll=0.01, on_tick=lambda: pytest.fail("wait() polled again for a finished prompt"))
    assert ComfyClient.output_files(entry) == [("x", "a.png"), ("", "clip.mp4")]
    assert _paths(comfy) == ["/history/late", "/queue", "/history/late"]


def test_wait_returns_an_entry_whose_status_is_null(comfy: FakeComfy) -> None:
    """Check that a history entry whose status ComfyUI recorded as null counts as finished, not as an error."""
    entry = ComfyClient(comfy.url).wait("nostatus", poll=0.01)
    assert (entry["status"], ComfyClient.output_files(entry)) == (None, [("x", "a.png"), ("", "clip.mp4")])


def test_free_memory_posts_to_free(comfy: FakeComfy) -> None:
    """Check that free_memory asks ComfyUI to unload the models and free the cached memory."""
    ComfyClient(comfy.url).free_memory()
    assert comfy.calls[-1] == ("POST", "/free", {"unload_models": True, "free_memory": True})


def test_alive_is_false_when_the_server_answers_with_an_error(comfy: FakeComfy) -> None:
    """Check that a server that answers with an HTTP error (a proxy while ComfyUI restarts) is not alive."""
    comfy.stats_code = 503
    assert not ComfyClient(comfy.url).alive()
    assert comfy.calls == [("GET", "/system_stats", None)]  # the server was reached, and answered 503


def test_unreachable_server_and_bad_urls() -> None:
    """Check that a closed port is reported as not alive and that only http(s) URLs are accepted."""
    with socket.socket() as s:  # a port that was free a moment ago
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    assert not ComfyClient(f"http://127.0.0.1:{port}").alive()
    with pytest.raises(ValueError, match="http"):
        ComfyClient("file:///etc/passwd")


def test_queue_wait_and_free_memory_raise_url_error_where_the_server_cannot_be_reached() -> None:
    """Check that the calls to a closed port raise urllib.error.URLError, an OSError, as their docstrings say."""
    with socket.socket() as s:  # a port that was free a moment ago
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    client = ComfyClient(f"http://127.0.0.1:{port}")
    calls: list[Callable[[], object]] = [lambda: client.queue({}), lambda: client.wait("p1", poll=0.01)]
    for call in [*calls, client.free_memory]:
        with pytest.raises(urllib.error.URLError) as refused:
            call()
        assert isinstance(refused.value, OSError)


def test_queue_wait_and_free_memory_raise_connection_error_where_the_server_hangs_up(comfy: FakeComfy) -> None:
    """Check that the calls raise ConnectionError, an OSError, where the server reads a request and closes, unanswered.

    urllib raises http.client.RemoteDisconnected then, which is neither urllib.error.URLError nor TimeoutError.

    """
    comfy.hang_up = True
    client = ComfyClient(comfy.url)
    calls: list[Callable[[], object]] = [lambda: client.queue({}), lambda: client.wait("p1", poll=0.01)]
    for call in [*calls, client.free_memory]:
        with pytest.raises(ConnectionError) as closed:
            call()
        assert not isinstance(closed.value, (urllib.error.URLError, TimeoutError))
    assert _paths(comfy) == ["/prompt", "/history/p1", "/free"]


def test_client_url_comes_from_the_argument_or_comfy_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that the client talks to the URL it is given, else to COMFY_URL, both without a trailing slash."""
    monkeypatch.setenv("COMFY_URL", "http://comfy.example:9000/")
    assert ComfyClient("http://127.0.0.1:8188/").url == "http://127.0.0.1:8188"
    assert ComfyClient().url == "http://comfy.example:9000"  # nothing is sent before the first call
