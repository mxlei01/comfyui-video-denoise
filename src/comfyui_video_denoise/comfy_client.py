"""A minimal client for ComfyUI's HTTP API (standard library only)."""

import json
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable
from typing import Any

from . import config


class PartiallyQueuedError(RuntimeError):
    """A graph ComfyUI queued although some of its output nodes failed validation.

    ComfyUI runs the outputs that validated; the others are left out. The prompt runs like any other, so the caller
    can wait for it, or remove it from the queue, by its prompt id.

    Attributes:
        prompt_id: the id ComfyUI queued the prompt under.
        node_errors: ComfyUI's node errors for the outputs that failed validation, by node id.

    """

    def __init__(self, prompt_id: str, node_errors: dict[str, Any]) -> None:
        """Keep the prompt id and the node errors (also in ``args``, so the error can be pickled)."""
        super().__init__(prompt_id, node_errors)
        self.prompt_id = prompt_id
        self.node_errors = node_errors

    def __str__(self) -> str:
        """Say that the prompt was queued, under which id, and list the node errors."""
        errors = json.dumps(self.node_errors, indent=1)[:4000]
        return f"ComfyUI queued the outputs that validated as prompt {self.prompt_id}; node errors: {errors}"


class ComfyClient:
    """Queue API-format graphs on a ComfyUI server and wait for them.

    Args:
        url: the server, e.g. ``http://127.0.0.1:8188`` (default from ``config.comfy_url``).

    """

    def __init__(self, url: str | None = None) -> None:
        """Connect lazily: nothing is sent until the first call."""
        self.url = (url or config.comfy_url()).rstrip("/")
        if not self.url.startswith(("http://", "https://")):
            raise ValueError(f"ComfyUI URL must start with http:// or https://, got {self.url!r}")
        self.client_id = str(uuid.uuid4())

    def _call(self, path: str, payload: dict[str, Any] | None = None, timeout: float = 60) -> Any:
        """Send a GET (or, with a payload, a JSON POST) and return the decoded JSON answer, or None if it is empty."""
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(
            self.url + path, data=data, headers={"Content-Type": "application/json"} if data else {}
        )
        try:
            # bandit B310 warns about file:// and custom schemes; __init__ only accepts http(s) URLs
            with urllib.request.urlopen(req, timeout=timeout) as r:  # nosec B310
                body = r.read()
        except urllib.error.HTTPError as e:
            with e:  # the error holds the response, which Python 3.14 warns about when it is left open
                detail = e.read().decode(errors="replace")[:4000]
            raise RuntimeError(f"{path}: HTTP {e.code}: {detail}") from None
        return json.loads(body) if body else None

    def alive(self) -> bool:
        """Return True if the server answers."""
        try:
            self._call("/system_stats", timeout=5)
            return True
        except Exception:  # any failure means "not reachable"
            return False

    def queue(self, graph: dict[str, Any]) -> str:
        """Queue an API-format graph and return its prompt id.

        ComfyUI refuses a graph none of whose output nodes validate, and queues nothing. When only some of them
        validate, it queues those and answers with the prompt id and the node errors of the others.

        Args:
            graph: the graph in ComfyUI's API format.

        Returns:
            The prompt id.

        Raises:
            PartiallyQueuedError: (a RuntimeError) ComfyUI queued the outputs that validated, and reported node errors
                for the others. The error carries the prompt id and the node errors.
            RuntimeError: ComfyUI refused the graph (HTTP 400), or answered with node errors but no prompt id; the
                message holds its answer with the node errors.
            OSError: if the server cannot be reached (urllib.error.URLError), closes the connection without an
                answer (a ConnectionError, such as http.client.RemoteDisconnected) or does not answer within 60
                seconds (TimeoutError).

        """
        res = self._call("/prompt", {"prompt": graph, "client_id": self.client_id})
        if res.get("node_errors"):
            if res.get("prompt_id"):
                raise PartiallyQueuedError(res["prompt_id"], res["node_errors"])
            raise RuntimeError(f"graph rejected: {json.dumps(res['node_errors'], indent=1)[:4000]}")
        return res["prompt_id"]

    def _history(self, prompt_id: str) -> dict[str, Any] | None:
        """Return the prompt's entry in ComfyUI's history, or None while there is none."""
        return self._call(f"/history/{prompt_id}").get(prompt_id)

    def _queued(self, prompt_id: str) -> bool:
        """Return whether ComfyUI's queue holds the prompt, running or waiting to run.

        Each item of the queue's two lists is a list whose second element is the prompt id.

        """
        queue = self._call("/queue")
        items = [*queue.get("queue_running", []), *queue.get("queue_pending", [])]
        return any(len(item) > 1 and item[1] == prompt_id for item in items)

    def wait(self, prompt_id: str, poll: float = 5.0, on_tick: Callable[[], None] | None = None) -> dict[str, Any]:
        """Block until the prompt finishes; return its history entry or raise with ComfyUI's error.

        Every ``poll`` seconds it reads the prompt's history entry. While there is none, it reads ComfyUI's queue too,
        and a prompt that is in neither raises (after one more look at the history, in case it finished in between).
        A prompt that is queued or running is waited for as long as it takes.

        Args:
            prompt_id: the prompt id :meth:`queue` returned.
            poll: seconds between two polls.
            on_tick: called after each poll that finds the prompt unfinished.

        Returns:
            The prompt's history entry (see :meth:`output_files`).

        Raises:
            RuntimeError: if the prompt failed, with the failing node and its message (or, for a prompt that ended
                in error otherwise, as when it was interrupted, with its status); if it is neither queued nor in
                ComfyUI's history, as when it was removed from one of them or lost when the server restarted; or if
                ComfyUI answered a request with an HTTP error.
            OSError: if the server cannot be reached (urllib.error.URLError), closes the connection without an
                answer (a ConnectionError, such as http.client.RemoteDisconnected) or does not answer a request
                within 60 seconds (TimeoutError).

        """
        while True:
            entry = self._history(prompt_id)
            if entry is None and not self._queued(prompt_id):
                entry = self._history(prompt_id)  # it may have finished between the two reads
                if entry is None:
                    raise RuntimeError(
                        f"prompt {prompt_id} is neither queued nor in ComfyUI's history: it was removed from the "
                        "queue or the history, or lost when the server restarted"
                    )
            if entry is not None:
                status = entry.get("status") or {}  # ComfyUI may record the status as null
                if status.get("status_str") == "error":
                    for kind, msg in status.get("messages", []):
                        if kind == "execution_error":
                            raise RuntimeError(f"{msg.get('node_type')}: {msg.get('exception_message')}")
                    raise RuntimeError(f"prompt failed: {json.dumps(status)[:2000]}")
                if status.get("completed", True):
                    return entry
            if on_tick:
                on_tick()
            time.sleep(poll)

    def free_memory(self) -> None:
        """Ask ComfyUI to unload models and release cached VRAM.

        Raises:
            RuntimeError: if ComfyUI answers with an HTTP error.
            OSError: if the server cannot be reached (urllib.error.URLError), closes the connection without an
                answer (a ConnectionError, such as http.client.RemoteDisconnected) or does not answer within 60
                seconds (TimeoutError).

        """
        self._call("/free", {"unload_models": True, "free_memory": True})

    @staticmethod
    def output_files(entry: dict[str, Any]) -> list[tuple[str, str]]:
        """Return ``(subfolder, filename)`` for every output file in a history entry."""
        files = []
        for out in entry.get("outputs", {}).values():
            for kind in ("images", "video", "videos", "gifs"):
                for item in out.get(kind, []) or []:
                    if isinstance(item, dict) and "filename" in item and item.get("type", "output") == "output":
                        files.append((item.get("subfolder", ""), item["filename"]))
        return files
