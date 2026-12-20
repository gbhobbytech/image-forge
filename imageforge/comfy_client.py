"""Client for the ComfyUI generation worker (local or on another computer).

Deterministic HTTP operations only: health, node inventory, image upload,
job submission, monitoring, cancellation and image retrieval. Workflows are
built from validated templates elsewhere (see ``workflows.py``); this module
never constructs node graphs.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable

import requests

log = logging.getLogger("imageforge.comfy")


class ComfyError(RuntimeError):
    """Raised when a ComfyUI operation fails."""


class ComfyCancelled(ComfyError):
    """Raised when a job is cancelled by the user."""


@dataclass
class JobResult:
    image_bytes: bytes
    prompt_id: str
    filename: str
    elapsed_s: float              # submission to image retrieved
    worker_exec_s: float | None   # execution time reported by ComfyUI
    queue_wait_s: float | None
    workflow: dict = field(repr=False, default_factory=dict)
    # Nodes ComfyUI served from its execution cache (caching is left enabled;
    # this is recorded so cached results are visible, not prevented).
    cached_nodes: list[str] = field(default_factory=list)


class ComfyClient:
    def __init__(self, base_url: str, *, gen_timeout: float = 600.0,
                 poll_interval: float = 1.0, http_timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.gen_timeout = gen_timeout
        self.poll_interval = poll_interval
        self.http_timeout = http_timeout
        self.client_id = f"imageforge-{uuid.uuid4().hex[:8]}"
        self.session = requests.Session()

    # ------------------------------------------------------------ helpers

    def _get(self, path: str, **kwargs) -> requests.Response:
        try:
            r = self.session.get(f"{self.base_url}{path}",
                                 timeout=kwargs.pop("timeout",
                                                    self.http_timeout),
                                 **kwargs)
            r.raise_for_status()
            return r
        except requests.RequestException as exc:
            raise ComfyError(f"GET {path} failed: {exc}") from exc

    # ---------------------------------------------------------- inventory

    def health(self) -> dict:
        """Return ``/system_stats`` if reachable, else raise ComfyError."""
        try:
            return self._get("/system_stats", timeout=10).json()
        except ValueError as exc:
            raise ComfyError(f"invalid /system_stats response: {exc}") from exc

    def object_info(self) -> dict:
        """Full node inventory (input specs, combo values, model lists)."""
        try:
            return self._get("/object_info", timeout=60).json()
        except ValueError as exc:
            raise ComfyError(f"invalid /object_info response: {exc}") from exc

    def queue_status(self) -> dict:
        data = self._get("/queue", timeout=10).json()
        return {"running": len(data.get("queue_running", [])),
                "pending": len(data.get("queue_pending", [])),
                "raw": data}

    def _in_queue(self, prompt_id: str) -> str | None:
        """Return ``"running"``, ``"pending"`` or None."""
        data = self.queue_status()["raw"]
        for state, key in (("running", "queue_running"),
                           ("pending", "queue_pending")):
            for item in data.get(key, []):
                if len(item) > 1 and item[1] == prompt_id:
                    return state
        return None

    # ------------------------------------------------------------- upload

    def upload_image(self, data: bytes, filename: str, *,
                     subfolder: str = "") -> str:
        """Upload an image to the worker's input folder.

        Returns the value a ``LoadImage`` node expects (``sub/name.png``).
        """
        files = {"image": (filename, data, "image/png")}
        form = {"type": "input", "overwrite": "true"}
        if subfolder:
            form["subfolder"] = subfolder
        try:
            r = self.session.post(f"{self.base_url}/upload/image",
                                  files=files, data=form,
                                  timeout=self.http_timeout)
        except requests.RequestException as exc:
            raise ComfyError(f"image upload failed: {exc}") from exc
        if r.status_code != 200:
            raise ComfyError(f"image upload HTTP {r.status_code}: "
                             f"{r.text[:300]}")
        try:
            info = r.json()
            name = info["name"]
        except (ValueError, KeyError) as exc:
            raise ComfyError(f"unexpected upload response: {r.text[:300]}"
                             ) from exc
        sub = info.get("subfolder") or ""
        return f"{sub}/{name}" if sub else name

    # ---------------------------------------------------------- execution

    def queue_prompt(self, workflow: dict) -> str:
        """Submit an API workflow; returns the prompt_id."""
        prompt_id = str(uuid.uuid4())
        payload = {"prompt": workflow, "prompt_id": prompt_id,
                   "client_id": self.client_id}
        try:
            r = self.session.post(f"{self.base_url}/prompt", json=payload,
                                  timeout=self.http_timeout)
        except requests.RequestException as exc:
            raise ComfyError(f"job submission failed: {exc}") from exc
        if r.status_code != 200:
            raise ComfyError(f"job rejected (HTTP {r.status_code}): "
                             f"{_summarise_rejection(r)}")
        try:
            data = r.json()
        except ValueError as exc:
            raise ComfyError(f"invalid /prompt response: {r.text[:300]}"
                             ) from exc
        if data.get("node_errors"):
            raise ComfyError(f"workflow node errors: {data['node_errors']}")
        return data.get("prompt_id", prompt_id)

    def cancel(self, prompt_id: str) -> None:
        """Best-effort removal of *our* job only (pending or running)."""
        try:
            self.session.post(f"{self.base_url}/queue",
                              json={"delete": [prompt_id]}, timeout=10)
            # Recent ComfyUI only interrupts when the running job matches.
            self.session.post(f"{self.base_url}/interrupt",
                              json={"prompt_id": prompt_id}, timeout=10)
        except requests.RequestException as exc:
            log.warning("cancel request failed: %s", exc)

    def free_memory(self) -> None:
        """Ask ComfyUI to unload its models from VRAM (``POST /free``).

        Only models are unloaded; the execution cache is left alone. ComfyUI
        applies the request between jobs. Raises ComfyError on failure.
        """
        try:
            r = self.session.post(f"{self.base_url}/free",
                                  json={"unload_models": True}, timeout=10)
        except requests.RequestException as exc:
            raise ComfyError(f"POST /free failed: {exc}") from exc
        if r.status_code != 200:
            raise ComfyError(f"POST /free HTTP {r.status_code}")

    def wait_for_result(self, prompt_id: str, *,
                        cancel: threading.Event | None = None,
                        on_status: Callable[[str], None] | None = None
                        ) -> dict:
        """Poll until the job finishes. Returns its history entry."""
        deadline = time.monotonic() + self.gen_timeout
        missing = 0
        last_state = None
        polls = 0
        while time.monotonic() < deadline:
            if cancel is not None and cancel.is_set():
                self.cancel(prompt_id)
                raise ComfyCancelled("generation cancelled")
            entry = self._history(prompt_id)
            if entry is not None:
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    raise ComfyError("generation failed on worker: " +
                                     _execution_error(status))
                if status.get("completed", True) or entry.get("outputs"):
                    return entry
            polls += 1
            if polls % 3 == 1:
                try:
                    state = self._in_queue(prompt_id)
                except ComfyError as exc:
                    log.warning("queue check failed (will retry): %s", exc)
                    state = "unknown"
                if state is None:
                    # Re-check history to close the finished-between-calls
                    # race before treating the job as lost.
                    if self._history(prompt_id) is None:
                        missing += 1
                        if missing >= 3:
                            raise ComfyError(
                                "job disappeared from the worker queue "
                                "(was ComfyUI restarted?)")
                else:
                    missing = 0
                    if state != last_state and on_status:
                        on_status(state)
                    last_state = state
            if cancel is not None:
                cancel.wait(self.poll_interval)
            else:
                time.sleep(self.poll_interval)
        self.cancel(prompt_id)
        raise ComfyError(f"generation timed out after {self.gen_timeout:.0f}s")

    def _history(self, prompt_id: str) -> dict | None:
        try:
            r = self.session.get(f"{self.base_url}/history/{prompt_id}",
                                 timeout=self.http_timeout)
            r.raise_for_status()
            return r.json().get(prompt_id)
        except (requests.RequestException, ValueError) as exc:
            log.warning("history poll error (will retry): %s", exc)
            return None

    def fetch_image(self, filename: str, subfolder: str,
                    folder_type: str = "output") -> bytes:
        params = {"filename": filename, "subfolder": subfolder,
                  "type": folder_type}
        r = self._get("/view", params=params)
        if not r.content:
            raise ComfyError(f"worker returned an empty image for {filename}")
        return r.content

    def run(self, workflow: dict, *, cancel: threading.Event | None = None,
            on_status: Callable[[str], None] | None = None) -> JobResult:
        """Submit, monitor and retrieve the first output image."""
        t0 = time.monotonic()
        prompt_id = self.queue_prompt(workflow)
        log.info("queued job %s", prompt_id)
        entry = self.wait_for_result(prompt_id, cancel=cancel,
                                     on_status=on_status)
        images = []
        for node_out in entry.get("outputs", {}).values():
            images.extend(node_out.get("images", []))
        images = [i for i in images if i.get("type", "output") == "output"] \
            or images
        if not images:
            raise ComfyError(f"job {prompt_id} finished without an image")
        img = images[0]
        data = self.fetch_image(img["filename"], img.get("subfolder", ""),
                                img.get("type", "output"))
        elapsed = time.monotonic() - t0
        exec_s, wait_s = _timings(entry.get("status", {}), elapsed)
        log.info("job %s done in %.1fs (%d bytes)", prompt_id, elapsed,
                 len(data))
        return JobResult(image_bytes=data, prompt_id=prompt_id,
                         filename=img["filename"], elapsed_s=elapsed,
                         worker_exec_s=exec_s, queue_wait_s=wait_s,
                         workflow=workflow,
                         cached_nodes=_cached_nodes(entry.get("status", {})))


# ----------------------------------------------------------------- utils

def _summarise_rejection(r: requests.Response) -> str:
    try:
        data = r.json()
    except ValueError:
        return r.text[:500]
    parts = []
    err = data.get("error")
    if isinstance(err, dict):
        parts.append(err.get("message", ""))
    for node_id, info in (data.get("node_errors") or {}).items():
        for e in info.get("errors", []):
            parts.append(f"node {node_id}: {e.get('message')} "
                         f"({e.get('details')})")
    return "; ".join(p for p in parts if p) or r.text[:500]


def _execution_error(status: dict) -> str:
    for msg in status.get("messages", []) or []:
        if isinstance(msg, list) and len(msg) == 2 and \
                msg[0] == "execution_error":
            d = msg[1] or {}
            return (f"{d.get('node_type', '?')}: "
                    f"{d.get('exception_message', '').strip()}")
    return str(status)[:500]


def _cached_nodes(status: dict) -> list[str]:
    nodes: list[str] = []
    for msg in status.get("messages", []) or []:
        if isinstance(msg, list) and len(msg) == 2 and \
                msg[0] == "execution_cached":
            nodes.extend(str(n) for n in (msg[1] or {}).get("nodes", []))
    return nodes


def _timings(status: dict, elapsed: float) -> tuple[float | None,
                                                     float | None]:
    """Execution time from ComfyUI's status messages (ms timestamps)."""
    start = end = None
    for msg in status.get("messages", []) or []:
        if not (isinstance(msg, list) and len(msg) == 2):
            continue
        name, d = msg
        ts = (d or {}).get("timestamp")
        if ts is None:
            continue
        if name == "execution_start":
            start = ts
        elif name in ("execution_success", "execution_error",
                      "execution_interrupted"):
            end = ts
    if start is None or end is None:
        return None, None
    exec_s = max(0.0, (end - start) / 1000.0)
    return exec_s, max(0.0, elapsed - exec_s)
