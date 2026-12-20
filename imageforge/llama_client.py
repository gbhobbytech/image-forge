"""Client for the llama.cpp OpenAI-compatible server (the controller).

Pure transport: chat requests, JSON-schema constrained responses, image
encoding and response extraction. The creative decisions themselves (what to
ask, how to validate the answer) live in ``creative.py``.

Each call is stateless: no conversation history is accumulated, so requests
stay small enough for 16K/32K context windows.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import time

import requests

log = logging.getLogger("imageforge.llama")


class LlamaError(RuntimeError):
    """Raised when the llama.cpp call fails or its output is unusable."""


class LlamaCancelled(Exception):
    """Raised when a streaming request is cancelled by the user.

    Deliberately not a LlamaError: cancellation is not a model failure and
    must not be retried or counted as one.
    """


class LlamaClient:
    def __init__(self, base_url: str, *, model: str | None = None,
                 timeout: float = 300.0, thinking: bool | None = None,
                 max_image_side: int = 1024, stream: bool = True):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.thinking = thinking
        self.max_image_side = max_image_side
        self.stream = stream
        self._model = model
        self.session = requests.Session()
        self.last_usage: dict = {}
        # Cumulative time across all requests. compute_s comes from the
        # server's own timings (prompt processing + generation) and is the
        # best available measure of GPU work on the controller; wall_s
        # includes HTTP and queueing. Servers without timings report None.
        self.total_wall_s = 0.0
        self.total_compute_s: float | None = 0.0
        # Optional live hooks, set by the orchestrator:
        # on_delta(reasoning_text, content_text) per streamed chunk;
        # cancel_event stops a streaming request between chunks.
        self.on_delta = None
        self.cancel_event = None
        # One entry per completed request: reasoning, content, finish,
        # tokens, wall/compute seconds. Read (and trimmed) by the caller.
        self.transcript: list[dict] = []

    # ------------------------------------------------------------ status

    def health(self) -> dict:
        """Return ``{"model", "n_ctx", "vision"}`` or raise LlamaError."""
        try:
            r = self.session.get(f"{self.base_url}/models", timeout=10)
            r.raise_for_status()
            models = r.json().get("data", [])
        except (requests.RequestException, ValueError) as exc:
            raise LlamaError(f"llama.cpp unreachable at {self.base_url}: "
                             f"{exc}") from exc
        if not models:
            raise LlamaError("llama.cpp is running but serves no model")
        m = models[0]
        meta = m.get("meta") or {}
        modalities = (m.get("architecture") or {}).get("input_modalities")
        return {"model": m.get("id", "?"), "n_ctx": meta.get("n_ctx"),
                "vision": None if modalities is None
                else "image" in modalities}

    @property
    def model(self) -> str:
        if self._model is None:
            self._model = self.health()["model"]
            log.info("using model %s", self._model)
        return self._model

    # -------------------------------------------------------------- chat

    def chat(self, messages: list[dict], *, temperature: float,
             max_tokens: int, schema: dict | None = None,
             thinking: bool | None = None) -> tuple[str, str]:
        """Return ``(content, finish_reason)`` for one completion."""
        payload: dict = {"model": self.model, "messages": messages,
                         "temperature": temperature,
                         "max_tokens": max_tokens, "stream": self.stream}
        if schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "response", "schema": schema}}
        think = self.thinking if thinking is None else thinking
        if think is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": think}
        t0 = time.monotonic()
        try:
            r = self.session.post(f"{self.base_url}/chat/completions",
                                  json=payload, timeout=self.timeout,
                                  stream=self.stream)
            if r.status_code != 200:
                raise LlamaError(f"chat HTTP {r.status_code}: "
                                 f"{r.text[:300]}")
            ctype = r.headers.get("Content-Type", "")
            if self.stream and "text/event-stream" in ctype:
                result = self._read_stream(r, t0)
            else:
                result = self._read_json(r)
        except requests.RequestException as exc:
            raise LlamaError(f"chat request failed: {exc}") from exc
        finally:
            self.total_wall_s += time.monotonic() - t0
        self.last_usage = result.get("usage") or {}
        compute = None
        timings = result.get("timings") or {}
        try:
            compute = (float(timings["prompt_ms"]) +
                       float(timings["predicted_ms"])) / 1000.0
            if self.total_compute_s is not None:
                self.total_compute_s += compute
        except (KeyError, TypeError, ValueError):
            self.total_compute_s = None   # server does not report timings
        self.transcript.append({
            "reasoning": result["reasoning"], "content": result["content"],
            "finish_reason": result["finish"], "tokens": result["tokens"],
            "wall_s": round(time.monotonic() - t0, 2),
            "compute_s": None if compute is None else round(compute, 2)})
        return result["content"], result["finish"]

    @staticmethod
    def _read_json(r) -> dict:
        try:
            data = r.json()
            choice = data["choices"][0]
            msg = choice["message"]
        except (KeyError, IndexError, ValueError, TypeError) as exc:
            raise LlamaError(f"unexpected response shape: {r.text[:300]}"
                             ) from exc
        timings = data.get("timings") or {}
        return {"content": msg.get("content") or "",
                "reasoning": msg.get("reasoning_content") or "",
                "finish": choice.get("finish_reason") or "",
                "usage": data.get("usage"), "timings": timings,
                "tokens": timings.get("predicted_n")}

    def _read_stream(self, r, t0: float) -> dict:
        """Consume a server-sent-event stream, reporting deltas live."""
        content: list[str] = []
        reasoning: list[str] = []
        finish = ""
        timings: dict = {}
        usage = None
        tokens = 0
        try:
            for raw in r.iter_lines():
                if self.cancel_event is not None and \
                        self.cancel_event.is_set():
                    raise LlamaCancelled("model request cancelled")
                if time.monotonic() - t0 > self.timeout:
                    raise LlamaError(f"model request exceeded "
                                     f"{self.timeout:.0f}s")
                if not raw or not raw.startswith(b"data:"):
                    continue
                data = raw[5:].strip()
                if data == b"[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except ValueError:
                    continue
                if obj.get("error"):
                    raise LlamaError(f"server error: {obj['error']}")
                timings = obj.get("timings") or timings
                usage = obj.get("usage") or usage
                for choice in obj.get("choices") or []:
                    delta = choice.get("delta") or {}
                    rc = delta.get("reasoning_content") or ""
                    cc = delta.get("content") or ""
                    if rc or cc:
                        tokens += 1
                        reasoning.append(rc)
                        content.append(cc)
                        if self.on_delta is not None:
                            try:
                                self.on_delta(rc, cc)
                            except Exception:  # noqa: BLE001
                                log.exception("stream callback failed")
                    finish = choice.get("finish_reason") or finish
        finally:
            r.close()   # closing the connection stops server generation
        return {"content": "".join(content), "reasoning": "".join(reasoning),
                "finish": finish, "usage": usage, "timings": timings,
                "tokens": timings.get("predicted_n") or tokens}

    def chat_json(self, system: str, user: str, *, schema: dict,
                  images: list[bytes] | None = None, temperature: float = 0.2,
                  max_tokens: int = 2048, retries: int = 1) -> dict:
        """Ask for a JSON object matching ``schema``.

        The server constrains output with the schema where supported, and the
        reply is parsed defensively in any case. An unusable reply is retried
        once; if reasoning exhausted the token budget the retry disables
        thinking so the model answers directly.
        """
        content: list[dict] | str
        if images:
            content = [{"type": "text", "text": user}]
            for img in images:
                content.append({"type": "image_url", "image_url": {
                    "url": encode_image_data_url(img, self.max_image_side)}})
        else:
            content = user
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": content}]

        last_error = "no attempt made"
        thinking: bool | None = None
        for attempt in range(retries + 1):
            t0 = time.monotonic()
            text, finish = self.chat(messages, temperature=temperature,
                                     max_tokens=max_tokens, schema=schema,
                                     thinking=thinking)
            log.debug("chat_json attempt %d: %.1fs finish=%s usage=%s",
                      attempt + 1, time.monotonic() - t0, finish,
                      self.last_usage)
            try:
                return extract_json(text)
            except LlamaError as exc:
                last_error = str(exc)
                if finish == "length":
                    last_error += " (token limit reached)"
                    thinking = False
                log.warning("invalid model response (attempt %d): %s",
                            attempt + 1, last_error)
        raise LlamaError(f"model did not return valid JSON: {last_error}")


# ------------------------------------------------------------------ utils

def extract_json(text: str) -> dict:
    """Parse the first JSON object in ``text`` (tolerates fences/prose)."""
    if not text or not text.strip():
        raise LlamaError("empty response")
    s = text.strip()
    if s.startswith("```"):
        s = s.strip("`")
        if s.lower().startswith("json"):
            s = s[4:]
    start = s.find("{")
    if start < 0:
        raise LlamaError(f"no JSON object in response: {text[:200]!r}")
    try:
        obj, _ = json.JSONDecoder().raw_decode(s[start:])
    except json.JSONDecodeError as exc:
        raise LlamaError(f"malformed JSON ({exc.msg}): {text[:200]!r}"
                         ) from exc
    if not isinstance(obj, dict):
        raise LlamaError("JSON response is not an object")
    return obj


def encode_image_data_url(data: bytes, max_side: int = 1024) -> str:
    """Base64 data URL, downscaled with Pillow when available and needed."""
    mime = "image/png"
    if data[:3] == b"\xff\xd8\xff":
        mime = "image/jpeg"
    try:
        from PIL import Image  # optional dependency
        with Image.open(io.BytesIO(data)) as im:
            if max(im.size) > max_side:
                im = im.convert("RGB")
                im.thumbnail((max_side, max_side))
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=90)
                data, mime = buf.getvalue(), "image/jpeg"
    except ImportError:
        pass
    except Exception as exc:  # noqa: BLE001 - never block on resizing
        log.debug("image resize skipped: %s", exc)
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
