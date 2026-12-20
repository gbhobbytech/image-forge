"""Shared test doubles. No network access is used by the unit tests."""

from __future__ import annotations

import copy
import json
import struct
import zlib
from pathlib import Path

from imageforge.comfy_client import ComfyError, JobResult
from imageforge.config import DEFAULTS, deep_merge
from imageforge.creative import (Comparison, CreativeError, Evaluation, Plan,
                                 Refinement, parse_evaluation)
from imageforge.workflows import WorkflowRegistry, WorkflowTemplate

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures"


def object_info() -> dict:
    data = json.loads((FIXTURES / "object_info_subset.json").read_text())
    return copy.deepcopy(data)


def canvas(name: str) -> dict:
    return json.loads((ROOT / "workflows" / "source" / name).read_text())


def registry() -> WorkflowRegistry:
    return WorkflowRegistry.from_paths(
        [ROOT / "workflows"],
        preferred={"txt2img": "sdxl_base_txt2img",
                   "img2img": "sdxl_base_img2img"})


def png(tag: int = 0, text: dict | None = None) -> bytes:
    """A valid 1x1 PNG whose pixel encodes ``tag``; optional tEXt chunks
    (ComfyUI embeds the API workflow as ``prompt``)."""
    def chunk(kind, data):
        c = struct.pack(">I", len(data)) + kind + data
        return c + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)
    raw = b"\x00" + bytes([tag % 256, 0, 0])
    meta = b"".join(chunk(b"tEXt", k.encode("latin-1") + b"\x00" +
                          v.encode("latin-1"))
                    for k, v in (text or {}).items())
    return (b"\x89PNG\r\n\x1a\n" +
            chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)) +
            meta + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def config(tmp: Path, **loop) -> dict:
    cfg = deep_merge(DEFAULTS, {"output_dir": str(tmp),
                                "loop": loop})
    cfg["workflows"]["paths"] = [str(ROOT / "workflows")]
    return cfg


class FakeComfy:
    """Records submitted workflows; fails on demand."""

    def __init__(self, fail: list[bool] | None = None, healthy=True,
                 pixels: list[int] | None = None, cached: list[bool] | None
                 = None):
        self.fail = list(fail or [])
        # pixels: per successful call, the pixel tag to return (repeat a
        # tag to simulate an identical/cached output). Default: unique.
        self.pixels = list(pixels or [])
        self.cached = list(cached or [])
        self.healthy = healthy
        self.submitted: list[dict] = []
        self.uploads: list[tuple[str, int]] = []
        self.freed = 0
        self.n = 0

    def free_memory(self):
        self.freed += 1

    def health(self):
        if not self.healthy:
            raise ComfyError("connection refused")
        return {"system": {"comfyui_version": "test"},
                "devices": [{"name": "fake GPU", "vram_free": 1}]}

    def object_info(self):
        return object_info()

    def upload_image(self, data, filename, subfolder=""):
        self.uploads.append((filename, len(data)))
        return f"{subfolder}/{filename}" if subfolder else filename

    def run(self, workflow, cancel=None, on_status=None):
        self.submitted.append(workflow)
        self.n += 1
        if on_status:
            on_status("running")
        if self.fail and self.fail.pop(0):
            raise ComfyError("CUDA out of memory")
        tag = self.pixels.pop(0) if self.pixels else 100 + self.n
        cached = self.cached.pop(0) if self.cached else False
        # Like SaveImage, embed the submitted API workflow as metadata.
        data = png(tag, {"prompt": json.dumps(workflow)})
        return JobResult(image_bytes=data, prompt_id=f"p{self.n}",
                         filename=f"img{self.n}.png", elapsed_s=0.01,
                         worker_exec_s=0.01, queue_wait_s=0.0,
                         workflow=workflow,
                         cached_nodes=["1", "5"] if cached else ["1"])


class FakeLlama:
    def __init__(self, healthy=True, vision=True):
        self.healthy = healthy
        self.vision = vision

    def health(self):
        from imageforge.llama_client import LlamaError
        if not self.healthy:
            raise LlamaError("connection refused")
        return {"model": "fake-qwen", "n_ctx": 16384, "vision": self.vision}


def evaluation(criteria, *, scores=8, met=True, verdict="refine",
               defects=None) -> dict:
    if isinstance(scores, int):
        scores = {k: scores for k in ("brief_adherence", "composition",
                                      "consistency", "image_quality")}
    if isinstance(met, bool):
        met = [met] * len(criteria)
    return {"description": "an image", "summary": "ok",
            "criteria": [{"number": i + 1, "met": m, "note": ""}
                         for i, m in enumerate(met)],
            "scores": scores, "defects": defects or [], "verdict": verdict}


class FakeDirector:
    """Scripted model decisions.

    ``evals``: list of evaluation dicts (or exceptions) consumed in order.
    ``compares``: list of True/False/None (or exceptions) consumed in order.
    ``refines``: list of Refinement (or exceptions) consumed in order.
    """

    def __init__(self, *, criteria=None, evals=None, compares=None,
                 refines=None, plan_error=False, llama=None):
        self.criteria = criteria or ["a red car", "a workshop"]
        self.evals = list(evals or [])
        self.compares = list(compares or [])
        self.refines = list(refines or [])
        self.plan_error = plan_error
        self.llama = llama or FakeLlama()
        self.calls: list[str] = []
        self.refine_kwargs: list[dict] = []

    def plan(self, brief, criteria=None, image=None):
        self.calls.append("plan")
        self.plan_image = image
        if self.plan_error:
            raise CreativeError("model returned nonsense")
        return Plan("interp", list(criteria or self.criteria),
                    "red car, workshop, warm light", "cartoon")

    def evaluate(self, image, brief, criteria, prompt) -> Evaluation:
        self.calls.append("evaluate")
        item = self.evals.pop(0) if self.evals else evaluation(criteria)
        if isinstance(item, Exception):
            raise item
        return parse_evaluation(item, criteria)

    def compare(self, best_image, new_image, brief, criteria):
        self.calls.append("compare")
        item = self.compares.pop(0) if self.compares else None
        if isinstance(item, Exception):
            raise item
        return Comparison(new_is_better=item, confidence="high",
                          reason="scripted")

    def refine(self, brief, criteria, **kw):
        self.calls.append("refine")
        self.refine_kwargs.append(kw)
        item = self.refines.pop(0) if self.refines else refinement(
            "txt2img", f"prompt variant {len(self.refine_kwargs)} with "
                       f"unique words {len(self.refine_kwargs) * 7}")
        if isinstance(item, Exception):
            raise item
        return item


def refinement(decision, prompt="a different prompt", denoise=None,
               negative="") -> Refinement:
    return Refinement(decision=decision, rationale=f"scripted {decision}",
                      positive_prompt=prompt, negative_prompt=negative,
                      denoise=denoise, expected_improvement="better")


__all__ = ["FakeComfy", "FakeDirector", "FakeLlama", "WorkflowTemplate",
           "canvas", "config", "evaluation", "object_info", "png",
           "refinement", "registry"]
