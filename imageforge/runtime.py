"""Construction of clients, registry and orchestrator from configuration.

Shared by the command line and the graphical interface so both behave
identically.
"""

from __future__ import annotations

import random
import threading
from typing import Callable

from .comfy_client import ComfyClient, ComfyError
from .creative import CreativeDirector
from .llama_client import LlamaClient, LlamaError
from .orchestrator import ORCHESTRATED_OPERATIONS, Orchestrator
from .workflows import WorkflowRegistry


def build_comfy(cfg: dict) -> ComfyClient:
    c = cfg["comfy"]
    return ComfyClient(c["url"], gen_timeout=float(c["gen_timeout"]),
                       poll_interval=float(c["poll_interval"]),
                       http_timeout=float(c["http_timeout"]))


def build_llama(cfg: dict) -> LlamaClient:
    c = cfg["llama"]
    return LlamaClient(c["url"], model=c.get("model"),
                       timeout=float(c["timeout"]), thinking=c.get("thinking"),
                       max_image_side=int(c["max_image_side"]),
                       stream=bool(c.get("stream", True)))


def build_registry(cfg: dict) -> WorkflowRegistry:
    w = cfg["workflows"]
    return WorkflowRegistry.from_paths(w["paths"],
                                       preferred=w.get("preferred"))


def build_orchestrator(cfg: dict, *,
                       on_event: Callable[[dict], None] | None = None,
                       cancel: threading.Event | None = None) -> Orchestrator:
    llama = build_llama(cfg)
    director = CreativeDirector(llama,
                                temperatures=cfg["llama"]["temperatures"],
                                max_tokens=int(cfg["llama"]["max_tokens"]))
    return Orchestrator(cfg, build_comfy(cfg), director, build_registry(cfg),
                        on_event=on_event, cancel=cancel,
                        rng=random.Random())


def check_services(cfg: dict) -> dict:
    """Connectivity and workflow validation report (never raises)."""
    report: dict = {"comfyui": {"url": cfg["comfy"]["url"], "ok": False},
                    "llama": {"url": cfg["llama"]["url"], "ok": False},
                    "workflows": {}, "operations": [], "ok": False}
    comfy = build_comfy(cfg)
    object_info = None
    try:
        stats = comfy.health()
        dev = (stats.get("devices") or [{}])[0]
        q = comfy.queue_status()
        object_info = comfy.object_info()
        report["comfyui"].update(
            ok=True, version=stats.get("system", {}).get("comfyui_version"),
            gpu=dev.get("name"), vram_total=dev.get("vram_total"),
            vram_free=dev.get("vram_free"), queue_running=q["running"],
            queue_pending=q["pending"])
    except ComfyError as exc:
        report["comfyui"]["error"] = str(exc)
    try:
        report["llama"].update(ok=True, **build_llama(cfg).health())
    except LlamaError as exc:
        report["llama"]["error"] = str(exc)

    registry = build_registry(cfg)
    for path, err in registry.load_errors.items():
        report["workflows"][path] = {"ok": False, "problems": [err]}
    if object_info is not None:
        registry.validate(object_info)
    for t in registry.all():
        problems = registry.unavailable.get(t.name, [])
        report["workflows"][t.name] = {
            "ok": object_info is not None and not problems,
            "capabilities": t.capabilities, "model_family": t.model_family,
            "models": t.requires.get("models", {}),
            "problems": problems if object_info is not None
            else ["not validated: ComfyUI unreachable"]}
    if object_info is not None:
        caps = registry.capabilities()
        report["operations"] = [
            {"operation": op, "template": registry.select(op).name}
            for op in ORCHESTRATED_OPERATIONS if op in caps]
    report["ok"] = (report["comfyui"]["ok"] and report["llama"]["ok"] and
                    report["llama"].get("vision") is not False and
                    any(o["operation"] == "txt2img"
                        for o in report["operations"]))
    return report


def quick_status(cfg: dict) -> dict:
    """Lightweight worker/model status for periodic display (never raises)."""
    out: dict = {"comfyui": {"ok": False}, "llama": {"ok": False}}
    comfy = build_comfy(cfg)
    try:
        stats = comfy.health()
        dev = (stats.get("devices") or [{}])[0]
        q = comfy.queue_status()
        out["comfyui"] = {"ok": True, "gpu": dev.get("name"),
                          "vram_free": dev.get("vram_free"),
                          "vram_total": dev.get("vram_total"),
                          "running": q["running"], "pending": q["pending"]}
    except ComfyError as exc:
        out["comfyui"]["error"] = str(exc)
    try:
        out["llama"] = {"ok": True, **build_llama(cfg).health()}
    except LlamaError as exc:
        out["llama"]["error"] = str(exc)
    return out
