"""First-run setup shared by the GUI wizard and ``imageforge setup``.

Collects where llama.cpp and ComfyUI are running, tests both connections,
and saves the answers to the per-user config. No Tk here, so it can be used
(and tested) without a display.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse, urlunparse

from .config import (DEFAULTS, LOCAL_HOSTS, display_names, host_label,
                     save_settings)
from .paths import default_runs_dir

LLAMA_PORT = 8080
COMFY_PORT = 8188

LAYOUT_LOCAL = "local"      # both servers on this computer
LAYOUT_REMOTE = "remote"    # one or both on other computers

GPU_TIPS = {
    "shared": ("Both servers share one GPU. Start llama.cpp first: it "
               "reserves its memory at startup, and ComfyUI then uses what "
               "is left (moving parts of the model to system RAM if needed, "
               "which is slower)."),
    "separate": ("Give each server its own GPU, for example "
                 "CUDA_VISIBLE_DEVICES=0 for llama-server and "
                 "--cuda-device 1 for ComfyUI's main.py."),
}


def normalise_url(text: str, service: str) -> str:
    """Turn '192.168.1.20' or 'host:8188' into a full service URL.

    ``service`` is ``"llama"`` (adds port 8080 and the ``/v1`` path) or
    ``"comfy"`` (adds port 8188). Raises ValueError for unusable input.
    """
    text = (text or "").strip()
    if not text:
        raise ValueError("enter an address")
    if "://" not in text:
        text = "http://" + text
    parsed = urlparse(text)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("the address must start with http:// or https://")
    try:
        host, port = parsed.hostname, parsed.port
    except ValueError as exc:      # e.g. a non-numeric port
        raise ValueError(f"invalid address: {exc}") from exc
    if not host:
        raise ValueError("the address has no host name or IP")
    if port is None:
        port = LLAMA_PORT if service == "llama" else COMFY_PORT
    netloc = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    path = parsed.path.rstrip("/")
    if service == "llama" and not path:
        path = "/v1"
    return urlunparse((parsed.scheme, netloc, path, "", "", ""))


def is_local(url: str) -> bool:
    try:
        return (urlparse(url).hostname or "").lower() in LOCAL_HOSTS
    except ValueError:
        return False


# ------------------------------------------------------------------ probes

def probe_llama(url: str, timeout: float = 10.0) -> dict:
    """Connection test. Never raises; ``ok`` and ``message`` summarise."""
    from .llama_client import LlamaClient, LlamaError
    out: dict = {"ok": False, "url": url}
    try:
        out.update(LlamaClient(url, timeout=timeout).health(), ok=True)
    except LlamaError as exc:
        out["error"] = str(exc)
    except Exception as exc:  # noqa: BLE001 - report anything to the user
        out["error"] = f"{type(exc).__name__}: {exc}"
    out["message"] = describe_llama(out)
    return out


def describe_llama(p: dict) -> str:
    if not p.get("ok"):
        return f"Not reachable: {p.get('error', 'unknown error')}"
    model = Path(str(p.get("model") or "?")).name
    text = f"Connected: {model}"
    if p.get("n_ctx"):
        text += f", context {p['n_ctx']}"
    if p.get("vision") is False:
        text += (". This model has no image input, so it cannot evaluate "
                 "images: load a vision model with its --mmproj file.")
    elif p.get("vision") is None:
        text += ". The server does not report whether it accepts images."
    else:
        text += ", accepts images."
    return text


def probe_comfy(url: str, cfg: dict | None = None,
                timeout: float = 10.0) -> dict:
    """Connection test plus a check that the bundled workflows' models are
    installed. Never raises."""
    from .comfy_client import ComfyClient, ComfyError
    from .runtime import build_registry
    out: dict = {"ok": False, "url": url, "problems": []}
    client = ComfyClient(url, http_timeout=timeout)
    try:
        stats = client.health()
        dev = (stats.get("devices") or [{}])[0]
        out.update(ok=True,
                   version=stats.get("system", {}).get("comfyui_version"),
                   gpu=dev.get("name"), vram_total=dev.get("vram_total"),
                   vram_free=dev.get("vram_free"))
        object_info = client.object_info()
        registry = build_registry(cfg or _defaults_cfg())
        registry.validate(object_info)
        for name, problems in sorted(registry.unavailable.items()):
            out["problems"] += [f"{name}: {p}" for p in problems]
        out["templates_ok"] = [t.name for t in registry.all()
                               if t.name not in registry.unavailable]
    except ComfyError as exc:
        out["error"] = str(exc)
    except Exception as exc:  # noqa: BLE001 - report anything to the user
        out["error"] = f"{type(exc).__name__}: {exc}"
    out["message"] = describe_comfy(out)
    return out


def describe_comfy(p: dict) -> str:
    if not p.get("ok"):
        return f"Not reachable: {p.get('error', 'unknown error')}"
    from .labels import short_gpu
    text = f"Connected: ComfyUI {p.get('version') or '?'}"
    if p.get("gpu"):
        text += f" on {short_gpu(p['gpu'])}"
    if p.get("vram_total"):
        text += (f", {(p.get('vram_free') or 0) / 2**30:.1f} of "
                 f"{p['vram_total'] / 2**30:.1f} GiB VRAM free")
    if p.get("error"):
        text += f". Could not check workflows: {p['error']}"
    elif p.get("problems"):
        text += (". Some workflows cannot run yet:\n  "
                 + "\n  ".join(p["problems"][:6]) +
                 "\nThe bundled workflows need the SDXL base checkpoint "
                 "sd_xl_base_1.0.safetensors in ComfyUI's models/checkpoints "
                 "folder.")
    else:
        text += ". Workflows ready."
    return text


def _defaults_cfg() -> dict:
    from .config import BUILTIN_WORKFLOWS
    from .paths import user_workflows_dir
    cfg = copy.deepcopy(DEFAULTS)
    paths = [str(BUILTIN_WORKFLOWS)]
    if user_workflows_dir().is_dir():
        paths.append(str(user_workflows_dir()))
    cfg["workflows"]["paths"] = paths
    return cfg


# ---------------------------------------------------------------- choices

@dataclass
class SetupChoices:
    layout: str = LAYOUT_LOCAL
    gpus: str = "shared"          # "shared" or "separate" (local layout)
    llama_url: str = DEFAULTS["llama"]["url"]
    comfy_url: str = DEFAULTS["comfy"]["url"]
    controller_name: str = ""     # blank = derived from the address
    worker_name: str = ""
    output_dir: str = ""          # blank = per-user default
    free_memory: bool = False

    @classmethod
    def from_config(cls, cfg: dict) -> "SetupChoices":
        """Prefill from the current settings (reopening the wizard)."""
        llama, comfy = cfg["llama"]["url"], cfg["comfy"]["url"]
        machines = cfg.get("machines") or {}
        out = cfg.get("output_dir") or ""
        if out and Path(out) == default_runs_dir():
            out = ""
        free = bool(cfg["comfy"].get("free_memory_after_job"))
        local = is_local(llama) and is_local(comfy)
        if cfg.get("_config_path") is None and local:
            free = True     # first run: one shared GPU is the common case
        return cls(layout=LAYOUT_LOCAL if local else LAYOUT_REMOTE,
                   gpus="shared" if free else "separate",
                   llama_url=llama, comfy_url=comfy,
                   controller_name=machines.get("controller") or "",
                   worker_name=machines.get("worker") or "",
                   output_dir=out, free_memory=free)

    def apply_layout(self, layout: str) -> None:
        """Switching to "this computer" fills in the local addresses.

        Unloading ComfyUI's models follows the GPU answer for one computer
        and is off for separate computers (it can be changed afterwards).
        """
        self.layout = layout
        if layout == LAYOUT_LOCAL:
            self.llama_url = DEFAULTS["llama"]["url"]
            self.comfy_url = DEFAULTS["comfy"]["url"]
            self.free_memory = self.gpus == "shared"
        else:
            self.free_memory = False

    def apply_gpus(self, gpus: str) -> None:
        self.gpus = gpus
        self.free_memory = gpus == "shared"

    def to_updates(self) -> dict:
        """The settings to save (validated by save_settings)."""
        return {
            "machines": {"controller": self.controller_name.strip() or None,
                         "worker": self.worker_name.strip() or None},
            "llama": {"url": normalise_url(self.llama_url, "llama")},
            "comfy": {"url": normalise_url(self.comfy_url, "comfy"),
                      "free_memory_after_job": bool(self.free_memory)},
            "output_dir": self.output_dir.strip() or None,
        }

    def shown_names(self) -> dict:
        """How the computers will be labelled with these choices."""
        u = self.to_updates()
        return display_names({"machines": u["machines"],
                              "llama": u["llama"], "comfy": u["comfy"]})


def save_choices(choices: SetupChoices, path: str | Path | None = None
                 ) -> Path:
    return save_settings(choices.to_updates(), path)


# --------------------------------------------------------- command line

def interactive_setup(cfg: dict, *, ask: Callable[[str], str] = input,
                      say: Callable[[str], None] = print,
                      probe_l: Callable[[str], dict] = probe_llama,
                      probe_c: Callable[..., dict] = probe_comfy,
                      config_path: str | None = None) -> int:
    """Question-and-answer setup for terminals. Returns an exit code."""
    c = SetupChoices.from_config(cfg)
    say("ImageForge setup. Press Enter to keep the value in [brackets], "
        "or type - to clear it.\n")
    say("Where are llama.cpp and ComfyUI running?")
    say("  1. Both on this computer")
    say("  2. On other computers (or one here, one elsewhere)")
    layout = _choose(ask, "Choice", "1" if c.layout == LAYOUT_LOCAL else "2",
                     ("1", "2"))
    c.apply_layout(LAYOUT_LOCAL if layout == "1" else LAYOUT_REMOTE)
    if c.layout == LAYOUT_LOCAL:
        say("\nHow many GPUs do they use?")
        say("  1. One GPU, shared by both")
        say("  2. A separate GPU for each")
        g = _choose(ask, "Choice", "1" if c.gpus == "shared" else "2",
                    ("1", "2"))
        c.apply_gpus("shared" if g == "1" else "separate")
        say("Tip: " + GPU_TIPS[c.gpus])

    for service, label, attr, probe in (
            ("llama", "llama.cpp server (vision model)", "llama_url",
             probe_l),
            ("comfy", "ComfyUI", "comfy_url", None)):
        while True:
            say("")
            raw = _ask(ask, f"{label} address (IP or URL)",
                       getattr(c, attr))
            try:
                url = normalise_url(raw, service)
            except ValueError as exc:
                say(f"  {exc}")
                continue
            setattr(c, attr, url)
            say(f"  Testing {url} ...")
            result = probe(url) if probe else probe_c(url)
            say("  " + result["message"].replace("\n", "\n  "))
            if result["ok"] or _yes(ask, "  Use this address anyway?", False):
                break

    say("\nNames for the two computers, shown in progress and timings.")
    say("Leave blank to show the address instead.")
    names = c.shown_names()
    c.controller_name = _ask(ask, "  llama.cpp computer name",
                             c.controller_name or "",
                             blank_hint=names["controller"])
    c.worker_name = _ask(ask, "  ComfyUI computer name", c.worker_name or "",
                         blank_hint=names["worker"])

    say("")
    c.output_dir = _ask(ask, "Folder for runs", c.output_dir or "",
                        blank_hint=str(default_runs_dir()))
    c.free_memory = _yes(ask, "Unload ComfyUI's models after each image "
                              "(frees VRAM, slower)?", c.free_memory)
    try:
        path = save_choices(c, config_path)
    except (OSError, ValueError) as exc:
        say(f"\nCould not save the settings: {exc}")
        return 2
    say(f"\nSaved to {path}")
    say("Run `imageforge.sh check` to confirm everything is ready.")
    return 0


def _ask(ask, prompt: str, default: str, blank_hint: str | None = None
         ) -> str:
    shown = default or (f"blank = {blank_hint}" if blank_hint else "")
    answer = ask(f"{prompt} [{shown}]: ").strip()
    if answer == "-":          # explicit clear
        return ""
    return answer or default


def _choose(ask, prompt: str, default: str, options: tuple) -> str:
    while True:
        answer = ask(f"{prompt} [{default}]: ").strip() or default
        if answer in options:
            return answer


def _yes(ask, prompt: str, default: bool) -> bool:
    answer = ask(f"{prompt} [{'Y/n' if default else 'y/N'}]: ").strip()
    return default if not answer else answer.lower().startswith("y")


__all__ = ["GPU_TIPS", "LAYOUT_LOCAL", "LAYOUT_REMOTE", "SetupChoices",
           "describe_comfy", "describe_llama", "host_label",
           "interactive_setup", "is_local", "normalise_url", "probe_comfy",
           "probe_llama", "save_choices"]
