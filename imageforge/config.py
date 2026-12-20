"""Configuration loading with defaults.

Settings live in the per-user ``config.json`` (see ``paths.py``), written by
the setup wizard. Any key omitted from it falls back to the defaults below,
so a partial config is always valid. Relative paths are resolved against the
directory containing the config file.

A ``config.json`` in the program folder (from versions before 0.5) is
copied to the per-user location once by :func:`migrate_legacy_config`.
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
from pathlib import Path
from urllib.parse import urlparse

from .paths import (default_runs_dir, user_config_dir, user_config_path,
                    user_workflows_dir)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BUILTIN_WORKFLOWS = PROJECT_ROOT / "workflows"

# Bundled templates renamed in 0.5; old names in existing configs still work.
LEGACY_TEMPLATE_NAMES = {"morks_sdxl_txt2img": "sdxl_base_txt2img",
                         "morks_sdxl_img2img": "sdxl_base_img2img"}

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "0.0.0.0"}

DEFAULTS: dict = {
    # Display names for the computers running llama.cpp (controller) and
    # ComfyUI (worker). null = derived from the service address: "This
    # computer" for a local address, otherwise the host name or IP.
    "machines": {"controller": None, "worker": None},
    "llama": {
        "url": "http://127.0.0.1:8080/v1",
        "model": None,            # null = whatever llama.cpp is serving
        "timeout": 300,
        "thinking": None,         # null = server default; true/false forces
        "max_tokens": 3072,       # per request, includes reasoning tokens
        "max_image_side": 1024,
        # Stream responses: live reasoning display, prompt cancellation and
        # reasoning saved per request. Falls back automatically if the
        # server does not stream.
        "stream": True,
        "temperatures": {"plan": 0.6, "evaluate": 0.2, "compare": 0.1,
                         "refine": 0.6},
    },
    "comfy": {
        "url": "http://127.0.0.1:8188",
        "gen_timeout": 600,
        "poll_interval": 1.0,
        "http_timeout": 30,
        "upload_subfolder": "imageforge",
        "output_prefix": "imageforge",
        # Ask ComfyUI to unload its models after each image. Frees VRAM
        # between images when ComfyUI shares a GPU with llama.cpp or other
        # programs, at the cost of reloading the model for every image.
        "free_memory_after_job": False,
    },
    "workflows": {
        # Extra template files or directories (every *.template.json is
        # loaded). The bundled templates and the per-user workflows folder
        # are always loaded as well.
        "paths": [],
        # Preferred template per operation; others are used as fallbacks.
        "preferred": {"txt2img": "sdxl_base_txt2img",
                      "img2img": "sdxl_base_img2img"},
    },
    "generation": {
        # Image size preset (see imageforge/sizes.py):
        # quality fast | standard | high; aspect 1:1 | 4:3 | 16:9;
        # orientation landscape | portrait (ignored for 1:1).
        "quality": "fast",
        "aspect": "1:1",
        "orientation": "landscape",
        # Explicit size overrides the preset when set (multiples of 8).
        "width": None,
        "height": None,
        # null = keep the verified template value
        "steps": None,
        "cfg": None,
        # Seeds are always set explicitly in the submitted API workflow.
        # seed_mode "unique": every candidate gets a seed not yet used in the
        #   run (generation.seed, if set, is used for the first one).
        # "fixed": every candidate uses generation.seed (controlled prompt
        #   experiments); "reuse_best": refinements reuse the best
        #   candidate's seed.
        "seed": None,
        "seed_mode": "unique",
        "negative_prompt": "blurry, distorted, low quality, duplicate "
                           "objects, text, watermark, oversaturated",
        "img2img_denoise": 0.45,
        "denoise_min": 0.25,
        "denoise_max": 0.7,
    },
    "loop": {
        "max_iterations": 3,             # total generation attempts
        "accept_score": 8.0,
        "max_consecutive_failures": 2,
        "max_duplicate_retries": 2,      # identical outputs; not iterations
        "prompt_similarity_threshold": 0.9,
        "pairwise_compare": True,
        "compare_margin": 1.5,           # score gap decided without pairwise
        "min_improvement": 0.5,          # needed when deciding by score
    },
    "scoring": {
        "weights": {"brief_adherence": 0.4, "composition": 0.2,
                    "consistency": 0.2, "image_quality": 0.2},
        "major_defect_penalty": 0.5,
        "critical_defect_penalty": 1.5,
        "unmet_criterion_penalty": 0.4,
    },
    "storage": {
        # After each run, delete the non-best iteration images of finished
        # runs older than prune_after_days. best.png, prompts, evaluations,
        # workflows and logs are kept; runs marked Keep are never touched.
        "auto_prune": True,
        "prune_after_days": 14,
    },
    # Run folders. null = the per-user data folder (see paths.py).
    "output_dir": None,
}


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def default_config_path() -> Path | None:
    """The per-user config file, if it has been created."""
    p = user_config_path()
    return p if p.exists() else None


def legacy_config_path() -> Path:
    """Where versions before 0.5 kept their settings (program folder)."""
    return PROJECT_ROOT / "config.json"


def _read_json_object(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a JSON object")
    return data


def migrate_legacy_config() -> Path | None:
    """Copy a pre-0.5 program-folder config.json to the per-user location.

    Only happens when no per-user config exists yet. Relative paths are made
    absolute so existing run folders stay where they are, and the renamed
    bundled templates are updated. Returns the new path, or None.
    """
    legacy, target = legacy_config_path(), user_config_path()
    if target.exists() or not legacy.is_file():
        return None
    data = _read_json_object(legacy)
    # The old default run folder was "runs" in the program folder.
    out = Path(str(data.get("output_dir") or "runs")).expanduser()
    data["output_dir"] = str(out if out.is_absolute() else PROJECT_ROOT / out)
    wf = data.get("workflows")
    if isinstance(wf, dict):
        paths = wf.get("paths") or []
        if isinstance(paths, str):
            paths = [paths]
        kept = []
        for p in paths:
            full = resolve(p, PROJECT_ROOT)
            if full.resolve() != BUILTIN_WORKFLOWS.resolve():
                kept.append(str(full))
        wf["paths"] = kept
        if isinstance(wf.get("preferred"), dict):
            wf["preferred"] = {k: LEGACY_TEMPLATE_NAMES.get(v, v)
                               for k, v in wf["preferred"].items()}
    write_json_atomic(target, data)
    return target


def load_config(path: str | Path | None = None, *,
                allow_missing: bool = False) -> dict:
    """Load and merge config; resolve relative paths. Raises on bad JSON.

    ``cfg["_config_path"]`` is None when no config file exists yet (first
    run: the setup wizard has not been completed). With ``allow_missing``,
    an explicit ``path`` that does not exist yet gives the defaults.
    """
    cfg_path = Path(path).expanduser() if path else default_config_path()
    if cfg_path is not None and allow_missing and not cfg_path.exists():
        cfg_path = None
    user: dict = {}
    base_dir = user_config_dir()
    if cfg_path is not None:
        user = _read_json_object(cfg_path)
        base_dir = cfg_path.resolve().parent
    cfg = deep_merge(DEFAULTS, user)
    cfg["_config_path"] = str(cfg_path.resolve()) if cfg_path else None
    out = cfg.get("output_dir")
    cfg["output_dir"] = str(default_runs_dir() if not out else
                            _resolve_plain(out, base_dir))
    paths = cfg["workflows"].get("paths") or []
    if isinstance(paths, str):
        paths = [paths]
    search = [BUILTIN_WORKFLOWS]
    if user_workflows_dir().is_dir():
        search.append(user_workflows_dir())
    search += [resolve(p, base_dir) for p in paths]
    seen: set[Path] = set()
    cfg["workflows"]["paths"] = []
    for p in search:
        key = p.resolve()
        if key not in seen:
            seen.add(key)
            cfg["workflows"]["paths"].append(str(p))
    cfg["workflows"]["preferred"] = {
        k: LEGACY_TEMPLATE_NAMES.get(v, v)
        for k, v in (cfg["workflows"].get("preferred") or {}).items()}
    validate_config(cfg)
    return cfg


def _resolve_plain(p: str, base: Path) -> Path:
    path = Path(p).expanduser()
    return path if path.is_absolute() else base / path


def resolve(p: str, base: Path) -> Path:
    path = Path(p).expanduser()
    if path.is_absolute():
        return path
    # Prefer the config's directory, fall back to the project root.
    candidate = base / path
    if candidate.exists() or base == PROJECT_ROOT:
        return candidate
    alt = PROJECT_ROOT / path
    return alt if alt.exists() else candidate


def validate_config(cfg: dict) -> None:
    """Raise ValueError for invalid settings."""
    for section in ("llama", "comfy"):
        url = cfg[section].get("url")
        parsed = urlparse(url) if isinstance(url, str) else None
        if parsed is None or parsed.scheme not in ("http", "https") or \
                not parsed.hostname:
            raise ValueError(f"{section}.url must be an http:// or https:// "
                             f"address, got {url!r}")
    for role in ("controller", "worker"):
        name = (cfg.get("machines") or {}).get(role)
        if name is not None and not isinstance(name, str):
            raise ValueError(f"machines.{role} must be text or null")
    loop = cfg["loop"]
    if int(loop["max_iterations"]) < 1:
        raise ValueError("loop.max_iterations must be at least 1")
    if not 0 <= float(loop["accept_score"]) <= 10:
        raise ValueError("loop.accept_score must be between 0 and 10")
    gen = cfg["generation"]
    from .sizes import ASPECTS, ORIENTATIONS, QUALITIES
    for key, allowed in (("quality", QUALITIES), ("aspect", ASPECTS),
                         ("orientation", ORIENTATIONS)):
        if gen[key] not in allowed:
            raise ValueError(f"generation.{key} must be one of "
                             f"{', '.join(allowed)}")
    if gen["seed_mode"] not in ("unique", "fixed", "reuse_best"):
        raise ValueError("generation.seed_mode must be unique, fixed or "
                         "reuse_best")
    seed = gen.get("seed")
    if seed is not None and (isinstance(seed, bool) or
                             not isinstance(seed, int) or
                             not 0 <= seed <= 2**32 - 1):
        raise ValueError("generation.seed must be null or an integer "
                         "0-4294967295")
    if gen["seed_mode"] == "fixed" and seed is None:
        raise ValueError("generation.seed_mode 'fixed' needs "
                         "generation.seed")
    days = cfg["storage"]["prune_after_days"]
    if isinstance(days, bool) or not isinstance(days, (int, float)) or \
            days < 0:
        raise ValueError("storage.prune_after_days must be a number >= 0")
    lo, hi = float(gen["denoise_min"]), float(gen["denoise_max"])
    if not 0 < lo <= hi <= 1:
        raise ValueError("generation.denoise_min/max must satisfy "
                         "0 < min <= max <= 1")
    for dim in ("width", "height"):
        v = gen.get(dim)
        if v is not None and (int(v) < 256 or int(v) % 8):
            raise ValueError(f"generation.{dim} must be >= 256 and a "
                             "multiple of 8")


# ------------------------------------------------------------ display names

def host_label(url: str | None) -> str:
    """'This computer' for a local address, else the host name or IP."""
    try:
        host = urlparse(url or "").hostname or ""
    except ValueError:
        host = ""
    if not host:
        return "Unknown"
    return "This computer" if host.lower() in LOCAL_HOSTS else host


def display_names(cfg: dict) -> dict:
    """Names shown for the controller (llama.cpp) and worker (ComfyUI)."""
    machines = cfg.get("machines") or {}
    out = {}
    for role, section in (("controller", "llama"), ("worker", "comfy")):
        name = (machines.get(role) or "").strip()
        out[role] = name or host_label(cfg.get(section, {}).get("url"))
    return out


# ------------------------------------------------------------------ saving

def write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".config-",
                               suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
            fh.write("\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def save_settings(updates: dict, path: str | Path | None = None) -> Path:
    """Merge ``updates`` into the config file (per-user by default).

    Only the given keys change; anything else already in the file is kept.
    The result is validated before it is written.
    """
    target = Path(path).expanduser() if path else user_config_path()
    current = _read_json_object(target) if target.exists() else {}
    merged = deep_merge(current, updates)
    candidate = deep_merge(DEFAULTS, merged)
    if not candidate.get("output_dir"):
        candidate["output_dir"] = str(default_runs_dir())
    validate_config(candidate)
    write_json_atomic(target, merged)
    return target
