"""Autonomous generate -> evaluate -> compare -> refine loop.

All control flow is deterministic Python: iteration limits, failure limits,
seed management, duplicate detection, best-candidate retention, acceptance
and stopping. Judgement (prompts, visual evaluation, pairwise preference,
choice of next action) is delegated to the ``CreativeDirector``.

Every step is persisted under ``runs/<run_id>/`` (``state.json``,
``events.jsonl``, per-iteration images, workflows and evaluations), so neither
the model nor the user interface needs to remember the run's history.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import shutil
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from .comfy_client import ComfyCancelled, ComfyClient, ComfyError
from .creative import (CreativeDirector, CreativeError, Evaluation,
                       clean_prompt, prompt_similarity, score_evaluation)
from .imaging import ImageDataError, embedded_input, pixel_hash
from .llama_client import LlamaCancelled, LlamaError
from .sizes import nearest_preset, resolve_size
from .storage import auto_prune, human_bytes
from .workflows import WorkflowError, WorkflowRegistry, validate_api

log = logging.getLogger("imageforge.orchestrator")

SEED_MAX = 2**32 - 1

# Operations the loop can currently supply inputs for. Templates may declare
# further capabilities (e.g. inpaint, outpaint); they become selectable once
# the orchestrator can provide their inputs (masks, expansion sizes).
ORCHESTRATED_OPERATIONS = ("txt2img", "img2img")

# Final outcomes (also used for CLI exit codes).
ACCEPTED = "accepted"
ITERATION_LIMIT = "iteration_limit"
NO_IMPROVEMENT = "no_meaningful_improvement"
STALLED = "refinement_stalled"
TOO_MANY_FAILURES = "too_many_failures"
DUPLICATE_OUTPUTS = "duplicate_outputs"
CANCELLED = "cancelled"
WORKER_UNAVAILABLE = "worker_unavailable"
MODEL_UNAVAILABLE = "model_unavailable"
INVALID_WORKFLOW = "invalid_workflow"
INVALID_INPUT = "invalid_input"
ERROR = "error"

OUTCOME_TEXT = {
    ACCEPTED: "Accepted - the best image meets the acceptance criteria",
    ITERATION_LIMIT: "Iteration limit reached - best image retained",
    NO_IMPROVEMENT: "Stopped - no meaningful improvement expected",
    STALLED: "Stopped - refinement kept repeating earlier prompts",
    TOO_MANY_FAILURES: "Stopped - repeated generation or evaluation failures",
    DUPLICATE_OUTPUTS: "Stopped - the worker kept returning identical images",
    CANCELLED: "Cancelled by user",
    WORKER_UNAVAILABLE: "Generation worker unavailable",
    MODEL_UNAVAILABLE: "Local language model unavailable",
    INVALID_WORKFLOW: "Workflow template failed validation",
    INVALID_INPUT: "The starting image could not be used",
    ERROR: "Stopped - unexpected error",
}


class _Stop(Exception):
    def __init__(self, outcome: str, reason: str):
        super().__init__(reason)
        self.outcome = outcome
        self.reason = reason


# ---------------------------------------------------------------- records

@dataclass
class Action:
    """One requested generation, independent of the template that runs it.

    ``operation`` is a capability (txt2img, img2img, ...); the registry picks
    the template. ``image_inputs`` maps image/mask parameters to references:
    ``"candidate:<iteration>"`` or ``"file:<path>"``. ``extra`` carries further
    operation-specific parameters (reserved for e.g. canvas expansion).
    """
    operation: str
    positive: str
    negative: str
    seed: int
    denoise: float | None = None
    image_inputs: dict[str, str] = field(default_factory=dict)
    extra: dict = field(default_factory=dict)
    reason: str = ""
    template: str = ""             # filled in when the template is chosen

    @property
    def source_iteration(self) -> int | None:
        ref = self.image_inputs.get("source_image", "")
        if ref.startswith("candidate:"):
            return int(ref.split(":", 1)[1])
        return None

    def signature(self, extra: dict) -> str:
        key = json.dumps([self.operation, self.positive.strip().lower(),
                          self.negative.strip().lower(), self.seed,
                          self.denoise, self.image_inputs, self.extra, extra],
                         sort_keys=True)
        return hashlib.sha256(key.encode()).hexdigest()


@dataclass
class Candidate:
    """One generation attempt.

    ``iteration`` is the unique attempt number (file names, references).
    ``slot`` is the counted iteration it occupies (1..max_iterations).
    Duplicate outputs have ``counted`` False and do not use up a slot.
    """
    iteration: int
    action: Action
    slot: int = 0
    counted: bool = True
    seed_submitted: int | None = None     # read back from the API workflow
    seed_confirmed: bool | None = None    # matches seed embedded in the PNG
    pixel_hash: str | None = None
    duplicate_of: int | None = None
    sampler_cached: bool = False          # ComfyUI served sampler from cache
    image_path: str | None = None
    prompt_id: str | None = None
    gen_elapsed_s: float = 0.0
    worker_exec_s: float | None = None
    eval_elapsed_s: float = 0.0
    compare_elapsed_s: float = 0.0
    evaluation: Evaluation | None = None
    error: str | None = None
    best_decision: str = ""
    became_best: bool = False

    @property
    def score(self) -> float | None:
        return self.evaluation.overall if self.evaluation else None

    def to_dict(self) -> dict:
        d = {
            "iteration": self.iteration,
            "slot": self.slot,
            "counted": self.counted,
            "action": asdict(self.action),
            "seed": self.action.seed,
            "seed_submitted": self.seed_submitted,
            "seed_confirmed": self.seed_confirmed,
            "pixel_hash": self.pixel_hash,
            "duplicate_of": self.duplicate_of,
            "sampler_cached": self.sampler_cached,
            "image": self.image_path,
            "prompt_id": self.prompt_id,
            "gen_elapsed_s": round(self.gen_elapsed_s, 2),
            "worker_exec_s": (round(self.worker_exec_s, 2)
                              if self.worker_exec_s is not None else None),
            "eval_elapsed_s": round(self.eval_elapsed_s, 2),
            "compare_elapsed_s": round(self.compare_elapsed_s, 2),
            "evaluation": (self.evaluation.to_dict()
                           if self.evaluation else None),
            "score": self.score,
            "error": self.error,
            "best_decision": self.best_decision,
            "became_best": self.became_best,
        }
        return d


@dataclass
class Timings:
    """Where a run's time went.

    worker_gpu_s   - ComfyUI execution time on the generation worker
                     (from ComfyUI's own timestamps; queue wait excluded)
    worker_wait_s  - time ImageForge's jobs waited in the worker's queue
    model_compute_s - llama.cpp server-side compute on the controller
                     (prompt processing + generation), None if unreported
    model_wall_s   - wall time of all model requests
    by_role        - model wall time per role (plan/evaluate/compare/refine)
    """
    total_s: float = 0.0
    worker_gpu_s: float = 0.0
    worker_wait_s: float = 0.0
    worker_jobs: int = 0
    model_compute_s: float | None = 0.0
    model_wall_s: float = 0.0
    model_requests: int = 0
    by_role: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        r = lambda v: None if v is None else round(v, 2)  # noqa: E731
        other = self.total_s - self.worker_gpu_s - self.worker_wait_s - \
            self.model_wall_s
        return {"total_s": r(self.total_s), "worker_gpu_s":
                r(self.worker_gpu_s), "worker_wait_s": r(self.worker_wait_s),
                "worker_jobs": self.worker_jobs,
                "model_compute_s": r(self.model_compute_s),
                "model_wall_s": r(self.model_wall_s),
                "model_requests": self.model_requests,
                "by_role": {k: r(v) for k, v in self.by_role.items()},
                "other_s": r(max(0.0, other))}


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "not reported"
    seconds = max(0.0, seconds)
    if seconds < 60:
        return f"{seconds:.1f} s"
    minutes, secs = divmod(int(round(seconds)), 60)
    if minutes < 60:
        return f"{minutes} min {secs:02d} s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes:02d} min"


def timing_summary(t: dict, names: dict | None = None) -> str:
    """One-line, human-readable breakdown used by the CLI and GUI."""
    names = names or {}
    worker = names.get("worker", "Worker")
    controller = names.get("controller", "Controller")
    model = t.get("model_compute_s")
    model_txt = format_duration(model) if model is not None else \
        f"{format_duration(t.get('model_wall_s'))} (wall time)"
    parts = [f"Total {format_duration(t.get('total_s'))}",
             f"{worker} GPU (ComfyUI) {format_duration(t.get('worker_gpu_s'))}"
             f" over {t.get('worker_jobs', 0)} job(s)",
             f"{controller} GPU (llama.cpp) {model_txt} over "
             f"{t.get('model_requests', 0)} request(s)"]
    if (t.get("worker_wait_s") or 0) >= 1:
        parts.append(f"queue wait {format_duration(t['worker_wait_s'])}")
    return " · ".join(parts)


@dataclass
class RunResult:
    run_id: str
    run_dir: str
    outcome: str
    stop_reason: str
    brief: str
    criteria: list[str]
    best_iteration: int | None
    best_score: float | None
    best_image: str | None
    best_prompt: str | None
    best_operation: str | None
    best_template: str | None
    candidates: list[Candidate] = field(default_factory=list)
    total_elapsed_s: float = 0.0
    timings: dict = field(default_factory=dict)

    @property
    def outcome_text(self) -> str:
        return OUTCOME_TEXT.get(self.outcome, self.outcome)

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "run_dir": self.run_dir,
            "outcome": self.outcome,
            "outcome_text": self.outcome_text,
            "stop_reason": self.stop_reason,
            "brief": self.brief,
            "criteria": self.criteria,
            "best_iteration": self.best_iteration,
            "best_score": self.best_score,
            "best_image": self.best_image,
            "best_prompt": self.best_prompt,
            "best_operation": self.best_operation,
            "best_template": self.best_template,
            "iterations": sum(1 for c in self.candidates if c.counted),
            "attempts": len(self.candidates),
            "total_elapsed_s": round(self.total_elapsed_s, 2),
            "timings": self.timings,
            "candidates": [c.to_dict() for c in self.candidates],
        }


# ----------------------------------------------------------- orchestrator

class Orchestrator:
    def __init__(self, config: dict, comfy: ComfyClient,
                 director: CreativeDirector,
                 registry: WorkflowRegistry, *,
                 on_event: Callable[[dict], None] | None = None,
                 cancel: threading.Event | None = None,
                 rng: random.Random | None = None):
        self.config = config
        self.comfy = comfy
        self.director = director
        self.registry = registry
        self.on_event = on_event
        self.cancel = cancel or threading.Event()
        self.rng = rng or random.Random()

        gen = config["generation"]
        self.base_negative = clean_prompt(gen.get("negative_prompt", ""))
        self.fixed_seed = gen.get("seed")
        self.seed_mode = gen.get("seed_mode", "unique")
        # Every template in a run uses the same size, so img2img always
        # repaints a source of exactly the size it was generated at.
        self.overrides = {k: gen[k] for k in ("steps", "cfg")
                          if gen.get(k) is not None}
        self.overrides["width"], self.overrides["height"] = \
            resolve_size(gen)
        self.img2img_denoise = float(gen["img2img_denoise"])
        self.denoise_min = float(gen["denoise_min"])
        self.denoise_max = float(gen["denoise_max"])
        loop = config["loop"]
        self.max_iterations = int(loop["max_iterations"])
        self.accept_score = float(loop["accept_score"])
        self.max_failures = int(loop["max_consecutive_failures"])
        self.max_duplicates = int(loop.get("max_duplicate_retries", 2))
        self.sim_threshold = float(loop["prompt_similarity_threshold"])
        self.pairwise = bool(loop["pairwise_compare"])
        self.compare_margin = float(loop["compare_margin"])
        self.min_improvement = float(loop["min_improvement"])
        self.scoring = config["scoring"]
        self.output_root = Path(config["output_dir"])
        self.upload_subfolder = config["comfy"].get("upload_subfolder", "")
        self.output_prefix = config["comfy"].get("output_prefix",
                                                 "imageforge")
        self.free_memory_after_job = bool(
            config["comfy"].get("free_memory_after_job", False))

        # per-run state
        self.run_id = ""
        self.run_dir = Path()
        self.brief = ""
        self.criteria: list[str] = []
        self.candidates: list[Candidate] = []
        self.best: Candidate | None = None
        self.phase = "idle"
        self.object_info: dict = {}
        self._signatures: set[str] = set()
        self._used_seeds: set[int] = set()
        self._plan_prompts: tuple[str, str] = ("", "")
        self._uploads: dict[str, str] = {}
        self._repeat_streak = 0
        self._log_handler: logging.Handler | None = None
        self._t_start = 0.0
        self.interpretation = ""
        self.timings = Timings()
        self._llm_seq = 0

    # ================================================================ run

    def run(self, brief: str, *, criteria: list[str] | None = None,
            initial_prompt: str | None = None,
            start_image: str | Path | None = None) -> RunResult:
        """Execute a complete run. Never raises for runtime failures.

        ``start_image`` makes a user-supplied image the baseline candidate
        (attempt 0): it is evaluated first and can only be replaced by a
        generated image that is judged better.
        """
        self._t_start = time.monotonic()
        self._start_run_dir(brief)
        outcome, reason = ERROR, "not started"
        try:
            self._emit("run_started", brief=self.brief,
                       max_iterations=self.max_iterations)
            self._preflight()
            start = self._prepare_start_image(start_image) \
                if start_image else None
            action = self._initial_action(criteria, initial_prompt, start)
            outcome, reason = self._loop(action, start)
        except _Stop as stop:
            outcome, reason = stop.outcome, stop.reason
        except Exception as exc:  # noqa: BLE001 - a run must never crash
            log.exception("unexpected error")
            outcome, reason = ERROR, f"{type(exc).__name__}: {exc}"
        return self._finish(outcome, reason)

    # ------------------------------------------------------------- setup

    def _start_run_dir(self, brief: str) -> None:
        self.run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.run_dir = self.output_root / self.run_id
        n = 1
        while self.run_dir.exists():
            n += 1
            self.run_dir = self.output_root / f"{self.run_id}-{n}"
        self.run_id = self.run_dir.name
        self.run_dir.mkdir(parents=True)
        self.brief = brief.strip()
        (self.run_dir / "brief.txt").write_text(self.brief + "\n",
                                                encoding="utf-8")
        snapshot = {k: v for k, v in self.config.items()
                    if not k.startswith("_")}
        _write_json(self.run_dir / "config.snapshot.json", snapshot)
        self._log_handler = logging.FileHandler(self.run_dir / "run.log",
                                                encoding="utf-8")
        self._log_handler.setFormatter(logging.Formatter(
            "%(asctime)s %(name)s %(levelname)s: %(message)s"))
        self._log_handler.setLevel(logging.DEBUG)
        logging.getLogger("imageforge").addHandler(self._log_handler)
        log.info("run %s started in %s", self.run_id, self.run_dir)

    def _preflight(self) -> None:
        self._phase("checking services")
        try:
            stats = self.comfy.health()
            self.object_info = self.comfy.object_info()
        except ComfyError as exc:
            raise _Stop(WORKER_UNAVAILABLE, str(exc)) from exc
        try:
            model = self.director.llama.health()
        except LlamaError as exc:
            raise _Stop(MODEL_UNAVAILABLE, str(exc)) from exc
        if model.get("vision") is False:
            raise _Stop(MODEL_UNAVAILABLE,
                        f"model {model['model']} has no image input")
        for path, err in self.registry.load_errors.items():
            self._emit("warning", message=f"Workflow {path} not loaded: "
                                          f"{err}")
        for name, problems in self.registry.validate(
                self.object_info).items():
            self._emit("warning", message=f"Workflow {name} unavailable on "
                                          f"the worker: {'; '.join(problems)}")
        if self.registry.select("txt2img") is None:
            raise _Stop(INVALID_WORKFLOW, "no valid text-to-image workflow "
                        "template is available on the worker")
        devices = stats.get("devices") or [{}]
        self._emit("services_ok",
                   comfyui=stats.get("system", {}).get("comfyui_version"),
                   gpu=devices[0].get("name"),
                   vram_free=devices[0].get("vram_free"),
                   model=model["model"], n_ctx=model.get("n_ctx"),
                   workflows={op: self.registry.select(op).name
                              for op in self.operations()})

    def _initial_action(self, criteria: list[str] | None,
                        initial_prompt: str | None,
                        start: Candidate | None = None) -> Action:
        self._phase("planning")
        self._check_cancel()
        user_criteria = [c.strip() for c in (criteria or []) if c.strip()]
        t0 = time.monotonic()
        try:
            image = Path(start.image_path).read_bytes() if start else None
            plan = self._llm("plan", self.director.plan, self.brief,
                             user_criteria or None, image=image)
            self.criteria = plan.criteria
            self.interpretation = plan.interpretation
            positive, negative = plan.positive_prompt, plan.negative_prompt
            source = "model"
        except CreativeError as exc:
            log.warning("planning failed, using fallback prompt: %s", exc)
            self._emit("warning", message=f"Planning failed ({exc}); using "
                                          "the brief as the prompt.")
            self.criteria = user_criteria or [
                "The image clearly depicts what the brief describes"]
            positive, negative, source = clean_prompt(self.brief), "", \
                "fallback"
        if initial_prompt:
            positive, source = clean_prompt(initial_prompt), "user"
        self._emit("plan_ready", criteria=self.criteria,
                   interpretation=self.interpretation, prompt=positive,
                   prompt_source=source,
                   elapsed_s=round(time.monotonic() - t0, 2))
        _write_json(self.run_dir / "plan.json", {
            "interpretation": self.interpretation, "criteria": self.criteria,
            "positive_prompt": positive, "negative_prompt": negative,
            "prompt_source": source})
        self._plan_prompts = (positive, self._merge_negative(negative))
        if start is not None:
            # Used only if the starting image cannot be evaluated/refined.
            return Action("img2img", positive, self._merge_negative(negative),
                          self._seed_for("initial"),
                          denoise=self.img2img_denoise,
                          image_inputs={"source_image": "candidate:0"},
                          reason="repaint the starting image with the "
                                 "planned prompt")
        return Action("txt2img", positive, self._merge_negative(negative),
                      self._seed_for("initial"), reason="initial generation")

    # ------------------------------------------------------ start image

    def _prepare_start_image(self, path: str | Path) -> Candidate:
        """Fit the user's image to the nearest preset size as attempt 0."""
        self._phase("preparing starting image")
        try:
            from PIL import Image, ImageOps
        except ImportError as exc:
            raise _Stop(INVALID_INPUT, "Pillow is required to use a starting "
                        "image (Ubuntu: sudo apt install python3-pil)"
                        ) from exc
        try:
            with Image.open(path) as im:
                im = ImageOps.exif_transpose(im)
                im.load()
        except (OSError, ValueError) as exc:
            raise _Stop(INVALID_INPUT, f"cannot read starting image {path}: "
                        f"{exc}") from exc
        src_w, src_h = im.size
        gen = self.config["generation"]
        if gen.get("width") and gen.get("height"):
            target = (int(gen["width"]), int(gen["height"]))
            aspect = orientation = "custom"
        else:
            aspect, orientation, target = nearest_preset(
                src_w, src_h, gen.get("quality", "fast"))
        self.overrides["width"], self.overrides["height"] = target
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, "white")
            bg.paste(im, mask=im.split()[-1])
            im = bg
        else:
            im = im.convert("RGB")
        fitted = ImageOps.fit(im, target, method=Image.Resampling.LANCZOS)
        out = self.run_dir / "input.png"
        fitted.save(out, "PNG")
        from .sizes import crop_fraction
        crop = crop_fraction(src_w, src_h, *target)
        cand = Candidate(iteration=0, slot=0, counted=False,
                         action=Action("input", "", "", None,
                                       reason="starting image supplied by "
                                              "the user"),
                         image_path=str(out))
        try:
            cand.pixel_hash = pixel_hash(out.read_bytes())
        except ImageDataError:
            pass
        self._emit("start_image", iteration=0, image=str(out),
                   original=str(path), original_size=[src_w, src_h],
                   size=list(target), aspect=aspect, orientation=orientation,
                   crop_fraction=round(crop, 3))
        return cand

    def _baseline(self, cand: Candidate,
                  fallback: Action) -> Action | tuple[str, str]:
        """Evaluate the starting image and choose the first generation."""
        self.candidates.append(cand)
        if not self._evaluate(cand):
            self._save_candidate(cand)
            self._set_best(cand, "starting image (not evaluated)")
            return fallback
        self._set_best(cand, "starting image (baseline)")
        self._save_candidate(cand)
        if self._best_accepted():
            return ACCEPTED, (f"the starting image already meets all "
                              f"criteria with score "
                              f"{cand.evaluation.overall:.1f}")
        return self._next_action(cand, remaining=self.max_iterations)

    def _fallback_action(self, reason: str) -> Action:
        """Next action when refinement is unavailable."""
        best = self.best
        if best.action.operation == "input":
            positive, negative = self._plan_prompts
            return Action("img2img", positive, negative, self._new_seed(),
                          denoise=self.img2img_denoise,
                          image_inputs={"source_image":
                                        f"candidate:{best.iteration}"},
                          reason=reason)
        return self._retry_action(best.action, reason, force_new_seed=True)

    def operations(self) -> list[str]:
        """Operations both orchestrated and backed by a valid template."""
        caps = self.registry.capabilities()
        return [op for op in ORCHESTRATED_OPERATIONS if op in caps]

    # -------------------------------------------------------------- loop

    def _loop(self, action: Action,
              start: Candidate | None = None) -> tuple[str, str]:
        if start is not None:
            nxt = self._baseline(start, action)
            if isinstance(nxt, tuple):
                return nxt
            action = nxt
        failures = duplicates = 0
        attempt = used = 0
        while used < self.max_iterations:
            self._check_cancel()
            attempt += 1
            slot = used + 1
            action = self._ensure_unique(action)
            cand = Candidate(iteration=attempt, action=action, slot=slot)
            self.candidates.append(cand)
            self._emit("iteration_started", iteration=attempt, slot=slot,
                       max_iterations=self.max_iterations,
                       action=asdict(action))

            if not self._generate(cand):
                used += 1
                failures += 1
                self._save_candidate(cand)
                if failures >= self.max_failures:
                    return TOO_MANY_FAILURES, (
                        f"{failures} consecutive failures; last: "
                        f"{cand.error}")
                action = self._retry_action(action, "retry after failure")
                continue

            dup = self._find_duplicate(cand)
            if dup is not None:
                # Identical pixels to an earlier image (typically a cached
                # result): not an independent candidate, so it is neither
                # evaluated nor counted. Bounded separately.
                cand.counted = False
                cand.duplicate_of = dup.iteration
                duplicates += 1
                self._save_candidate(cand)
                self._emit("duplicate_image", iteration=attempt,
                           duplicate_of=dup.iteration, seed=action.seed,
                           sampler_cached=cand.sampler_cached)
                if duplicates > self.max_duplicates:
                    return DUPLICATE_OUTPUTS, (
                        f"{duplicates} generations duplicated earlier images")
                action = self._retry_action(
                    action, f"duplicate of attempt {dup.iteration} - new seed",
                    force_new_seed=True)
                continue

            used += 1
            if not self._evaluate(cand):
                failures += 1
                self._save_candidate(cand)
                if self.best is None:
                    self._set_best(cand, "first image (not evaluated)")
                if failures >= self.max_failures:
                    return TOO_MANY_FAILURES, (
                        f"{failures} consecutive failures; last: "
                        f"{cand.error}")
                action = self._retry_action(action, "retry after failed "
                                                    "evaluation",
                                            force_new_seed=True)
                continue
            failures = 0

            self._update_best(cand)
            self._save_candidate(cand)
            if self._best_accepted():
                ev = self.best.evaluation
                return ACCEPTED, (f"iteration {self.best.slot} met all "
                                  f"criteria with score {ev.overall:.1f}")
            if used >= self.max_iterations:
                break
            nxt = self._next_action(cand, remaining=self.max_iterations - used)
            if isinstance(nxt, tuple):
                return nxt
            action = nxt
        return ITERATION_LIMIT, (f"{self.max_iterations} iterations used")

    def _find_duplicate(self, cand: Candidate) -> Candidate | None:
        try:
            cand.pixel_hash = pixel_hash(Path(cand.image_path).read_bytes())
        except (ImageDataError, OSError) as exc:
            log.warning("cannot hash image %s: %s", cand.image_path, exc)
            return None
        for other in self.candidates:
            if other is not cand and other.pixel_hash == cand.pixel_hash:
                return other
        return None

    # -------------------------------------------------------- generation

    def _generate(self, cand: Candidate) -> bool:
        a = cand.action
        self._phase("generating")
        tpl = self.registry.select(a.operation)
        try:
            if tpl is None:
                raise WorkflowError(f"no {a.operation} workflow available")
            a.template = tpl.name
            values = dict(self.overrides)
            values.update(a.extra)
            values.update(positive_prompt=a.positive,
                          negative_prompt=a.negative, seed=a.seed,
                          filename_prefix=f"{self.output_prefix}/"
                                          f"{self.run_id}_it{cand.iteration:02d}")
            if a.denoise is not None:
                values["denoise"] = a.denoise
            values = {k: v for k, v in values.items()
                      if k in tpl.parameters}
            for param, ref in a.image_inputs.items():
                if param not in tpl.parameters:
                    raise WorkflowError(f"{tpl.name} has no {param} input")
                values[param] = self._upload_image(ref)
            api = tpl.build(values)
            problems = validate_api(api, self.object_info,
                                    skip_values=tpl.runtime_skip())
            if problems:
                raise WorkflowError("; ".join(problems))
            seed_node, seed_input = tpl.parameters["seed"]["targets"][0]
            cand.seed_submitted = api[seed_node]["inputs"][seed_input]
            if cand.seed_submitted != a.seed:
                raise WorkflowError(f"seed substitution failed: "
                                    f"{cand.seed_submitted} != {a.seed}")
            _write_json(self.run_dir / f"iter{cand.iteration:02d}"
                        ".workflow.json", api)
            self._emit("generation_started", iteration=cand.iteration,
                       workflow=tpl.name, operation=a.operation, seed=a.seed,
                       denoise=a.denoise, prompt=a.positive,
                       negative=a.negative,
                       params={k: v for k, v in values.items()
                               if k not in ("positive_prompt",
                                            "negative_prompt")})
            try:
                res = self.comfy.run(
                    api, cancel=self.cancel,
                    on_status=lambda s: self._emit("worker_status", state=s,
                                                   iteration=cand.iteration))
            finally:
                self._free_worker_memory()
        except ComfyCancelled as exc:
            raise _Stop(CANCELLED, "cancelled during generation") from exc
        except (ComfyError, WorkflowError) as exc:
            cand.error = f"generation failed: {exc}"
            log.error("iteration %d %s", cand.iteration, cand.error)
            self._emit("generation_failed", iteration=cand.iteration,
                       error=str(exc))
            return False
        path = self.run_dir / f"iter{cand.iteration:02d}.png"
        path.write_bytes(res.image_bytes)
        cand.image_path = str(path)
        self._signatures.add(a.signature(self.overrides))
        embedded = embedded_input(res.image_bytes, seed_node, seed_input)
        cand.seed_confirmed = None if embedded is None \
            else embedded == a.seed
        if cand.seed_confirmed is False:
            log.warning("image seed %s differs from submitted %s", embedded,
                        a.seed)
        cand.sampler_cached = seed_node in res.cached_nodes
        cand.prompt_id = res.prompt_id
        cand.gen_elapsed_s = res.elapsed_s
        cand.worker_exec_s = res.worker_exec_s
        self.timings.worker_jobs += 1
        self.timings.worker_gpu_s += res.worker_exec_s \
            if res.worker_exec_s is not None else res.elapsed_s
        self.timings.worker_wait_s += res.queue_wait_s or 0.0
        self._emit("generation_finished", iteration=cand.iteration,
                   image=str(path), elapsed_s=round(res.elapsed_s, 2),
                   worker_exec_s=res.worker_exec_s, seed=a.seed,
                   seed_confirmed=cand.seed_confirmed,
                   sampler_cached=cand.sampler_cached)
        return True

    def _free_worker_memory(self) -> None:
        """Unload ComfyUI's models after a job if configured (best effort)."""
        if not self.free_memory_after_job:
            return
        try:
            self.comfy.free_memory()
            log.info("asked ComfyUI to unload its models")
        except ComfyError as exc:
            log.warning("could not free ComfyUI memory: %s", exc)

    def _upload_image(self, ref: str) -> str:
        """Upload a referenced image once per run; return its worker name."""
        if ref in self._uploads:
            return self._uploads[ref]
        kind, _, value = ref.partition(":")
        if kind == "candidate":
            it = int(value)
            src = next((c for c in self.candidates
                        if c.iteration == it and c.image_path), None)
            if src is None:
                raise WorkflowError(f"source iteration {it} has no image")
            path, name = Path(src.image_path), f"{self.run_id}_it{it:02d}.png"
        elif kind == "file":
            path = Path(value)
            name = f"{self.run_id}_{path.name}"
        else:
            raise WorkflowError(f"invalid image reference {ref!r}")
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise WorkflowError(f"cannot read {path}: {exc}") from exc
        self._uploads[ref] = self.comfy.upload_image(
            data, name, subfolder=self.upload_subfolder)
        self._emit("image_uploaded", ref=ref, name=self._uploads[ref])
        return self._uploads[ref]

    # -------------------------------------------------------- evaluation

    def _evaluate(self, cand: Candidate) -> bool:
        self._phase("evaluating")
        self._check_cancel()
        t0 = time.monotonic()
        try:
            ev = self._llm("evaluate", self.director.evaluate,
                           Path(cand.image_path).read_bytes(),
                           self.brief, self.criteria,
                           cand.action.positive or
                           "(none: this image was supplied by the user)",
                           iteration=cand.iteration)
        except CreativeError as exc:
            cand.eval_elapsed_s = time.monotonic() - t0
            cand.error = f"evaluation failed: {exc}"
            log.error("iteration %d %s", cand.iteration, cand.error)
            self._emit("evaluation_failed", iteration=cand.iteration,
                       error=str(exc))
            return False
        cand.eval_elapsed_s = time.monotonic() - t0
        s = self.scoring
        score_evaluation(ev, weights=s["weights"],
                         major_penalty=float(s["major_defect_penalty"]),
                         critical_penalty=float(s["critical_defect_penalty"]),
                         unmet_penalty=float(s["unmet_criterion_penalty"]))
        cand.evaluation = ev
        self._emit("evaluation_finished", iteration=cand.iteration,
                   evaluation=ev.to_dict(),
                   elapsed_s=round(cand.eval_elapsed_s, 2))
        return True

    # ------------------------------------------------------------- best

    def _update_best(self, cand: Candidate) -> None:
        best = self.best
        if best is None or best.evaluation is None:
            self._set_best(cand, "first evaluated candidate")
            return
        self._phase("comparing")
        better, reason = self._is_better(cand, best)
        cand.best_decision = reason
        if better:
            self._set_best(cand, reason)
        else:
            self._emit("best_retained", iteration=cand.iteration,
                       best_iteration=best.iteration, reason=reason)

    def _is_better(self, new: Candidate, best: Candidate) -> tuple[bool, str]:
        """Deterministic replacement rule. Newer is never better by default."""
        diff = new.score - best.score
        prefix = f"score {new.score:.1f} vs best {best.score:.1f}"
        if diff >= self.compare_margin:
            return True, f"{prefix}: clearly better"
        if diff <= -self.compare_margin:
            return False, f"{prefix}: clearly worse"
        if self.pairwise:
            t0 = time.monotonic()
            try:
                cmp = self._llm(
                    "compare", self.director.compare,
                    Path(best.image_path).read_bytes(),
                    Path(new.image_path).read_bytes(),
                    self.brief, self.criteria, iteration=new.iteration)
                new.compare_elapsed_s = time.monotonic() - t0
                self._emit("comparison", iteration=new.iteration,
                           best_iteration=best.iteration,
                           new_is_better=cmp.new_is_better,
                           confidence=cmp.confidence, reason=cmp.reason,
                           elapsed_s=round(new.compare_elapsed_s, 2))
                if cmp.new_is_better is True and \
                        (cmp.confidence != "low" or diff >= 0):
                    return True, (f"{prefix}; side-by-side preferred new "
                                  f"({cmp.confidence}): {cmp.reason}")
                if cmp.new_is_better is False:
                    return False, (f"{prefix}; side-by-side preferred best "
                                   f"({cmp.confidence}): {cmp.reason}")
                tag = "equal" if cmp.new_is_better is None \
                    else "low-confidence preference"
                prefix += f"; side-by-side {tag}"
            except CreativeError as exc:
                new.compare_elapsed_s = time.monotonic() - t0
                log.warning("pairwise comparison failed: %s", exc)
                prefix += "; side-by-side comparison failed"
        if diff >= self.min_improvement:
            return True, f"{prefix}: improved by {diff:.1f}"
        return False, f"{prefix}: not a meaningful improvement"

    def _set_best(self, cand: Candidate, reason: str) -> None:
        self.best = cand
        cand.became_best = True
        cand.best_decision = reason
        _link_or_copy(Path(cand.image_path), self.run_dir / "best.png")
        self._emit("best_updated", iteration=cand.iteration,
                   image=cand.image_path, score=cand.score, reason=reason)

    def _best_accepted(self) -> bool:
        ev = self.best.evaluation if self.best else None
        return bool(ev and ev.verdict == "accept" and not ev.unmet
                    and not ev.serious_defects()
                    and ev.overall >= self.accept_score)

    # ------------------------------------------------------- refinement

    def _next_action(self, latest: Candidate,
                     remaining: int) -> Action | tuple[str, str]:
        self._phase("refining")
        self._check_cancel()
        best = self.best
        operations = [op for op in self.operations()
                      if op == "txt2img" or best.image_path]
        latest_note = ""
        if latest is not best and latest.evaluation is not None:
            latest_note = (f"{latest.action.operation}, prompt "
                           f"'{latest.action.positive[:200]}', "
                           f"{latest.evaluation.brief_summary(300)}. It was "
                           f"NOT better than the best image "
                           f"({latest.best_decision[:150]}).")
        tried = [c.action.positive for c in self.candidates
                 if c.action.positive]

        avoid = ""
        ref = None
        for attempt in (1, 2):
            t0 = time.monotonic()
            try:
                ref = self._llm(
                    "refine", self.director.refine,
                    self.brief, self.criteria,
                    best_prompt=best.action.positive or
                    "(none: the best image is the user's starting image)",
                    best_operation=best.action.operation,
                    best_eval=best.evaluation, latest_note=latest_note,
                    tried_prompts=tried, remaining=remaining,
                    operations=operations, avoid_note=avoid,
                    iteration=latest.iteration)
            except CreativeError as exc:
                log.warning("refinement failed: %s", exc)
                self._emit("warning", message=f"Refinement failed ({exc}); "
                                              "varying the seed instead.")
                return self._fallback_action(
                    "refinement unavailable - seed variation of best")
            self._emit("refinement", decision=ref.decision,
                       rationale=ref.rationale, prompt=ref.positive_prompt,
                       denoise=ref.denoise,
                       expected_improvement=ref.expected_improvement,
                       elapsed_s=round(time.monotonic() - t0, 2),
                       attempt=attempt)
            if ref.decision == "stop":
                return NO_IMPROVEMENT, ref.rationale or \
                    "model judged further refinement not worthwhile"
            if not self._is_repetitive(ref.decision, ref.positive_prompt,
                                       best.iteration):
                self._repeat_streak = 0
                break
            avoid = ("Your last proposal repeated a prompt already tried. "
                     "Make a substantively different change.")
            log.info("refined prompt repeats an earlier attempt; asking "
                     "again")
        else:
            self._repeat_streak += 1
            if self._repeat_streak >= 2:
                return STALLED, "refined prompts repeatedly duplicated " \
                                "earlier attempts"
            self._emit("warning", message="Refined prompt is still similar "
                                          "to an earlier attempt; continuing "
                                          "with a new seed.")

        negative = self._merge_negative(ref.negative_prompt)
        if ref.decision == "img2img":
            denoise = ref.denoise if ref.denoise is not None \
                else self.img2img_denoise
            denoise = round(min(self.denoise_max,
                                max(self.denoise_min, denoise)), 2)
            return Action("img2img", ref.positive_prompt, negative,
                          self._seed_for("refine"), denoise=denoise,
                          image_inputs={"source_image":
                                        f"candidate:{best.iteration}"},
                          reason=ref.rationale)
        return Action("txt2img", ref.positive_prompt, negative,
                      self._seed_for("refine"), reason=ref.rationale)

    def _is_repetitive(self, operation: str, prompt: str,
                       source: int | None) -> bool:
        for c in self.candidates:
            a = c.action
            if a.operation != operation:
                continue
            if operation != "txt2img" and a.source_iteration != source:
                continue
            if prompt_similarity(a.positive, prompt) >= self.sim_threshold:
                return True
        return False

    def _retry_action(self, action: Action, reason: str, *,
                      force_new_seed: bool = False) -> Action:
        """Same request again. A failed generation produced nothing, so a
        fixed seed may be kept; otherwise the seed policy applies."""
        seed = self._new_seed() if force_new_seed \
            else self._seed_for("retry", action)
        return Action(action.operation, action.positive, action.negative,
                      seed, action.denoise, dict(action.image_inputs),
                      dict(action.extra), reason)

    def _ensure_unique(self, action: Action) -> Action:
        """Never repeat parameters that already produced an image."""
        while action.signature(self.overrides) in self._signatures:
            old = action.seed
            action.seed = self._new_seed()
            log.info("identical parameters already generated; seed %s -> %s",
                     old, action.seed)
            self._emit("seed_changed", old_seed=old, new_seed=action.seed,
                       reason="identical parameters already generated")
        self._used_seeds.add(action.seed)
        return action

    # ------------------------------------------------------------ seeds

    def _seed_for(self, purpose: str, action: Action | None = None) -> int:
        """Seed policy. Seeds are always explicit integers in the workflow.

        unique     - a seed not yet used in this run for every candidate
                     (generation.seed, if set, seeds the first one)
        fixed      - generation.seed for every candidate
        reuse_best - refinements reuse the best candidate's seed
        """
        if self.seed_mode == "fixed":
            return int(self.fixed_seed)
        if purpose == "initial":
            if self.fixed_seed is not None:
                return int(self.fixed_seed)
            return self._new_seed()
        if purpose == "refine" and self.seed_mode == "reuse_best" and \
                self.best is not None and self.best.action.seed is not None:
            return self.best.action.seed
        if purpose == "retry" and action is not None and \
                self.seed_mode != "unique":
            return action.seed
        return self._new_seed()

    def _new_seed(self) -> int:
        """A valid seed not used before in this run."""
        while True:
            seed = self.rng.randint(0, SEED_MAX)
            if seed not in self._used_seeds:
                return seed

    # ---------------------------------------------------------- helpers

    def _merge_negative(self, extra: str) -> str:
        terms: list[str] = []
        seen = set()
        for part in (self.base_negative + "," + (extra or "")).split(","):
            t = part.strip()
            if t and t.lower() not in seen:
                seen.add(t.lower())
                terms.append(t)
        return clean_prompt(", ".join(terms))

    def _llm(self, role: str, fn, *args, iteration: int | None = None,
             **kwargs):
        """Call a model role: live streaming, cancellation, time accounting
        and a saved reasoning transcript."""
        llama = self.director.llama
        before = getattr(llama, "total_compute_s", None)
        transcript = getattr(llama, "transcript", None)
        n_before = len(transcript) if transcript is not None else 0
        self._llm_seq += 1
        seq = self._llm_seq
        stream = _StreamRelay(self, role, iteration)
        if hasattr(llama, "on_delta"):
            llama.on_delta = stream.delta
            llama.cancel_event = self.cancel
        self._emit_transient("model_started", role=role, iteration=iteration,
                             seq=seq)
        t0 = time.monotonic()
        try:
            return fn(*args, **kwargs)
        except LlamaCancelled as exc:
            raise _Stop(CANCELLED, f"cancelled during {role}") from exc
        finally:
            stream.flush()
            if hasattr(llama, "on_delta"):
                llama.on_delta = None
            entries = transcript[n_before:] if transcript is not None else []
            self._save_reasoning(seq, role, iteration, entries)
            self._emit_transient(
                "model_finished", role=role, iteration=iteration, seq=seq,
                tokens=stream.tokens,
                elapsed_s=round(time.monotonic() - t0, 2))
            wall = time.monotonic() - t0
            t = self.timings
            t.model_requests += 1
            t.model_wall_s += wall
            t.by_role[role] = t.by_role.get(role, 0.0) + wall
            after = getattr(llama, "total_compute_s", None)
            if before is None or after is None or t.model_compute_s is None:
                t.model_compute_s = None
            else:
                t.model_compute_s += after - before

    def _save_reasoning(self, seq: int, role: str, iteration: int | None,
                        entries: list[dict]) -> None:
        """Keep each request's reasoning for later audit (a few KB)."""
        if not entries or not self.run_dir:
            return
        name = f"{seq:02d}-{role}"
        if iteration is not None:
            name += f"-attempt{iteration:02d}"
        parts = []
        for i, e in enumerate(entries, 1):
            head = (f"=== {role} request {i}/{len(entries)}: finish "
                    f"{e.get('finish_reason')}, {e.get('tokens')} tokens, "
                    f"wall {e.get('wall_s')}s, compute {e.get('compute_s')}s")
            parts.append(f"{head}\n\n--- reasoning ---\n"
                         f"{e.get('reasoning') or '(none)'}\n\n"
                         f"--- answer ---\n{e.get('content') or ''}\n")
        try:
            folder = self.run_dir / "reasoning"
            folder.mkdir(exist_ok=True)
            (folder / f"{name}.txt").write_text("\n".join(parts),
                                                 encoding="utf-8")
        except OSError as exc:
            log.warning("cannot save reasoning: %s", exc)

    def _emit_transient(self, kind: str, **data) -> None:
        """Live-only event for the interface: not logged or persisted."""
        if self.on_event:
            try:
                self.on_event({"type": kind, "run_id": self.run_id, **data})
            except Exception:  # noqa: BLE001
                log.exception("event handler failed")

    def _check_cancel(self) -> None:
        if self.cancel.is_set():
            raise _Stop(CANCELLED, "cancelled by user")

    def _phase(self, phase: str) -> None:
        self.phase = phase
        self._emit("phase", phase=phase)

    def _emit(self, kind: str, **data) -> None:
        event = {"type": kind, "time": datetime.now().isoformat(
            timespec="seconds"), "run_id": self.run_id, **data}
        try:
            with open(self.run_dir / "events.jsonl", "a",
                      encoding="utf-8") as fh:
                fh.write(json.dumps(event, default=str) + "\n")
        except OSError as exc:
            log.warning("cannot write event log: %s", exc)
        if kind not in ("phase", "worker_status"):
            log.info("%s %s", kind, {k: v for k, v in data.items()
                                     if k not in ("evaluation",)})
        self._save_state()
        if self.on_event:
            try:
                self.on_event(event)
            except Exception:  # noqa: BLE001 - UI problems never stop a run
                log.exception("event handler failed")

    def _save_candidate(self, cand: Candidate) -> None:
        _write_json(self.run_dir / f"iter{cand.iteration:02d}.json",
                    cand.to_dict())
        self._save_state()

    def _save_state(self, outcome: str | None = None,
                    reason: str = "") -> None:
        if not self.run_dir or not self.run_dir.exists():
            return
        _write_json(self.run_dir / "state.json", {
            "run_id": self.run_id, "phase": self.phase,
            "brief": self.brief, "interpretation": self.interpretation,
            "criteria": self.criteria,
            "max_iterations": self.max_iterations,
            "iteration": len(self.candidates),
            "best_iteration": self.best.iteration if self.best else None,
            "best_score": self.best.score if self.best else None,
            "outcome": outcome, "stop_reason": reason,
            "timings": self._timings_now(),
            "candidates": [c.to_dict() for c in self.candidates],
        })

    def _timings_now(self) -> dict:
        if self._t_start:
            self.timings.total_s = time.monotonic() - self._t_start
        return self.timings.to_dict()

    def _finish(self, outcome: str, reason: str) -> RunResult:
        self.phase = "finished"
        best = self.best
        result = RunResult(
            run_id=self.run_id, run_dir=str(self.run_dir), outcome=outcome,
            stop_reason=reason, brief=self.brief, criteria=self.criteria,
            best_iteration=best.iteration if best else None,
            best_score=best.score if best else None,
            best_image=str(self.run_dir / "best.png") if best else None,
            best_prompt=best.action.positive if best else None,
            best_operation=best.action.operation if best else None,
            best_template=best.action.template if best else None,
            candidates=list(self.candidates),
            total_elapsed_s=time.monotonic() - self._t_start)
        self.timings.total_s = result.total_elapsed_s
        result.timings = self.timings.to_dict()
        try:
            _write_json(self.run_dir / "result.json", result.to_dict())
            self._save_state(outcome, reason)
        except OSError as exc:
            log.error("cannot write result: %s", exc)
        log.info("run finished: %s (%s)", outcome, reason)
        self._housekeeping()
        self._emit("run_finished", outcome=outcome,
                   outcome_text=result.outcome_text, reason=reason,
                   best_iteration=result.best_iteration,
                   best_score=result.best_score,
                   best_image=result.best_image,
                   total_elapsed_s=round(result.total_elapsed_s, 2),
                   timings=result.timings)
        if self._log_handler:
            logging.getLogger("imageforge").removeHandler(self._log_handler)
            self._log_handler.close()
            self._log_handler = None
        return result


    def _housekeeping(self) -> None:
        """Automatic pruning of older runs; never fails the current run."""
        try:
            res = auto_prune(self.config, exclude={self.run_id})
        except Exception as exc:  # noqa: BLE001
            log.warning("automatic cleanup failed: %s", exc)
            self._emit("warning", message=f"Automatic cleanup failed: {exc}")
            return
        if res is None:
            return
        if res.files or res.errors:
            self._emit("cleanup", runs=res.runs, files=res.files,
                       bytes=res.bytes, freed=human_bytes(res.bytes),
                       errors=res.errors[:5])


class _StreamRelay:
    """Batches streamed model text into ~5 interface updates per second."""

    INTERVAL = 0.2

    def __init__(self, orch: "Orchestrator", role: str,
                 iteration: int | None):
        self.orch, self.role, self.iteration = orch, role, iteration
        self.reasoning: list[str] = []
        self.content: list[str] = []
        self.tokens = 0
        self.t0 = time.monotonic()
        self.last = self.t0

    def delta(self, reasoning: str, content: str) -> None:
        self.tokens += 1
        self.reasoning.append(reasoning)
        self.content.append(content)
        now = time.monotonic()
        if now - self.last >= self.INTERVAL:
            self.flush(now)

    def flush(self, now: float | None = None) -> None:
        now = now or time.monotonic()
        if not (self.reasoning or self.content):
            return
        elapsed = now - self.t0
        self.orch._emit_transient(
            "model_stream", role=self.role, iteration=self.iteration,
            reasoning="".join(self.reasoning), content="".join(self.content),
            tokens=self.tokens, elapsed_s=round(elapsed, 1),
            tokens_per_s=round(self.tokens / elapsed, 1) if elapsed else 0)
        self.reasoning, self.content = [], []
        self.last = now


def _link_or_copy(src: Path, dst: Path) -> None:
    """best.png as a hard link to the iteration image (no second copy)."""
    tmp = dst.with_name(dst.name + ".tmp")
    tmp.unlink(missing_ok=True)
    try:
        os.link(src, tmp)
    except OSError:
        shutil.copyfile(src, tmp)
    tmp.replace(dst)


def _write_json(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)
