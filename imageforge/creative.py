"""Creative decisions delegated to the local multimodal model.

Four narrowly scoped, stateless requests:

* ``plan``     - interpret the brief, set acceptance criteria, write prompts
* ``evaluate`` - structured visual assessment of one image
* ``compare``  - pairwise judgement: is the new candidate better than the best
* ``refine``   - choose the next action (txt2img / img2img / stop) and prompts

Every request carries only what that decision needs (brief, criteria, the
relevant prompt and a short summary), never an accumulated conversation.
Every reply is schema-constrained, then validated and normalised here so the
orchestrator only ever sees well-formed data. Numeric scoring and all
accept/replace decisions are computed deterministically in Python.
"""

from __future__ import annotations

import logging
import random
import re
from dataclasses import dataclass, field

from .llama_client import LlamaClient, LlamaError

log = logging.getLogger("imageforge.creative")

MAX_BRIEF_CHARS = 3000
MAX_PROMPT_CHARS = 900
MAX_CRITERIA = 6
SEVERITIES = ("minor", "major", "critical")
SCORE_KEYS = ("brief_adherence", "composition", "consistency",
              "image_quality")


class CreativeError(RuntimeError):
    """Raised when the model's answer is missing or unusable."""


# --------------------------------------------------------------- data types

@dataclass
class Plan:
    interpretation: str
    criteria: list[str]
    positive_prompt: str
    negative_prompt: str


@dataclass
class Evaluation:
    description: str
    criteria: list[dict]          # [{"criterion", "met", "note"}]
    scores: dict[str, int]
    defects: list[dict]           # [{"description", "severity"}]
    verdict: str                  # "accept" | "refine"
    summary: str
    overall: float = 0.0          # computed by score_evaluation()

    @property
    def criteria_met(self) -> int:
        return sum(1 for c in self.criteria if c["met"])

    @property
    def unmet(self) -> list[str]:
        return [c["criterion"] for c in self.criteria if not c["met"]]

    def serious_defects(self) -> list[dict]:
        return [d for d in self.defects if d["severity"] != "minor"]

    def to_dict(self) -> dict:
        return {"description": self.description, "criteria": self.criteria,
                "scores": self.scores, "defects": self.defects,
                "verdict": self.verdict, "summary": self.summary,
                "overall": self.overall}

    def brief_summary(self, limit: int = 600) -> str:
        """Compact text used in later prompts (keeps context small)."""
        parts = [f"overall {self.overall:.1f}/10",
                 "scores " + ", ".join(f"{k} {v}"
                                       for k, v in self.scores.items())]
        if self.unmet:
            parts.append("unmet criteria: " + "; ".join(self.unmet))
        if self.defects:
            parts.append("defects: " + "; ".join(
                f"{d['description']} ({d['severity']})"
                for d in self.defects[:5]))
        if self.summary:
            parts.append("summary: " + self.summary)
        return _clip(" | ".join(parts), limit)


@dataclass
class Comparison:
    new_is_better: bool | None    # None = equal / undecided
    confidence: str
    reason: str


@dataclass
class Refinement:
    decision: str                 # an offered operation, or "stop"
    rationale: str
    positive_prompt: str
    negative_prompt: str
    denoise: float | None
    expected_improvement: str
    raw: dict = field(default_factory=dict, repr=False)


# ---------------------------------------------------------------- prompts

PLAN_SYSTEM = """\
You are the creative director for a Stable Diffusion XL (SDXL) image \
generator. From a creative brief you produce:
1. interpretation: one or two sentences describing the intended image.
2. acceptance_criteria: 3 to 6 short, concrete, visually checkable criteria \
an image must meet to satisfy the brief (subject, key elements, setting, \
lighting, style, composition). Each criterion must be verifiable by looking \
at the image.
3. positive_prompt: an SDXL prompt of comma-separated descriptive phrases, \
main subject first, then setting, lighting, style and quality terms. At most \
70 words. No explanations.
4. negative_prompt: comma-separated things to avoid, at most 30 words.
Respond only with the JSON object."""

EVAL_SYSTEM = """\
You are a strict, impartial image evaluator. You are shown ONE generated \
image, the creative brief and numbered acceptance criteria. Look carefully \
at what is actually in the image, not what the prompt asked for.
- description: what the image actually shows (one or two sentences).
- criteria: for every numbered criterion, whether the image clearly meets \
it (met true/false) with a short note. If uncertain, met is false.
- scores (integers 0-10): brief_adherence, composition, consistency (coherent \
anatomy, perspective, lighting, no contradictions), image_quality (sharpness, \
artefacts, noise).
- defects: significant visible problems, each with severity minor, major \
(clearly noticeable, harms the result) or critical (ruins the image or \
contradicts the brief). Empty list if none.
- verdict: "accept" only if every criterion is met and there are no major \
or critical defects, otherwise "refine".
- summary: one sentence on the most important improvement needed (or why \
it is acceptable).
Respond only with the JSON object."""

COMPARE_SYSTEM = """\
You compare two candidate images (Image A first, Image B second) against a \
creative brief and its acceptance criteria. Judge which image better \
satisfies the brief overall, weighing criteria met, serious defects, \
composition and image quality. Ignore which one is newer. Answer "equal" if \
neither is clearly better.
Respond only with the JSON object."""

# Guidance shown to the model for each operation it may choose. Adding a
# future operation (e.g. inpaint) means adding its guidance here and letting
# the orchestrator offer it; the request format does not change.
OPERATION_GUIDANCE = {
    "txt2img": "generate a fresh image from a revised prompt. Use when the "
               "composition, subject or key elements are wrong.",
    "img2img": "keep the best image's composition and repaint it with a "
               "revised prompt. Use when the layout and subject are right but "
               "details, textures, style or small defects need fixing. "
               "denoise 0.25-0.4 refines details only; 0.5-0.7 also changes "
               "colours, lighting and small objects but may lose fine "
               "elements. It cannot reliably add, remove or move major "
               "elements or change the overall brightness or time of day; "
               "use txt2img for those.",
    "stop": "further generation is unlikely to produce a meaningful "
            "improvement.",
}

REFINE_SYSTEM = """\
You direct the next step of an iterative SDXL image generation process. \
Given the brief, the acceptance criteria and the evaluation of the best \
image so far, choose ONE action:
{options}
Write a materially different prompt from those already tried: address the \
unmet criteria and defects directly, put the most important missing \
elements early, and keep describing every element that already works \
(listed under CRITERIA ALREADY MET) so it is not lost. Describe wanted \
things positively; put unwanted things in negative_prompt. positive_prompt: comma-separated phrases, \
at most 70 words. negative_prompt: at most 30 words. denoise is only used \
by operations that modify an existing image. Respond only with the JSON \
object."""


def _schema_plan() -> dict:
    return {"type": "object", "properties": {
        "interpretation": {"type": "string"},
        "acceptance_criteria": {"type": "array", "items": {"type": "string"},
                                "minItems": 1, "maxItems": MAX_CRITERIA},
        "positive_prompt": {"type": "string"},
        "negative_prompt": {"type": "string"}},
        "required": ["interpretation", "acceptance_criteria",
                     "positive_prompt", "negative_prompt"]}


def _schema_eval(n_criteria: int) -> dict:
    score = {"type": "integer", "minimum": 0, "maximum": 10}
    return {"type": "object", "properties": {
        "description": {"type": "string"},
        "criteria": {"type": "array", "minItems": n_criteria,
                     "maxItems": n_criteria, "items": {
                         "type": "object", "properties": {
                             "number": {"type": "integer"},
                             "met": {"type": "boolean"},
                             "note": {"type": "string"}},
                         "required": ["number", "met", "note"]}},
        "scores": {"type": "object",
                   "properties": {k: score for k in SCORE_KEYS},
                   "required": list(SCORE_KEYS)},
        "defects": {"type": "array", "maxItems": 8, "items": {
            "type": "object", "properties": {
                "description": {"type": "string"},
                "severity": {"enum": list(SEVERITIES)}},
            "required": ["description", "severity"]}},
        "verdict": {"enum": ["accept", "refine"]},
        "summary": {"type": "string"}},
        "required": ["description", "criteria", "scores", "defects",
                     "verdict", "summary"]}


def _schema_compare() -> dict:
    return {"type": "object", "properties": {
        "preferred": {"enum": ["A", "B", "equal"]},
        "confidence": {"enum": ["low", "medium", "high"]},
        "reason": {"type": "string"}},
        "required": ["preferred", "confidence", "reason"]}


def _schema_refine(options: list[str]) -> dict:
    return {"type": "object", "properties": {
        "decision": {"enum": options},
        "rationale": {"type": "string"},
        "positive_prompt": {"type": "string"},
        "negative_prompt": {"type": "string"},
        "denoise": {"type": "number"},
        "expected_improvement": {"type": "string"}},
        "required": ["decision", "rationale", "positive_prompt",
                     "negative_prompt", "denoise", "expected_improvement"]}


# ------------------------------------------------------------ the director

class CreativeDirector:
    """Wraps the four model roles with validation and normalisation."""

    def __init__(self, llama: LlamaClient, *, temperatures: dict | None = None,
                 max_tokens: int = 3072, rng: random.Random | None = None):
        self.llama = llama
        t = temperatures or {}
        self.t_plan = float(t.get("plan", 0.6))
        self.t_eval = float(t.get("evaluate", 0.2))
        self.t_compare = float(t.get("compare", 0.1))
        self.t_refine = float(t.get("refine", 0.6))
        self.max_tokens = max_tokens
        self.rng = rng or random.Random()

    # ------------------------------------------------------------- plan

    def plan(self, brief: str, criteria: list[str] | None = None, *,
             image: bytes | None = None) -> Plan:
        user = f"CREATIVE BRIEF:\n{_clip(brief, MAX_BRIEF_CHARS)}\n"
        if criteria:
            user += ("\nThe user has fixed these acceptance criteria; return "
                     "them unchanged:\n" + _numbered(criteria))
        if image is not None:
            user += ("\nA STARTING IMAGE supplied by the user is attached. "
                     "Base the acceptance criteria on the brief, not on what "
                     "the image happens to show. Write the prompt for the "
                     "intended final image, keeping elements of the "
                     "starting image that suit the brief.")
        data = self._ask(PLAN_SYSTEM, user, _schema_plan(), self.t_plan,
                         images=[image] if image is not None else None)
        positive = clean_prompt(data.get("positive_prompt"))
        if not positive:
            raise CreativeError("plan returned an empty prompt")
        got = [_clip(str(c).strip(), 200)
               for c in data.get("acceptance_criteria") or []
               if str(c).strip()]
        final_criteria = list(criteria) if criteria else got[:MAX_CRITERIA]
        if not final_criteria:
            raise CreativeError("plan returned no acceptance criteria")
        return Plan(interpretation=_clip(str(data.get("interpretation", "")),
                                         500),
                    criteria=final_criteria, positive_prompt=positive,
                    negative_prompt=clean_prompt(data.get("negative_prompt")))

    # --------------------------------------------------------- evaluate

    def evaluate(self, image: bytes, brief: str, criteria: list[str],
                 prompt: str) -> Evaluation:
        user = (f"CREATIVE BRIEF:\n{_clip(brief, MAX_BRIEF_CHARS)}\n\n"
                f"ACCEPTANCE CRITERIA:\n{_numbered(criteria)}\n\n"
                f"PROMPT USED (for reference only):\n"
                f"{_clip(prompt, MAX_PROMPT_CHARS)}\n\n"
                "Evaluate the attached image.")
        data = self._ask(EVAL_SYSTEM, user, _schema_eval(len(criteria)),
                         self.t_eval, images=[image])
        return parse_evaluation(data, criteria)

    # ---------------------------------------------------------- compare

    def compare(self, best_image: bytes, new_image: bytes, brief: str,
                criteria: list[str]) -> Comparison:
        """Pairwise preference with randomised order to cancel position bias."""
        new_first = self.rng.random() < 0.5
        images = [new_image, best_image] if new_first \
            else [best_image, new_image]
        user = (f"CREATIVE BRIEF:\n{_clip(brief, MAX_BRIEF_CHARS)}\n\n"
                f"ACCEPTANCE CRITERIA:\n{_numbered(criteria)}\n\n"
                "Image A is the first attached image, Image B the second. "
                "Which better satisfies the brief?")
        data = self._ask(COMPARE_SYSTEM, user, _schema_compare(),
                         self.t_compare, images=images)
        pref = str(data.get("preferred", "")).strip().upper()
        if pref not in ("A", "B", "EQUAL"):
            raise CreativeError(f"invalid comparison answer {pref!r}")
        new_label = "A" if new_first else "B"
        verdict = None if pref == "EQUAL" else (pref == new_label)
        conf = str(data.get("confidence", "low")).lower()
        if conf not in ("low", "medium", "high"):
            conf = "low"
        return Comparison(new_is_better=verdict, confidence=conf,
                          reason=_clip(str(data.get("reason", "")), 400))

    # ----------------------------------------------------------- refine

    def refine(self, brief: str, criteria: list[str], *, best_prompt: str,
               best_operation: str, best_eval: Evaluation | None,
               latest_note: str, tried_prompts: list[str], remaining: int,
               operations: list[str], avoid_note: str = "") -> Refinement:
        """Choose the next operation from ``operations`` (or stop)."""
        options = [op for op in operations if op in OPERATION_GUIDANCE
                   and op != "stop"] + ["stop"]
        system = REFINE_SYSTEM.format(options="\n".join(
            f'- "{op}": {OPERATION_GUIDANCE[op]}' for op in options))
        tried = "\n".join(f"- {_clip(p, 220)}" for p in tried_prompts[-4:])
        best_txt = best_eval.brief_summary() if best_eval \
            else "not evaluated"
        met = [c["criterion"] for c in best_eval.criteria if c["met"]] \
            if best_eval else []
        user = (f"CREATIVE BRIEF:\n{_clip(brief, MAX_BRIEF_CHARS)}\n\n"
                f"ACCEPTANCE CRITERIA:\n{_numbered(criteria)}\n\n"
                f"CRITERIA ALREADY MET BY THE BEST IMAGE (keep these):\n"
                + ("\n".join(f"- {_clip(m, 200)}" for m in met) or "- none")
                + f"\n\nBEST IMAGE SO FAR ({best_operation}):\n"
                f"prompt: {_clip(best_prompt, MAX_PROMPT_CHARS)}\n"
                f"evaluation: {best_txt}\n")
        if latest_note:
            user += f"\nLATEST ATTEMPT: {_clip(latest_note, 600)}\n"
        user += (f"\nPROMPTS ALREADY TRIED:\n{tried or '- none'}\n\n"
                 f"Generations remaining: {remaining}.\n")
        if avoid_note:
            user += f"\nIMPORTANT: {avoid_note}\n"
        user += "Choose the next action."
        data = self._ask(system, user, _schema_refine(options),
                         self.t_refine)
        decision = str(data.get("decision", "")).strip().lower()
        if decision not in options:
            raise CreativeError(f"invalid refinement decision {decision!r}")
        positive = clean_prompt(data.get("positive_prompt"))
        if decision != "stop" and not positive:
            raise CreativeError("refinement returned an empty prompt")
        denoise = data.get("denoise")
        try:
            denoise = float(denoise) if denoise is not None else None
        except (TypeError, ValueError):
            denoise = None
        return Refinement(
            decision=decision,
            rationale=_clip(str(data.get("rationale", "")), 500),
            positive_prompt=positive,
            negative_prompt=clean_prompt(data.get("negative_prompt")),
            denoise=denoise,
            expected_improvement=_clip(
                str(data.get("expected_improvement", "")), 300),
            raw=data)

    # ---------------------------------------------------------- helpers

    def _ask(self, system: str, user: str, schema: dict, temperature: float,
             images: list[bytes] | None = None) -> dict:
        try:
            return self.llama.chat_json(system, user, schema=schema,
                                        images=images,
                                        temperature=temperature,
                                        max_tokens=self.max_tokens)
        except LlamaError as exc:
            raise CreativeError(str(exc)) from exc


# ------------------------------------------------------ parsing / scoring

def parse_evaluation(data: dict, criteria: list[str]) -> Evaluation:
    """Validate and normalise an evaluation reply against the criteria."""
    if not isinstance(data, dict):
        raise CreativeError("evaluation is not an object")
    raw_scores = data.get("scores")
    if not isinstance(raw_scores, dict):
        raise CreativeError("evaluation has no scores")
    scores = {}
    for key in SCORE_KEYS:
        try:
            scores[key] = int(round(float(raw_scores[key])))
        except (KeyError, TypeError, ValueError) as exc:
            raise CreativeError(f"evaluation score {key!r} missing or "
                                "invalid") from exc
        scores[key] = max(0, min(10, scores[key]))

    # Map criteria by their number; anything not assessed counts as unmet.
    by_number: dict[int, dict] = {}
    for pos, item in enumerate(data.get("criteria") or [], start=1):
        if not isinstance(item, dict):
            continue
        try:
            num = int(item.get("number", pos))
        except (TypeError, ValueError):
            num = pos
        by_number.setdefault(num, item)
    crit_out = []
    for i, text in enumerate(criteria, start=1):
        item = by_number.get(i)
        met = _as_bool(item.get("met")) if item else False
        note = _clip(str(item.get("note", "")), 300) if item \
            else "not assessed"
        crit_out.append({"criterion": text, "met": met, "note": note})

    defects = []
    for d in data.get("defects") or []:
        if not isinstance(d, dict):
            continue
        desc = _clip(str(d.get("description", "")).strip(), 200)
        if not desc:
            continue
        sev = str(d.get("severity", "minor")).lower()
        defects.append({"description": desc,
                        "severity": sev if sev in SEVERITIES else "major"})

    verdict = str(data.get("verdict", "refine")).lower()
    if verdict not in ("accept", "refine"):
        verdict = "refine"
    return Evaluation(description=_clip(str(data.get("description", "")),
                                        500),
                      criteria=crit_out, scores=scores, defects=defects,
                      verdict=verdict,
                      summary=_clip(str(data.get("summary", "")), 400))


DEFAULT_WEIGHTS = {"brief_adherence": 0.4, "composition": 0.2,
                   "consistency": 0.2, "image_quality": 0.2}


def score_evaluation(ev: Evaluation, *, weights: dict | None = None,
                     major_penalty: float = 0.5,
                     critical_penalty: float = 1.5,
                     unmet_penalty: float = 0.4) -> float:
    """Deterministic overall score (0-10) from the structured evaluation.

    Weighted mean of the four sub-scores, less modest penalties for serious
    defects and unmet criteria. The penalties are deliberately small: the
    sub-scores already reflect those problems, and acceptance separately
    requires every criterion met and no major or critical defect.
    """
    w = weights or DEFAULT_WEIGHTS
    total_w = sum(w.get(k, 0) for k in SCORE_KEYS) or 1.0
    base = sum(ev.scores[k] * w.get(k, 0) for k in SCORE_KEYS) / total_w
    base -= major_penalty * sum(1 for d in ev.defects
                                if d["severity"] == "major")
    base -= critical_penalty * sum(1 for d in ev.defects
                                   if d["severity"] == "critical")
    base -= unmet_penalty * len(ev.unmet)
    ev.overall = round(max(0.0, min(10.0, base)), 2)
    return ev.overall


# ----------------------------------------------------------------- text

def clean_prompt(value) -> str:
    """Normalise a model-written prompt to a single clean line."""
    if value is None:
        return ""
    s = str(value).strip().strip('"').strip("'")
    s = re.sub(r"^(positive|negative)?\s*prompt\s*:\s*", "", s,
               flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip()
    return _clip(s, MAX_PROMPT_CHARS)


def normalise_prompt(s: str) -> str:
    """Canonical form used for repetition checks."""
    s = re.sub(r"[^a-z0-9 ]+", " ", s.lower())
    return " ".join(s.split())


def prompt_similarity(a: str, b: str) -> float:
    """Token-set Jaccard similarity of two prompts (0-1)."""
    ta, tb = set(normalise_prompt(a).split()), set(normalise_prompt(b).split())
    if not ta and not tb:
        return 1.0
    return len(ta & tb) / len(ta | tb)


def _numbered(items: list[str]) -> str:
    return "\n".join(f"{i}. {c}" for i, c in enumerate(items, start=1))


def _clip(s: str, n: int) -> str:
    s = s or ""
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def _as_bool(v) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.strip().lower() in ("true", "yes", "met", "1")
    return bool(v)
