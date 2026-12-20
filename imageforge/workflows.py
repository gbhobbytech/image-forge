"""Workflow templates: canvas conversion, parameter binding and validation.

ComfyUI stores workflows in two different JSON formats:

* **Canvas (UI) JSON** - what the ComfyUI editor saves and loads. It has
  ``nodes`` and ``links`` arrays, screen positions and positional
  ``widgets_values``. It cannot be submitted to ``/prompt``.
* **API JSON** - a flat ``{node_id: {"class_type", "inputs"}}`` mapping that
  ``/prompt`` executes.

ImageForge keeps the manually verified SDXL canvas workflows as the source of
truth and converts them, once, into *templates*: the API graph plus a map of
named, configurable parameters (prompt, seed, size, ...) to the node inputs
they control. At run time Python only substitutes values into a copy of the
template graph; nothing here, and nothing the language model does, constructs
node graphs.

All logic in this module is deterministic.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TEMPLATE_FORMAT = "imageforge-workflow-template/1"

# Canvas-only node types that never execute and are safe to drop.
_UI_ONLY_NODES = {"Note", "MarkdownNote"}
# Canvas node modes: 0 = always, 2 = muted (never), 4 = bypassed.
_MODE_MUTED = 2
_MODE_BYPASS = 4
_WIDGET_TYPES = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"}

# Standard parameter names and value types. Templates map these names to
# node inputs, so callers never need to know a workflow's node layout or the
# model architecture behind it. "image" and "mask" parameters receive the
# name of a file uploaded to the worker at run time.
PARAM_TYPES = {
    "positive_prompt": "string",
    "negative_prompt": "string",
    "seed": "int",
    "steps": "int",
    "cfg": "float",
    "sampler_name": "string",
    "scheduler": "string",
    "denoise": "float",
    "width": "int",
    "height": "int",
    "source_image": "image",
    "filename_prefix": "string",
    # Reserved for future masked editing / canvas expansion templates.
    "mask_image": "mask",
    "expand_left": "int",
    "expand_right": "int",
    "expand_top": "int",
    "expand_bottom": "int",
    "feathering": "int",
}

# Capabilities a template may declare, and what each one requires. The
# registry checks these when a template is loaded; the orchestrator uses them
# to decide which operations it can offer for a given step.
CAPABILITIES: dict[str, dict] = {
    "txt2img": {
        "description": "Text-to-image generation",
        "source_image": False, "mask": False,
        "params": ["positive_prompt", "negative_prompt", "seed"],
    },
    "img2img": {
        "description": "Image-to-image generation from a source image",
        "source_image": True, "mask": False,
        "params": ["positive_prompt", "negative_prompt", "seed",
                   "source_image", "denoise"],
    },
    "inpaint": {
        "description": "Masked image editing (not yet orchestrated)",
        "source_image": True, "mask": True,
        "params": ["positive_prompt", "negative_prompt", "seed",
                   "source_image", "mask_image"],
    },
    "outpaint": {
        "description": "Canvas expansion (not yet orchestrated)",
        "source_image": True, "mask": False,
        "params": ["positive_prompt", "negative_prompt", "seed",
                   "source_image", "expand_left", "expand_right",
                   "expand_top", "expand_bottom"],
    },
}
IMAGE_PARAM_TYPES = ("image", "mask")


class WorkflowError(ValueError):
    """Raised for malformed workflows, templates or parameter values."""


# --------------------------------------------------------------------------
# Format detection
# --------------------------------------------------------------------------

def detect_format(data: Any) -> str:
    """Return ``"canvas"``, ``"api"`` or ``"template"``; raise otherwise."""
    if not isinstance(data, dict):
        raise WorkflowError("workflow JSON must be an object")
    if data.get("format") == TEMPLATE_FORMAT:
        return "template"
    if isinstance(data.get("nodes"), list) and "links" in data:
        return "canvas"
    if data and all(isinstance(v, dict) and "class_type" in v
                    for v in data.values()):
        return "api"
    raise WorkflowError("unrecognised workflow JSON (not canvas, API or "
                        "ImageForge template)")


# --------------------------------------------------------------------------
# Canvas -> API conversion
# --------------------------------------------------------------------------

def _input_order(spec: dict) -> list[tuple[str, list]]:
    """Ordered (name, spec) pairs for a node's required + optional inputs."""
    inputs = spec.get("input", {})
    order = spec.get("input_order")
    out: list[tuple[str, list]] = []
    for section in ("required", "optional"):
        section_specs = inputs.get(section, {}) or {}
        names = (order or {}).get(section) or list(section_specs.keys())
        for name in names:
            if name in section_specs:
                out.append((name, section_specs[name]))
    return out


def _is_widget(input_spec: list) -> bool:
    kind = input_spec[0] if input_spec else None
    return isinstance(kind, list) or kind in _WIDGET_TYPES


def _input_options(input_spec: list) -> dict:
    if len(input_spec) > 1 and isinstance(input_spec[1], dict):
        return input_spec[1]
    return {}


def canvas_to_api(canvas: dict, object_info: dict) -> dict:
    """Convert canvas (UI) workflow JSON into executable API JSON.

    Widget values are mapped to input names using the server's node
    definitions (``object_info``), which is the only reliable way to interpret
    the positional ``widgets_values`` array.
    """
    if detect_format(canvas) != "canvas":
        raise WorkflowError("canvas_to_api expects canvas (UI) JSON")

    links: dict[int, tuple[str, int]] = {}
    for link in canvas.get("links", []):
        # [link_id, origin_id, origin_slot, target_id, target_slot, type]
        if isinstance(link, list) and len(link) >= 3:
            links[int(link[0])] = (str(link[1]), int(link[2]))
        elif isinstance(link, dict):
            links[int(link["id"])] = (str(link["origin_id"]),
                                      int(link["origin_slot"]))

    api: dict[str, dict] = {}
    for node in canvas["nodes"]:
        ntype = node.get("type")
        if ntype in _UI_ONLY_NODES or node.get("mode") == _MODE_MUTED:
            continue
        if node.get("mode") == _MODE_BYPASS:
            raise WorkflowError(
                f"node {node.get('id')} ({ntype}) is bypassed; remove or "
                "re-enable it before converting")
        if ntype not in object_info:
            raise WorkflowError(f"node type {ntype!r} (node {node.get('id')}) "
                                "is not installed on the ComfyUI server")
        spec = object_info[ntype]
        inputs: dict[str, Any] = {}

        values = node.get("widgets_values", [])
        if isinstance(values, dict):
            for name, input_spec in _input_order(spec):
                if _is_widget(input_spec) and name in values:
                    inputs[name] = values[name]
        else:
            values = list(values or [])
            pos = 0
            for name, input_spec in _input_order(spec):
                if not _is_widget(input_spec):
                    continue
                if pos >= len(values):
                    break
                inputs[name] = values[pos]
                pos += 1
                # Seed-style widgets carry a hidden "control after generate"
                # value ("fixed", "randomize", ...) in the next slot.
                if _input_options(input_spec).get("control_after_generate"):
                    pos += 1

        for inp in node.get("inputs", []) or []:
            link_id = inp.get("link")
            if link_id is None:
                continue
            if int(link_id) not in links:
                raise WorkflowError(f"node {node['id']} input {inp['name']} "
                                    f"references missing link {link_id}")
            inputs[inp["name"]] = list(links[int(link_id)])

        entry: dict[str, Any] = {"class_type": ntype, "inputs": inputs}
        if node.get("title"):
            entry["_meta"] = {"title": node["title"]}
        api[str(node["id"])] = entry
    return api


# --------------------------------------------------------------------------
# Validation against the server's node and model inventory
# --------------------------------------------------------------------------

def validate_api(api: dict, object_info: dict, *,
                 skip_values: set[tuple[str, str]] | None = None) -> list[str]:
    """Return a list of problems (empty when the workflow is valid).

    Checks node availability, required inputs, link targets and types, combo
    membership (including model filenames) and numeric ranges.
    ``skip_values`` lists ``(node_id, input)`` pairs whose value is supplied
    later (for example an image uploaded at run time).
    """
    skip_values = skip_values or set()
    problems: list[str] = []
    has_output = False
    for node_id, node in api.items():
        ctype = node.get("class_type")
        spec = object_info.get(ctype)
        if spec is None:
            problems.append(f"node {node_id}: {ctype!r} is not installed")
            continue
        has_output = has_output or bool(spec.get("output_node"))
        inputs = node.get("inputs", {})
        required = (spec.get("input", {}).get("required") or {})
        optional = (spec.get("input", {}).get("optional") or {})
        for name in required:
            if name not in inputs:
                problems.append(f"node {node_id} ({ctype}): missing "
                                f"required input {name!r}")
        for name, value in inputs.items():
            input_spec = required.get(name) or optional.get(name)
            if input_spec is None:
                continue  # extra inputs are ignored by ComfyUI
            if isinstance(value, list) and len(value) == 2 and \
                    isinstance(value[0], str):
                problems.extend(_check_link(api, object_info, node_id, ctype,
                                            name, value, input_spec))
                continue
            if (node_id, name) in skip_values:
                continue
            problems.extend(_check_value(node_id, ctype, name, value,
                                         input_spec))
    if not has_output:
        problems.append("workflow has no output node (e.g. SaveImage)")
    return problems


def _check_link(api, object_info, node_id, ctype, name, value, input_spec):
    src_id, slot = value
    src = api.get(src_id)
    if src is None:
        return [f"node {node_id} ({ctype}).{name}: links to missing node "
                f"{src_id}"]
    src_spec = object_info.get(src.get("class_type"), {})
    outputs = src_spec.get("output", [])
    if not isinstance(slot, int) or slot < 0 or slot >= len(outputs):
        return [f"node {node_id} ({ctype}).{name}: output slot {slot} does "
                f"not exist on {src.get('class_type')}"]
    expected = input_spec[0]
    got = outputs[slot]
    if isinstance(expected, str) and expected != "*" and got != "*" and \
            expected != got:
        return [f"node {node_id} ({ctype}).{name}: expects {expected}, "
                f"linked to {got}"]
    return []


def _check_value(node_id, ctype, name, value, input_spec):
    kind = input_spec[0]
    opts = _input_options(input_spec)
    where = f"node {node_id} ({ctype}).{name}"
    if isinstance(kind, list) or kind == "COMBO":
        choices = kind if isinstance(kind, list) else opts.get("options", [])
        if choices and value not in choices:
            return [f"{where}: {value!r} is not available on the server"]
        return []
    if kind == "INT":
        if isinstance(value, bool) or not isinstance(value, int):
            return [f"{where}: expected integer, got {value!r}"]
    elif kind == "FLOAT":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return [f"{where}: expected number, got {value!r}"]
    elif kind == "STRING":
        if not isinstance(value, str):
            return [f"{where}: expected string, got {value!r}"]
        return []
    elif kind == "BOOLEAN":
        if not isinstance(value, bool):
            return [f"{where}: expected boolean, got {value!r}"]
        return []
    else:
        return []
    if "min" in opts and value < opts["min"]:
        return [f"{where}: {value} is below the minimum {opts['min']}"]
    if "max" in opts and value > opts["max"]:
        return [f"{where}: {value} is above the maximum {opts['max']}"]
    return []


# --------------------------------------------------------------------------
# Template discovery (graph tracing from the sampler)
# --------------------------------------------------------------------------

def _single(api: dict, class_type: str) -> tuple[str, dict]:
    found = [(k, v) for k, v in api.items() if v["class_type"] == class_type]
    if len(found) != 1:
        raise WorkflowError(f"expected exactly one {class_type} node, found "
                            f"{len(found)}")
    return found[0]


def _linked(api: dict, node: dict, name: str) -> tuple[str, dict]:
    value = node["inputs"].get(name)
    if not (isinstance(value, list) and value and value[0] in api):
        raise WorkflowError(f"{node['class_type']}.{name} is not linked")
    return value[0], api[value[0]]


def discover_parameters(api: dict, kind: str) -> dict[str, list[list[str]]]:
    """Locate the node inputs controlled by each named parameter.

    Parameters are found by following links from the single KSampler rather
    than by node titles, so renamed nodes still map correctly.
    """
    ks_id, ks = _single(api, "KSampler")
    params: dict[str, list[list[str]]] = {}
    for name in ("seed", "steps", "cfg", "sampler_name", "scheduler",
                 "denoise"):
        params[name] = [[ks_id, name]]

    for role, link in (("positive_prompt", "positive"),
                       ("negative_prompt", "negative")):
        enc_id, enc = _linked(api, ks, link)
        if "text" not in enc["inputs"]:
            raise WorkflowError(f"KSampler.{link} is not driven by a text "
                                "encoder with a 'text' input")
        params[role] = [[enc_id, "text"]]

    lat_id, lat = _linked(api, ks, "latent_image")
    if kind == "txt2img":
        if lat["class_type"] != "EmptyLatentImage":
            raise WorkflowError("txt2img template must sample from an "
                                "EmptyLatentImage")
        params["width"] = [[lat_id, "width"]]
        params["height"] = [[lat_id, "height"]]
    elif kind == "img2img":
        if lat["class_type"] != "VAEEncode":
            raise WorkflowError("img2img template must sample from a "
                                "VAEEncode of the source image")
        node_id, node = _linked(api, lat, "pixels")
        size_found = False
        # Walk back through image processing nodes to the LoadImage.
        for _ in range(8):
            if node["class_type"] == "LoadImage":
                params["source_image"] = [[node_id, "image"]]
                break
            if not size_found and {"width", "height"} <= set(node["inputs"]):
                params["width"] = [[node_id, "width"]]
                params["height"] = [[node_id, "height"]]
                size_found = True
            node_id, node = _linked(api, node, "image")
        else:
            raise WorkflowError("img2img template has no LoadImage source")
        if not size_found:
            raise WorkflowError("img2img template has no resize node; output "
                                "size would depend on the source image")
    else:
        raise WorkflowError(f"unsupported template kind {kind!r}")

    save_id, save = _single(api, "SaveImage")
    params["filename_prefix"] = [[save_id, "filename_prefix"]]
    return params


def required_models(api: dict) -> dict[str, list[str]]:
    models: dict[str, list[str]] = {}
    for node in api.values():
        if node["class_type"] == "CheckpointLoaderSimple":
            models.setdefault("checkpoints", []).append(
                node["inputs"]["ckpt_name"])
    return models


def build_template(canvas: dict, object_info: dict, *, name: str, kind: str,
                   description: str = "", source_file: str = "",
                   model_family: str = "") -> dict:
    """Convert and validate a canvas workflow into an ImageForge template.

    ``kind`` is the capability whose parameters are discovered automatically
    (txt2img or img2img). Templates for other capabilities can be written by
    hand in the same format and are validated by ``WorkflowTemplate``.
    """
    api = canvas_to_api(canvas, object_info)
    params = discover_parameters(api, kind)
    skip = {tuple(t) for t in params.get("source_image", [])}
    problems = validate_api(api, object_info, skip_values=skip)
    if problems:
        raise WorkflowError("converted workflow failed validation:\n  " +
                            "\n  ".join(problems))
    parameters = {}
    for pname, targets in params.items():
        default = None
        if pname != "source_image":
            node_id, inp = targets[0]
            default = api[node_id]["inputs"].get(inp)
        parameters[pname] = {"type": PARAM_TYPES[pname], "targets": targets,
                             "default": default}
    canvas_bytes = json.dumps(canvas, sort_keys=True).encode()
    caps = CAPABILITIES[kind]
    return {
        "format": TEMPLATE_FORMAT,
        "name": name,
        "capabilities": [kind],
        "model_family": model_family,
        "description": description,
        "inputs": {"source_image": caps["source_image"],
                   "mask": caps["mask"]},
        "source": {"file": source_file,
                   "sha256": hashlib.sha256(canvas_bytes).hexdigest()},
        "requires": {
            "nodes": sorted({n["class_type"] for n in api.values()}),
            "models": required_models(api),
        },
        "parameters": parameters,
        "workflow": api,
    }


# --------------------------------------------------------------------------
# Runtime template
# --------------------------------------------------------------------------

@dataclass
class WorkflowTemplate:
    """A validated, parameterised API workflow.

    ``capabilities`` says what operations the template performs; selection
    is by capability, so the model architecture behind a template
    (``model_family``) is informational only.
    """
    name: str
    capabilities: list[str]
    description: str
    parameters: dict[str, dict]
    workflow: dict
    model_family: str = ""
    requires: dict = field(default_factory=dict)
    path: str = ""

    @classmethod
    def from_dict(cls, data: dict, path: str = "") -> "WorkflowTemplate":
        where = path or data.get("name", "template")
        if detect_format(data) != "template":
            raise WorkflowError(f"{where} is not an ImageForge workflow "
                                "template (convert canvas JSON with "
                                "'python3 -m imageforge convert-workflow')")
        for key in ("name", "capabilities", "parameters", "workflow"):
            if key not in data:
                raise WorkflowError(f"template {where} is missing {key!r}")
        caps = data["capabilities"]
        if not isinstance(caps, list) or not caps:
            raise WorkflowError(f"template {where}: capabilities must be a "
                                "non-empty list")
        params = data["parameters"]
        for cap in caps:
            if cap not in CAPABILITIES:
                raise WorkflowError(f"template {where}: unknown capability "
                                    f"{cap!r}")
            missing = [p for p in CAPABILITIES[cap]["params"]
                       if p not in params]
            if missing:
                raise WorkflowError(f"template {where}: capability {cap} "
                                    f"requires parameter(s) {missing}")
        for pname, p in params.items():
            ptype = p.get("type")
            if pname in PARAM_TYPES and ptype != PARAM_TYPES[pname]:
                raise WorkflowError(f"template {where}: parameter {pname} "
                                    f"must have type {PARAM_TYPES[pname]}")
            if not p.get("targets"):
                raise WorkflowError(f"template {where}: parameter {pname} "
                                    "has no targets")
            for node_id, inp in p["targets"]:
                if node_id not in data["workflow"]:
                    raise WorkflowError(f"template {where}: parameter "
                                        f"{pname} targets missing node "
                                        f"{node_id}")
        return cls(name=data["name"], capabilities=list(caps),
                   description=data.get("description", ""),
                   parameters=params, workflow=data["workflow"],
                   model_family=data.get("model_family", ""),
                   requires=data.get("requires", {}), path=path)

    @classmethod
    def load(cls, path: str | Path) -> "WorkflowTemplate":
        path = Path(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise WorkflowError(f"cannot read template {path}: {exc}") from exc
        return cls.from_dict(data, str(path))

    def supports(self, capability: str) -> bool:
        return capability in self.capabilities

    @property
    def image_parameters(self) -> list[str]:
        """Parameters that take an uploaded image or mask."""
        return [k for k, v in self.parameters.items()
                if v.get("type") in IMAGE_PARAM_TYPES]

    def defaults(self) -> dict[str, Any]:
        return {k: v.get("default") for k, v in self.parameters.items()}

    def build(self, values: dict[str, Any]) -> dict:
        """Return a fresh API workflow with ``values`` substituted.

        Unknown parameter names are rejected so that a typo can never be
        silently ignored. Unspecified parameters keep the template default;
        image and mask parameters have no default and must be supplied.
        """
        unknown = set(values) - set(self.parameters)
        if unknown:
            raise WorkflowError(f"{self.name}: unknown parameter(s) "
                                f"{sorted(unknown)}")
        api = copy.deepcopy(self.workflow)
        for pname, spec in self.parameters.items():
            if pname in values and values[pname] is not None:
                value = _coerce(pname, spec.get("type", "string"),
                                values[pname])
            else:
                value = spec.get("default")
            if value is None or value == "":
                if spec.get("type") in IMAGE_PARAM_TYPES:
                    raise WorkflowError(f"{self.name}: {pname} is required")
                if value is None:
                    continue
            for node_id, inp in spec["targets"]:
                api[node_id]["inputs"][inp] = value
        return api

    def runtime_skip(self) -> set[tuple[str, str]]:
        """Inputs whose values are only valid after an upload."""
        return {tuple(t) for p in self.parameters.values()
                if p.get("type") in IMAGE_PARAM_TYPES for t in p["targets"]}

    def summary(self) -> dict:
        return {"name": self.name, "capabilities": self.capabilities,
                "model_family": self.model_family,
                "description": self.description, "path": self.path}


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------

class WorkflowRegistry:
    """All known templates, selected by capability rather than by model.

    Templates are loaded from files (normally every ``*.template.json`` in
    the workflows directory). ``validate`` checks each one against the
    worker's live node and model inventory; templates that fail are kept out
    of selection and reported, rather than failing the whole application.
    """

    def __init__(self, templates: list[WorkflowTemplate] | None = None, *,
                 preferred: dict[str, str] | None = None):
        self._templates: dict[str, WorkflowTemplate] = {}
        self.preferred = dict(preferred or {})
        self.load_errors: dict[str, str] = {}
        self.unavailable: dict[str, list[str]] = {}
        for t in templates or []:
            self.add(t)

    @classmethod
    def from_paths(cls, paths: list[str | Path], *,
                   preferred: dict[str, str] | None = None
                   ) -> "WorkflowRegistry":
        reg = cls(preferred=preferred)
        files: list[Path] = []
        for p in paths:
            p = Path(p)
            if p.is_dir():
                files.extend(sorted(p.glob("*.template.json")))
            else:
                files.append(p)
        for f in files:
            try:
                reg.add(WorkflowTemplate.load(f))
            except WorkflowError as exc:
                reg.load_errors[str(f)] = str(exc)
        return reg

    def add(self, template: WorkflowTemplate) -> None:
        if template.name in self._templates:
            raise WorkflowError(f"duplicate workflow template name "
                                f"{template.name!r}")
        self._templates[template.name] = template

    def all(self) -> list[WorkflowTemplate]:
        return [self._templates[k] for k in sorted(self._templates)]

    def get(self, name: str) -> WorkflowTemplate:
        try:
            return self._templates[name]
        except KeyError as exc:
            raise WorkflowError(f"unknown workflow template {name!r}") from exc

    def candidates(self, capability: str) -> list[WorkflowTemplate]:
        return [t for t in self.all() if t.supports(capability)
                and t.name not in self.unavailable]

    def select(self, capability: str) -> WorkflowTemplate | None:
        """Preferred template for a capability, else the first by name."""
        options = self.candidates(capability)
        pref = self.preferred.get(capability)
        for t in options:
            if t.name == pref:
                return t
        return options[0] if options else None

    def capabilities(self) -> set[str]:
        """Capabilities with at least one usable template."""
        return {c for t in self.all() if t.name not in self.unavailable
                for c in t.capabilities}

    def validate(self, object_info: dict) -> dict[str, list[str]]:
        """Check every template against the server; returns problems."""
        self.unavailable = {}
        for t in self.all():
            values = {p: "preflight.png" for p in t.image_parameters}
            try:
                problems = validate_api(t.build(values), object_info,
                                        skip_values=t.runtime_skip())
            except WorkflowError as exc:
                problems = [str(exc)]
            if problems:
                self.unavailable[t.name] = problems
        return dict(self.unavailable)


def _coerce(name: str, ptype: str, value: Any) -> Any:
    try:
        if ptype == "int":
            if isinstance(value, float) and not value.is_integer():
                raise ValueError("not a whole number")
            return int(value)
        if ptype == "float":
            return float(value)
        return str(value)
    except (TypeError, ValueError) as exc:
        raise WorkflowError(f"parameter {name}: invalid {ptype} value "
                            f"{value!r}") from exc
