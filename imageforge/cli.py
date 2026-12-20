"""Command-line entry point for ImageForge.

    python3 -m imageforge run --brief "..." [options]
    python3 -m imageforge run --brief-file BRIEF.txt [options]
    python3 -m imageforge check            # services + workflow validation
    python3 -m imageforge workflows        # list templates and capabilities
    python3 -m imageforge convert-workflow CANVAS.json --kind txt2img --name N
    python3 -m imageforge gui
    python3 -m imageforge setup            # where llama.cpp and ComfyUI run
    python3 -m imageforge install-desktop [--remove]   # Linux menu + icon
    python3 -m imageforge cleanup [--older-than DAYS] [--delete-runs] [--yes]
    python3 -m imageforge keep RUN_ID [--remove]

The original invocation ``python3 -m imageforge --brief-file F [--single]``
still works and is treated as ``run``.

Exit codes for ``run``: 0 accepted; 1 finished with a best image but not
accepted; 2 usage/config error; 3 service or workflow unavailable; 4 no image
produced; 130 cancelled.
"""

from __future__ import annotations

import argparse
import json
import logging
import signal
import sys
import threading
from pathlib import Path

from . import __version__
from .config import display_names, load_config, migrate_legacy_config

log = logging.getLogger("imageforge.cli")

COMMANDS = {"run", "check", "workflows", "convert-workflow", "gui",
            "cleanup", "keep", "setup", "install-desktop"}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="imageforge",
        description="Autonomous local image generation, evaluation and "
                    "refinement (ComfyUI worker + local vision model).")
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("--config", default=None,
                   help="config.json path (default: the per-user settings "
                        "written by setup)")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="debug logging")
    sub = p.add_subparsers(dest="command")

    r = sub.add_parser("run", help="run the autonomous refinement loop")
    src = r.add_mutually_exclusive_group(required=True)
    src.add_argument("--brief", help="creative brief text")
    src.add_argument("--brief-file", help="file containing the brief")
    r.add_argument("--criteria-file",
                   help="acceptance criteria, one per line (default: the "
                        "model proposes criteria from the brief)")
    r.add_argument("--criterion", action="append", default=[],
                   help="an acceptance criterion (repeatable)")
    r.add_argument("--prompt", help="use this initial SDXL prompt instead of "
                                    "one written by the model")
    r.add_argument("--image", metavar="PATH",
                   help="starting image: evaluated first as the baseline; "
                        "only a better generated image replaces it")
    r.add_argument("--quality", choices=["fast", "standard", "high"])
    r.add_argument("--aspect", choices=["1:1", "4:3", "16:9"])
    r.add_argument("--orientation", choices=["landscape", "portrait"])
    r.add_argument("--max-iterations", type=int,
                   help="generation attempts (default from config: 3)")
    r.add_argument("--accept-score", type=float,
                   help="minimum overall score for acceptance (0-10)")
    r.add_argument("--single", action="store_true",
                   help="one generate + evaluate cycle only")
    r.add_argument("--json", action="store_true",
                   help="print the result as JSON on stdout")

    c = sub.add_parser("check", help="check services and workflows")
    c.add_argument("--json", action="store_true")

    w = sub.add_parser("workflows", help="list workflow templates")
    w.add_argument("--json", action="store_true")

    cv = sub.add_parser("convert-workflow",
                        help="convert verified ComfyUI canvas JSON into an "
                             "ImageForge template")
    cv.add_argument("canvas", help="canvas (UI) workflow JSON")
    cv.add_argument("--kind", required=True, choices=["txt2img", "img2img"])
    cv.add_argument("--name", required=True, help="template name")
    cv.add_argument("--description", default="")
    cv.add_argument("--model-family", default="",
                    help="informational, e.g. sdxl")
    cv.add_argument("--out", help="output path (default: <name>."
                                  "template.json in the per-user "
                                  "workflows folder)")
    cv.add_argument("--object-info",
                    help="use a saved /object_info JSON instead of the "
                         "live worker")

    sub.add_parser("gui", help="open the graphical interface")
    sub.add_parser("setup", help="set where llama.cpp and ComfyUI run "
                                 "(questions in the terminal)")
    di = sub.add_parser("install-desktop",
                        help="Linux: add ImageForge and its icon to the "
                             "application menu")
    di.add_argument("--remove", action="store_true",
                    help="remove the launcher and icon again")

    cl = sub.add_parser("cleanup", help="show storage use and remove old "
                                        "run data (preview unless --yes)")
    cl.add_argument("--older-than", type=float, metavar="DAYS",
                    help="only runs at least this many days old (default: "
                         "storage.prune_after_days)")
    cl.add_argument("--delete-runs", action="store_true",
                    help="delete whole run folders instead of only their "
                         "intermediate images")
    cl.add_argument("--yes", action="store_true",
                    help="actually delete (otherwise only a preview)")
    cl.add_argument("--json", action="store_true")

    k = sub.add_parser("keep", help="protect a run from cleanup")
    k.add_argument("run_id")
    k.add_argument("--remove", action="store_true",
                   help="remove the protection")
    return p


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # Backwards compatibility: options without a command mean "run".
    if argv and argv[0].startswith("-") and \
            argv[0] not in ("-h", "--help", "--version") and \
            not any(a in COMMANDS for a in argv):
        argv = ["run"] + argv
    # Allow global options after the command as well as before it.
    globals_ = [a for a in argv if a in ("-v", "--verbose")]
    argv = [a for a in argv if a not in ("-v", "--verbose")]
    for opt in ("--config",):
        if opt in argv:
            i = argv.index(opt)
            if i + 1 < len(argv) and (i == 0 or argv[0] in COMMANDS):
                globals_ += argv[i:i + 2]
                del argv[i:i + 2]
    args = build_parser().parse_args(globals_ + argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
        datefmt="%H:%M:%S", stream=sys.stderr)
    for noisy in ("urllib3", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if args.command is None:
        build_parser().print_help()
        return 2
    if args.command == "install-desktop":
        return cmd_install_desktop(args)
    if args.config is None:
        try:
            moved = migrate_legacy_config()
        except (OSError, ValueError) as exc:
            log.warning("could not move the old config.json: %s", exc)
            moved = None
        if moved:
            log.info("settings moved from the program folder to %s", moved)
    try:
        cfg = load_config(args.config,
                          allow_missing=args.command == "setup")
    except (OSError, ValueError) as exc:
        log.error("cannot load config: %s", exc)
        return 2
    if cfg["_config_path"] is None and args.command in ("run", "check"):
        log.warning("no settings saved yet, so the local addresses are used. "
                    "Run `imageforge.sh setup` (or open the GUI) to set "
                    "where llama.cpp and ComfyUI run.")

    if args.command == "run":
        return cmd_run(args, cfg)
    if args.command == "check":
        return cmd_check(args, cfg)
    if args.command == "workflows":
        return cmd_workflows(args, cfg)
    if args.command == "convert-workflow":
        return cmd_convert(args, cfg)
    if args.command == "gui":
        from .gui import main as gui_main
        return gui_main(cfg)
    if args.command == "cleanup":
        return cmd_cleanup(args, cfg)
    if args.command == "keep":
        return cmd_keep(args, cfg)
    if args.command == "setup":
        from .onboarding import interactive_setup
        try:
            return interactive_setup(cfg, config_path=args.config)
        except (KeyboardInterrupt, EOFError):
            print("\nSetup cancelled; nothing was saved.", file=sys.stderr)
            return 130
    return 2


# ------------------------------------------------------------------- run

def cmd_run(args, cfg: dict) -> int:
    from .orchestrator import (ACCEPTED, CANCELLED, INVALID_INPUT,
                               INVALID_WORKFLOW, MODEL_UNAVAILABLE,
                               WORKER_UNAVAILABLE)
    from .runtime import build_orchestrator

    if args.brief_file:
        try:
            brief = Path(args.brief_file).read_text(encoding="utf-8").strip()
        except OSError as exc:
            log.error("cannot read brief file: %s", exc)
            return 2
    else:
        brief = (args.brief or "").strip()
    if not brief:
        log.error("the brief is empty")
        return 2

    criteria = list(args.criterion)
    if args.criteria_file:
        try:
            criteria += [ln.strip().lstrip("-*0123456789.) ").strip()
                         for ln in Path(args.criteria_file).read_text(
                             encoding="utf-8").splitlines() if ln.strip()]
        except OSError as exc:
            log.error("cannot read criteria file: %s", exc)
            return 2

    if args.single:
        cfg["loop"]["max_iterations"] = 1
    elif args.max_iterations is not None:
        if args.max_iterations < 1:
            log.error("--max-iterations must be at least 1")
            return 2
        cfg["loop"]["max_iterations"] = args.max_iterations
    if args.accept_score is not None:
        cfg["loop"]["accept_score"] = args.accept_score
    for key in ("quality", "aspect", "orientation"):
        if getattr(args, key):
            cfg["generation"][key] = getattr(args, key)
    if args.image and not Path(args.image).is_file():
        log.error("starting image not found: %s", args.image)
        return 2

    cancel = threading.Event()

    def on_sigint(signum, frame):  # noqa: ARG001
        if cancel.is_set():
            raise KeyboardInterrupt
        log.warning("cancelling after the current step (Ctrl+C again to "
                    "abort immediately)")
        cancel.set()

    signal.signal(signal.SIGINT, on_sigint)
    _names.update(display_names(cfg))
    orch = build_orchestrator(cfg, on_event=_console_event, cancel=cancel)
    try:
        result = orch.run(brief, criteria=criteria or None,
                          initial_prompt=args.prompt, start_image=args.image)
    except KeyboardInterrupt:
        log.error("aborted")
        return 130

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        _print_summary(result)

    if result.outcome == ACCEPTED:
        return 0
    if result.outcome == CANCELLED:
        return 130
    if result.outcome == INVALID_INPUT:
        return 2
    if result.outcome in (WORKER_UNAVAILABLE, MODEL_UNAVAILABLE,
                          INVALID_WORKFLOW):
        return 3
    return 1 if result.best_iteration is not None else 4


def _console_event(ev: dict) -> None:
    """Concise progress lines on stderr (full detail is in run.log)."""
    t = ev["type"]
    out = None
    if t == "start_image":
        w, h = ev["size"]
        ow, oh = ev["original_size"]
        out = (f"Starting image {ow}x{oh} fitted to {w}x{h} "
               f"({ev['aspect']} {ev['orientation']}, "
               f"{ev['crop_fraction'] * 100:.0f}% cropped)")
    elif t == "plan_ready":
        out = "Acceptance criteria:\n" + "\n".join(
            f"  {i}. {c}" for i, c in enumerate(ev["criteria"], 1))
        out += f"\nPrompt ({ev['prompt_source']}): {ev['prompt']}"
    elif t == "iteration_started":
        a = ev["action"]
        out = (f"--- Iteration {ev['slot']}/{ev['max_iterations']} "
               f"(attempt {ev['iteration']}): "
               f"{a['operation']} seed {a['seed']}"
               + (f" denoise {a['denoise']}" if a.get("denoise") else ""))
    elif t == "generation_finished":
        out = (f"Generated in {ev['elapsed_s']:.1f}s (seed {ev['seed']}"
               + (", confirmed in image" if ev.get("seed_confirmed") else "")
               + (", sampler cached" if ev.get("sampler_cached") else "")
               + f"): {ev['image']}")
    elif t == "duplicate_image":
        out = (f"Duplicate of attempt {ev['duplicate_of']} (identical "
               "pixels) - not counted, retrying with a new seed")
    elif t == "seed_changed":
        out = f"Seed {ev['old_seed']} -> {ev['new_seed']}: {ev['reason']}"
    elif t == "cleanup":
        out = (f"Cleanup: removed {ev['files']} intermediate image(s) from "
               f"{ev['runs']} older run(s), freeing {ev['freed']}")
    elif t == "evaluation_finished":
        e = ev["evaluation"]
        met = sum(1 for c in e["criteria"] if c["met"])
        out = (f"Evaluated in {ev['elapsed_s']:.1f}s: score "
               f"{e['overall']:.1f}, criteria {met}/{len(e['criteria'])}, "
               f"verdict {e['verdict']} - {e['summary']}")
    elif t in ("best_updated", "best_retained"):
        out = ("New best" if t == "best_updated" else "Best retained") + \
            f": {ev['reason']}"
    elif t == "refinement":
        out = f"Next: {ev['decision']} - {ev['rationale']}"
    elif t in ("generation_failed", "evaluation_failed"):
        out = f"FAILED: {ev['error']}"
    elif t == "warning":
        out = f"Warning: {ev['message']}"
    if out:
        print(out, file=sys.stderr, flush=True)


_names: dict = {}


def _print_summary(result) -> None:
    print()
    print("=" * 64)
    print(f"Outcome      : {result.outcome_text}")
    print(f"Reason       : {result.stop_reason}")
    print(f"Run folder   : {result.run_dir}")
    if result.best_iteration is not None:
        score = ("not evaluated" if result.best_score is None
                 else f"{result.best_score:.1f}/10")
        print(f"Best image   : {result.best_image} (iteration "
              f"{result.best_iteration}, {result.best_operation}, {score})")
        print(f"Best prompt  : {result.best_prompt or '(none - your starting image was kept)'}")
    else:
        print("Best image   : none produced")
    counted = sum(1 for c in result.candidates if c.counted)
    print(f"Iterations   : {counted} ({len(result.candidates)} attempts)")
    for c in result.candidates:
        score = "-" if c.score is None else f"{c.score:.1f}"
        note = c.error or (f"duplicate of {c.duplicate_of}"
                           if c.duplicate_of else c.best_decision)
        seed = "-" if c.action.seed is None else c.action.seed
        print(f"  #{c.iteration} {c.action.operation:<7} seed "
              f"{seed!s:<10} score {score:<4} "
              f"{'BEST ' if result.best_iteration == c.iteration else ''}"
              f"{note[:90]}")
    from .orchestrator import timing_summary
    print(f"Time         : {timing_summary(result.timings, _names)}")
    roles = result.timings.get("by_role") or {}
    if roles:
        print("Model time   : " + ", ".join(
            f"{k} {v:.0f}s" for k, v in roles.items()))
    print("=" * 64)


# --------------------------------------------------------------- storage

def cmd_cleanup(args, cfg: dict) -> int:
    from .storage import (apply_cleanup, human_bytes, plan_cleanup,
                          scan_runs)
    out_dir = cfg["output_dir"]
    runs = scan_runs(out_dir)
    days = args.older_than if args.older_than is not None \
        else float(cfg["storage"]["prune_after_days"])
    mode = "runs" if args.delete_runs else "intermediates"
    try:
        plan = plan_cleanup(runs, older_than_days=days, mode=mode)
    except ValueError as exc:
        log.error("%s", exc)
        return 2
    total = sum(r.size_bytes for r in runs)
    result = None
    if args.yes and not plan.empty:
        result = apply_cleanup(plan, out_dir)
    if args.json:
        print(json.dumps({"output_dir": out_dir, "runs": len(runs),
                          "total_bytes": total, "plan": plan.to_dict(),
                          "applied": result.to_dict() if result else None},
                         indent=2))
        return 1 if result and result.errors else 0

    kept = sum(1 for r in runs if r.kept)
    print(f"Run folder   : {out_dir}")
    print(f"Runs         : {len(runs)} ({kept} marked Keep), "
          f"{human_bytes(total)} in total")
    what = ("whole run folders" if mode == "runs"
            else "intermediate images (best.png and all records are kept)")
    print(f"Policy       : {what} of runs at least {days:g} day(s) old")
    if plan.empty:
        print("Nothing to clean up.")
        return 0
    for r in plan.runs:
        n = len(r.intermediates) if mode == "intermediates" else "all"
        size = r.intermediate_bytes if mode == "intermediates" \
            else r.size_bytes
        print(f"  {r.run_id}  {r.age_days:5.1f} days  {n} file(s)  "
              f"{human_bytes(size)}")
    for run_id, why in plan.skipped.items():
        if why != "excluded":
            print(f"  {run_id}  skipped: {why}")
    if result is None:
        print(f"Would free {human_bytes(plan.bytes)}. Run again with --yes "
              "to delete.")
        return 0
    print(f"Freed {human_bytes(result.bytes)} from {result.runs} run(s).")
    for err in result.errors:
        print(f"  ERROR {err}")
    return 1 if result.errors else 0


def cmd_keep(args, cfg: dict) -> int:
    from .storage import set_keep
    try:
        path = set_keep(cfg["output_dir"], args.run_id, not args.remove)
    except ValueError as exc:
        log.error("%s", exc)
        return 2
    print(("No longer protected: " if args.remove else "Protected from "
           "cleanup: ") + str(path))
    return 0


# --------------------------------------------------------------- desktop

def cmd_install_desktop(args) -> int:
    from . import desktop
    if not desktop.supported():
        log.error("install-desktop is for Linux desktops; on Windows and "
                  "macOS the icon comes with the app bundle")
        return 2
    try:
        if args.remove:
            removed = desktop.remove_desktop()
            print(f"Removed {len(removed)} file(s)." if removed
                  else "Nothing to remove.")
            return 0
        written = desktop.install_desktop()
    except OSError as exc:
        log.error("%s", exc)
        return 1
    print(f"Installed the launcher {desktop.desktop_file_path()}")
    print(f"and {len(written) - 1} icon file(s). ImageForge is now in the "
          "application menu (log out and in if the icon doesn't appear).")
    return 0


# ----------------------------------------------------------------- check

def cmd_check(args, cfg: dict) -> int:
    from .runtime import check_services
    report = check_services(cfg)
    if args.json:
        print(json.dumps(report, indent=2))
        return 0 if report["ok"] else 3
    c, l = report["comfyui"], report["llama"]
    names = display_names(cfg)
    print(f"       settings: {cfg['_config_path'] or 'none saved (defaults)'}")
    print(f"       runs:     {cfg['output_dir']}")
    if c["ok"]:
        print(f"[ok]   ComfyUI {c['version']} at {c['url']} "
              f"({names['worker']}) - {c['gpu']}, "
              f"{_gib(c['vram_free'])} of {_gib(c['vram_total'])} VRAM free, "
              f"queue {c['queue_running']} running / {c['queue_pending']} "
              "pending")
    else:
        print(f"[FAIL] ComfyUI at {c['url']}: {c.get('error')}")
    if l["ok"]:
        print(f"[ok]   llama.cpp at {l['url']} ({names['controller']}) - "
              f"{Path(l['model']).name}, "
              f"context {l.get('n_ctx')}, vision {l.get('vision')}")
    else:
        print(f"[FAIL] llama.cpp at {l['url']}: {l.get('error')}")
    for name, w in report["workflows"].items():
        tag = "[ok]  " if w["ok"] else "[FAIL]"
        caps = ", ".join(w.get("capabilities", []))
        print(f"{tag} workflow {name} ({caps})")
        for p in w["problems"]:
            print(f"         {p}")
    for o in report["operations"]:
        print(f"       {o['operation']:<8} -> {o['template']}")
    print("Ready." if report["ok"] else "NOT READY.")
    return 0 if report["ok"] else 3


def _gib(n) -> str:
    return "?" if n is None else f"{n / 2**30:.1f} GiB"


# ------------------------------------------------------------- workflows

def cmd_workflows(args, cfg: dict) -> int:
    from .runtime import build_registry
    reg = build_registry(cfg)
    data = {"templates": [t.summary() for t in reg.all()],
            "load_errors": reg.load_errors,
            "preferred": reg.preferred}
    if args.json:
        print(json.dumps(data, indent=2))
    else:
        for t in reg.all():
            print(f"{t.name}: {', '.join(t.capabilities)} "
                  f"[{t.model_family or 'unspecified model'}] - {t.path}")
            params = ", ".join(sorted(t.parameters))
            print(f"    parameters: {params}")
        for path, err in reg.load_errors.items():
            print(f"NOT LOADED {path}: {err}")
    return 0 if not reg.load_errors else 1


def cmd_convert(args, cfg: dict) -> int:
    from .runtime import build_comfy
    from .workflows import WorkflowError, build_template, detect_format
    try:
        canvas = json.loads(Path(args.canvas).read_text(encoding="utf-8"))
        fmt = detect_format(canvas)
        if fmt != "canvas":
            log.error("%s is %s JSON, not canvas (UI) JSON", args.canvas, fmt)
            return 2
        if args.object_info:
            object_info = json.loads(Path(args.object_info).read_text(
                encoding="utf-8"))
        else:
            object_info = build_comfy(cfg).object_info()
        tpl = build_template(canvas, object_info, name=args.name,
                             kind=args.kind, description=args.description,
                             model_family=args.model_family,
                             source_file=Path(args.canvas).name)
    except (OSError, ValueError, WorkflowError) as exc:
        log.error("conversion failed: %s", exc)
        return 2
    except Exception as exc:  # noqa: BLE001 - e.g. worker unreachable
        log.error("conversion failed: %s", exc)
        return 3
    if args.out:
        out = Path(args.out)
    else:
        from .paths import user_workflows_dir
        out = user_workflows_dir() / f"{args.name}.template.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(tpl, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
    for pname, p in tpl["parameters"].items():
        print(f"  {pname:<16} -> {p['targets']} (default {p['default']!r})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
