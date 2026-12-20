"""Housekeeping for run folders on the controller.

Runs accumulate quickly (roughly 1 MB per generated image). This module
reports usage and removes data under an explicit, conservative policy:

* ``intermediates`` (the default, also used automatically after each run):
  delete only the non-best iteration images (``iterNN.png``) of finished runs
  older than N days. ``best.png``, prompts, evaluations, workflows and logs
  are always kept, so a pruned run remains fully documented.
* ``runs`` (manual only): delete whole run folders older than N days.

Runs containing a ``.keep`` marker are never touched. Only folders that look
like ImageForge runs, inside the configured output directory, are considered,
and only files whose names match ``iterNN.png`` are ever pruned.
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

KEEP_MARKER = ".keep"
PRUNE_LOG = "pruned.json"
_RUN_NAME = re.compile(r"^(\d{8}-\d{6})(-\d+)?$")
_ITER_IMAGE = re.compile(r"^iter(\d{2,})\.png$")


@dataclass
class RunInfo:
    path: Path
    run_id: str
    started: datetime | None
    age_days: float
    size_bytes: int
    finished: bool
    outcome: str | None
    best_iteration: int | None
    best_known: bool
    kept: bool
    intermediates: list[Path] = field(default_factory=list)
    intermediate_bytes: int = 0

    def to_dict(self) -> dict:
        return {"run_id": self.run_id, "path": str(self.path),
                "started": self.started.isoformat() if self.started else None,
                "age_days": round(self.age_days, 1),
                "size_bytes": self.size_bytes, "finished": self.finished,
                "outcome": self.outcome,
                "best_iteration": self.best_iteration, "kept": self.kept,
                "intermediate_images": len(self.intermediates),
                "intermediate_bytes": self.intermediate_bytes}


@dataclass
class CleanupPlan:
    mode: str                      # "intermediates" | "runs"
    older_than_days: float
    files: list[Path] = field(default_factory=list)
    runs: list[RunInfo] = field(default_factory=list)   # affected runs
    bytes: int = 0
    skipped: dict[str, str] = field(default_factory=dict)  # run_id: reason

    @property
    def empty(self) -> bool:
        return not self.runs

    def to_dict(self) -> dict:
        return {"mode": self.mode, "older_than_days": self.older_than_days,
                "runs": [r.run_id for r in self.runs],
                "files": [str(f) for f in self.files],
                "bytes": self.bytes, "skipped": self.skipped}


@dataclass
class CleanupResult:
    runs: int = 0
    files: int = 0
    bytes: int = 0
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"runs": self.runs, "files": self.files, "bytes": self.bytes,
                "errors": self.errors}


# ------------------------------------------------------------------ scan

def scan_runs(output_dir: str | Path,
              now: datetime | None = None) -> list[RunInfo]:
    """Describe every ImageForge run folder, oldest first."""
    root = Path(output_dir)
    now = now or datetime.now()
    if not root.is_dir():
        return []
    runs = []
    for path in sorted(root.iterdir()):
        if not path.is_dir() or path.is_symlink() or not _is_run(path):
            continue
        runs.append(_describe(path, now))
    return runs


def _is_run(path: Path) -> bool:
    return bool(_RUN_NAME.match(path.name)) and any(
        (path / n).exists() for n in ("brief.txt", "state.json",
                                      "result.json"))


def _describe(path: Path, now: datetime) -> RunInfo:
    m = _RUN_NAME.match(path.name)
    try:
        started = datetime.strptime(m.group(1), "%Y%m%d-%H%M%S")
    except ValueError:
        started = None
    ref = started or datetime.fromtimestamp(path.stat().st_mtime)
    age = max(0.0, (now - ref).total_seconds() / 86400)

    result = _read_json(path / "result.json")
    state = _read_json(path / "state.json")
    finished = result is not None
    source = result if result is not None else state
    best_known = source is not None and "best_iteration" in source
    best = source.get("best_iteration") if best_known else None

    size, seen = 0, set()
    intermediates, inter_bytes = [], 0
    for f in path.iterdir():
        if not f.is_file() or f.is_symlink():
            continue
        st = f.stat()
        if (st.st_dev, st.st_ino) not in seen:   # count hard links once
            seen.add((st.st_dev, st.st_ino))
            size += st.st_size
        mm = _ITER_IMAGE.match(f.name)
        if mm and best is not None and int(mm.group(1)) != best:
            intermediates.append(f)
            inter_bytes += st.st_size
    return RunInfo(path=path, run_id=path.name, started=started, age_days=age,
                   size_bytes=size, finished=finished,
                   outcome=(result or {}).get("outcome"),
                   best_iteration=best, best_known=best_known,
                   kept=(path / KEEP_MARKER).exists(),
                   intermediates=sorted(intermediates),
                   intermediate_bytes=inter_bytes)


def _read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


# ------------------------------------------------------------------ plan

def plan_cleanup(runs: list[RunInfo], *, older_than_days: float,
                 mode: str = "intermediates",
                 exclude: set[str] | None = None) -> CleanupPlan:
    """Decide what would be removed. Nothing is deleted here."""
    if mode not in ("intermediates", "runs"):
        raise ValueError("mode must be 'intermediates' or 'runs'")
    if older_than_days < 0:
        raise ValueError("older_than_days must not be negative")
    exclude = exclude or set()
    plan = CleanupPlan(mode=mode, older_than_days=older_than_days)
    for r in runs:
        if r.run_id in exclude:
            plan.skipped[r.run_id] = "excluded"
        elif r.kept:
            plan.skipped[r.run_id] = "marked Keep"
        elif r.age_days < older_than_days:
            continue
        elif mode == "intermediates":
            if not r.finished:
                plan.skipped[r.run_id] = "unfinished run"
            elif not r.best_known or r.best_iteration is None:
                # Without a best image the iteration images are the only
                # visual record of the run, so they are kept.
                plan.skipped[r.run_id] = "no best image"
            elif r.intermediates:
                plan.runs.append(r)
                plan.files.extend(r.intermediates)
                plan.bytes += r.intermediate_bytes
        else:
            plan.runs.append(r)
            plan.bytes += r.size_bytes
    return plan


# ----------------------------------------------------------------- apply

def apply_cleanup(plan: CleanupPlan, output_dir: str | Path) -> CleanupResult:
    """Carry out a plan, re-checking every path before deleting it."""
    root = Path(output_dir).resolve()
    res = CleanupResult()
    for run in plan.runs:
        run_path = run.path.resolve()
        if run_path.parent != root or not _is_run(run_path) or \
                (run_path / KEEP_MARKER).exists():
            res.errors.append(f"{run.run_id}: refused (not a deletable run "
                              "in the output folder)")
            continue
        if plan.mode == "runs":
            try:
                shutil.rmtree(run_path)
                res.runs += 1
                res.bytes += run.size_bytes
            except OSError as exc:
                res.errors.append(f"{run.run_id}: {exc}")
            continue
        deleted, freed = [], 0
        for f in run.intermediates:
            f = f.resolve()
            if f.parent != run_path or not _ITER_IMAGE.match(f.name) or \
                    _iteration(f) == run.best_iteration:
                res.errors.append(f"{f}: refused")
                continue
            try:
                size = f.stat().st_size
                f.unlink()
            except FileNotFoundError:
                continue
            except OSError as exc:
                res.errors.append(f"{f}: {exc}")
                continue
            deleted.append(f.name)
            freed += size
        if deleted:
            res.runs += 1
            res.files += len(deleted)
            res.bytes += freed
            _record_prune(run_path, deleted, freed)
    return res


def _iteration(f: Path) -> int:
    return int(_ITER_IMAGE.match(f.name).group(1))


def _record_prune(run_path: Path, files: list[str], freed: int) -> None:
    log_path = run_path / PRUNE_LOG
    entries = _read_json(log_path) or {"entries": []}
    entries.setdefault("entries", []).append({
        "time": datetime.now().isoformat(timespec="seconds"),
        "deleted": files, "bytes": freed,
        "note": "intermediate images pruned; best.png and all records kept"})
    try:
        log_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    except OSError:
        pass


# ------------------------------------------------------------ automation

def auto_prune(cfg: dict, *, exclude: set[str] | None = None
               ) -> CleanupResult | None:
    """Post-run housekeeping according to ``cfg["storage"]``."""
    st = cfg.get("storage", {})
    if not st.get("auto_prune"):
        return None
    output_dir = cfg["output_dir"]
    plan = plan_cleanup(scan_runs(output_dir),
                        older_than_days=float(st["prune_after_days"]),
                        mode="intermediates", exclude=exclude)
    if plan.empty:
        return CleanupResult()
    return apply_cleanup(plan, output_dir)


def set_keep(output_dir: str | Path, run_id: str, keep: bool = True) -> Path:
    """Mark (or unmark) a run so cleanup never touches it."""
    path = Path(output_dir) / run_id
    if not (_RUN_NAME.match(run_id) and path.is_dir() and _is_run(path)):
        raise ValueError(f"no run named {run_id!r} in {output_dir}")
    marker = path / KEEP_MARKER
    if keep:
        marker.write_text("Kept by user: excluded from ImageForge cleanup.\n",
                          encoding="utf-8")
    elif marker.exists():
        marker.unlink()
    return path


def human_bytes(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"
