import contextlib
import io
import json
import os
import random
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

from imageforge import cli, storage
from imageforge.llama_client import LlamaClient
from imageforge.orchestrator import (Orchestrator, format_duration,
                                     timing_summary)

from .helpers import (FakeComfy, FakeDirector, FakeLlama, config, evaluation,
                      png, registry)

NOW = datetime(2026, 12, 17, 12, 0, 0)


def make_run(root: Path, days_old: float, *, best=2, n=3, finished=True,
             keep=False, suffix="") -> Path:
    """A run folder shaped like the orchestrator's output."""
    run_id = (NOW - timedelta(days=days_old)).strftime("%Y%m%d-%H%M%S")
    d = root / (run_id + suffix)
    d.mkdir(parents=True)
    (d / "brief.txt").write_text("brief")
    for i in range(1, n + 1):
        (d / f"iter{i:02d}.png").write_bytes(png(i) * 50)
        (d / f"iter{i:02d}.json").write_text("{}")
        (d / f"iter{i:02d}.workflow.json").write_text("{}")
    if best:
        os.link(d / f"iter{best:02d}.png", d / "best.png")
    state = {"best_iteration": best}
    (d / "state.json").write_text(json.dumps(state))
    if finished:
        (d / "result.json").write_text(json.dumps(
            {"best_iteration": best, "outcome": "iteration_limit"}))
    if keep:
        (d / storage.KEEP_MARKER).write_text("")
    return d


class StorageTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def plan(self, days=14, mode="intermediates", exclude=None):
        return storage.plan_cleanup(storage.scan_runs(self.root, now=NOW),
                                    older_than_days=days, mode=mode,
                                    exclude=exclude)

    def test_scan_identifies_intermediates_and_counts_links_once(self):
        d = make_run(self.root, 20, best=2)
        (info,) = storage.scan_runs(self.root, now=NOW)
        self.assertEqual([p.name for p in info.intermediates],
                         ["iter01.png", "iter03.png"])
        files = [f for f in d.iterdir()]
        inodes = {(f.stat().st_ino) for f in files}
        self.assertEqual(info.size_bytes,
                         sum(os.stat(f).st_size for f in files
                             if f.name != "best.png"))
        self.assertEqual(len(inodes), len(files) - 1)
        self.assertAlmostEqual(info.age_days, 20, places=3)

    def test_plan_respects_age_keep_and_unfinished(self):
        make_run(self.root, 30)
        make_run(self.root, 3)
        make_run(self.root, 40, keep=True)
        make_run(self.root, 50, finished=False)
        plan = self.plan(14)
        self.assertEqual(len(plan.runs), 1)
        self.assertEqual(len(plan.files), 2)
        self.assertIn("marked Keep", plan.skipped.values())
        self.assertIn("unfinished run", plan.skipped.values())

    def test_preview_deletes_nothing(self):
        d = make_run(self.root, 30)
        before = sorted(p.name for p in d.iterdir())
        self.plan(14)
        self.assertEqual(sorted(p.name for p in d.iterdir()), before)

    def test_apply_keeps_best_and_records(self):
        d = make_run(self.root, 30, best=2)
        res = storage.apply_cleanup(self.plan(14), self.root)
        self.assertEqual((res.runs, res.files), (1, 2))
        self.assertEqual(res.errors, [])
        names = {p.name for p in d.iterdir()}
        self.assertNotIn("iter01.png", names)
        self.assertNotIn("iter03.png", names)
        for keep in ("iter02.png", "best.png", "iter01.json",
                     "iter03.workflow.json", "result.json", "brief.txt",
                     "pruned.json"):
            self.assertIn(keep, names)
        log = json.loads((d / "pruned.json").read_text())
        self.assertEqual(log["entries"][0]["deleted"],
                         ["iter01.png", "iter03.png"])
        # Second pass finds nothing more to do.
        self.assertTrue(self.plan(14).empty)

    def test_run_without_best_is_left_alone(self):
        # e.g. an unexpected error after an image was generated
        make_run(self.root, 30, best=None, n=2)
        plan = self.plan(14)
        self.assertTrue(plan.empty)
        self.assertIn("no best image", plan.skipped.values())

    def test_delete_whole_runs(self):
        old = make_run(self.root, 30)
        kept = make_run(self.root, 31, keep=True)
        new = make_run(self.root, 1)
        (self.root / "notes").mkdir()
        (self.root / "readme.txt").write_text("x")
        res = storage.apply_cleanup(self.plan(14, mode="runs"), self.root)
        self.assertEqual(res.runs, 1)
        self.assertFalse(old.exists())
        self.assertTrue(kept.exists() and new.exists())
        self.assertTrue((self.root / "notes").exists())
        self.assertTrue((self.root / "readme.txt").exists())

    def test_apply_refuses_paths_outside_run(self):
        make_run(self.root, 30)
        plan = self.plan(14)
        outside = self.root / "iter09.png"
        outside.write_bytes(b"x")
        plan.runs[0].intermediates.append(outside)
        res = storage.apply_cleanup(plan, self.root)
        self.assertTrue(outside.exists())
        self.assertTrue(any("refused" in e for e in res.errors))

    def test_apply_refuses_run_marked_keep_after_planning(self):
        d = make_run(self.root, 30)
        plan = self.plan(14)
        (d / storage.KEEP_MARKER).write_text("")
        res = storage.apply_cleanup(plan, self.root)
        self.assertEqual(res.files, 0)
        self.assertTrue((d / "iter01.png").exists())

    def test_set_keep(self):
        d = make_run(self.root, 30)
        storage.set_keep(self.root, d.name)
        self.assertTrue((d / storage.KEEP_MARKER).exists())
        storage.set_keep(self.root, d.name, False)
        self.assertFalse((d / storage.KEEP_MARKER).exists())
        with self.assertRaises(ValueError):
            storage.set_keep(self.root, "../etc")

    def test_auto_prune_policy(self):
        d = make_run(self.root, 30)
        cfg = {"output_dir": str(self.root),
               "storage": {"auto_prune": False, "prune_after_days": 14}}
        self.assertIsNone(storage.auto_prune(cfg))
        cfg["storage"]["auto_prune"] = True
        self.assertEqual(storage.auto_prune(cfg, exclude={d.name}).files, 0)
        self.assertEqual(storage.auto_prune(cfg).files, 2)

    def test_cli_preview_and_apply(self):
        d = make_run(self.root, 30)
        cfg_path = self.root / "cfg.json"
        cfg_path.write_text(json.dumps({"output_dir": str(self.root)}))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(cli.main(["--config", str(cfg_path), "cleanup",
                                       "--json"]), 0)
        self.assertEqual(len(json.loads(out.getvalue())["plan"]["files"]), 2)
        self.assertTrue((d / "iter01.png").exists())
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["--config", str(cfg_path), "cleanup",
                                       "--yes"]), 0)
        self.assertFalse((d / "iter01.png").exists())
        self.assertTrue((d / "best.png").exists())
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["--config", str(cfg_path), "keep",
                                       d.name]), 0)
        self.assertTrue((d / storage.KEEP_MARKER).exists())


class OrchestratorStorageTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.events = []

    def tearDown(self):
        self._tmp.cleanup()

    def run_once(self, director=None, comfy=None, **loop):
        cfg = config(self.root, **loop)
        self.comfy = comfy or FakeComfy()
        self.director = director or FakeDirector(criteria=["a"])
        return Orchestrator(cfg, self.comfy, self.director, registry(),
                            on_event=self.events.append,
                            rng=random.Random(5)).run("brief")

    def test_best_png_is_hard_link(self):
        r = self.run_once()
        best = Path(r.best_image)
        src = Path(r.run_dir) / f"iter{r.best_iteration:02d}.png"
        self.assertEqual(best.stat().st_ino, src.stat().st_ino)
        self.assertEqual(best.read_bytes(), src.read_bytes())

    def test_run_prunes_older_runs_but_not_itself(self):
        old = make_run(self.root, 400)
        r = self.run_once()
        self.assertFalse((old / "iter01.png").exists())
        self.assertTrue((old / "best.png").exists())
        self.assertEqual(len(list(Path(r.run_dir).glob("iter0?.png"))), 3)
        ev = [e for e in self.events if e["type"] == "cleanup"]
        self.assertEqual(ev[0]["files"], 2)

    def test_timings(self):
        crit = ["a"]

        class ComputeLlama(FakeLlama):
            total_compute_s = 0.0

        llama = ComputeLlama()

        class D(FakeDirector):
            def evaluate(self, *a, **k):
                llama.total_compute_s += 2.0
                return super().evaluate(*a, **k)

        d = D(criteria=crit, llama=llama,
              evals=[evaluation(crit, scores=6), evaluation(crit, scores=6),
                     evaluation(crit, scores=6)])
        r = self.run_once(director=d)
        t = r.timings
        self.assertEqual(t["worker_jobs"], 3)
        self.assertAlmostEqual(t["worker_gpu_s"], 0.03, places=3)
        # plan + 3 evaluations + 2 comparisons + 2 refinements
        self.assertEqual(t["model_requests"], 8)
        self.assertAlmostEqual(t["model_compute_s"], 6.0)
        self.assertEqual(set(t["by_role"]),
                         {"plan", "evaluate", "compare", "refine"})
        self.assertGreaterEqual(t["total_s"], t["model_wall_s"])
        saved = json.loads((Path(r.run_dir) / "result.json").read_text())
        self.assertEqual(saved["timings"]["worker_jobs"], 3)
        finished = [e for e in self.events if e["type"] == "run_finished"]
        self.assertIn("timings", finished[0])

    def test_compute_unreported(self):
        r = self.run_once()   # FakeLlama has no compute counter
        self.assertIsNone(r.timings["model_compute_s"])
        self.assertIn("(wall time)", timing_summary(r.timings))


class LlamaTimingTests(unittest.TestCase):
    class Resp:
        status_code = 200
        headers = {"Content-Type": "application/json"}

        def __init__(self, data):
            self._data = data

        def json(self):
            return self._data

    def client(self, timings):
        c = LlamaClient("http://x/v1", model="m")
        data = {"choices": [{"message": {"content": "{}"},
                             "finish_reason": "stop"}]}
        if timings is not None:
            data["timings"] = timings
        c.session.post = lambda *a, **k: self.Resp(data)
        return c

    def test_server_timings_accumulate(self):
        c = self.client({"prompt_ms": 1500, "predicted_ms": 2500})
        c.chat([], temperature=0, max_tokens=1)
        c.chat([], temperature=0, max_tokens=1)
        self.assertAlmostEqual(c.total_compute_s, 8.0)
        self.assertGreaterEqual(c.total_wall_s, 0.0)

    def test_missing_timings(self):
        c = self.client(None)
        c.chat([], temperature=0, max_tokens=1)
        self.assertIsNone(c.total_compute_s)


class FormatTests(unittest.TestCase):
    def test_format_duration(self):
        self.assertEqual(format_duration(9.94), "9.9 s")
        self.assertEqual(format_duration(125), "2 min 05 s")
        self.assertEqual(format_duration(3725), "1 h 02 min")
        self.assertEqual(format_duration(None), "not reported")

    def test_summary_uses_machine_names(self):
        t = {"total_s": 330, "worker_gpu_s": 32.4, "worker_jobs": 3,
             "model_compute_s": 250.0, "model_requests": 8,
             "worker_wait_s": 0}
        s = timing_summary(t, {"worker": "Tower",
                               "controller": "Desk"})
        self.assertEqual(s, "Total 5 min 30 s · Tower GPU (ComfyUI) "
                            "32.4 s over 3 job(s) · Desk GPU (llama.cpp) "
                            "4 min 10 s over 8 request(s)")


if __name__ == "__main__":
    unittest.main()
