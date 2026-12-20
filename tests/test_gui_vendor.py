import hashlib
import random
import re
import tempfile
import unittest
from pathlib import Path

from imageforge.orchestrator import Orchestrator

from .helpers import (ROOT, FakeComfy, FakeDirector, config, evaluation,
                      refinement, registry)

VENDOR = ROOT / "imageforge" / "_vendor"


class VendorTests(unittest.TestCase):
    def test_vendored_enlighten_ui_matches_manifest(self):
        manifest = (VENDOR / "enlighten_ui.toml").read_text()
        files = dict(re.findall(r'^"([^"]+)" = "([0-9a-f]{64})"$', manifest,
                                re.MULTILINE))
        self.assertTrue(files)
        actual = {p.relative_to(VENDOR / "enlighten_ui").as_posix()
                  for p in (VENDOR / "enlighten_ui").rglob("*.py")}
        self.assertEqual(actual, set(files))
        for rel, digest in files.items():
            data = (VENDOR / "enlighten_ui" / rel).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), digest, rel)


class GuiReplayTests(unittest.TestCase):
    """Feed a complete (fake) run's events through the real GUI handlers."""

    def setUp(self):
        try:
            import tkinter as tk
            self.root = tk.Tk()
            self.root.withdraw()
        except Exception as exc:  # noqa: BLE001 - no display available
            self.skipTest(f"no display: {exc}")
        self._tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.root.destroy()
        self._tmp.cleanup()

    def test_replay_full_run(self):
        from imageforge import gui
        crit = ["a red car", "a workshop"]
        events = []
        d = FakeDirector(criteria=crit, evals=[
            evaluation(crit, scores=6), evaluation(crit, scores=7),
            evaluation(crit, scores=9, verdict="accept")],
            compares=[True],
            refines=[refinement("img2img", "sharper car", denoise=0.4),
                     refinement("txt2img", "new composition car")])
        cfg = config(Path(self._tmp.name), max_iterations=4)
        comfy = FakeComfy(fail=[False, False, True], pixels=[1, 2, 3])
        Orchestrator(cfg, comfy, d, registry(), on_event=events.append,
                     rng=random.Random(3)).run("a red car")
        app = gui.ImageForgeApp(self.root, cfg)
        for ev in events:
            app._handle(ev)
        self.root.update()
        rows = app.tree.get_children()
        self.assertEqual(len(rows), 4)       # incl. one failed attempt
        self.assertIn("failed", app.tree.item(rows[2], "tags"))
        self.assertEqual(app.best_iteration, 4)
        self.assertIn("Accepted", app.outcome_var.get())
        # No names configured and local addresses: "This computer".
        self.assertIn("This computer GPU (ComfyUI)", app.outcome_var.get())
        self.assertIn("This computer GPU (llama.cpp)", app.outcome_var.get())
        self.assertEqual(app.comfy_title.get(), "This computer (ComfyUI)")
        self.assertIn("✓ a red car", app.eval_text.get("1.0", "end"))
        self.assertEqual(str(app.start_btn["state"]), "normal")

    def test_setup_wizard_saves_settings(self):
        import json
        import os
        from unittest import mock
        from tkinter import messagebox
        from imageforge import gui
        from imageforge.config import load_config
        from imageforge.paths import user_config_path
        from imageforge.wizard import SetupWizard
        env = {"IMAGEFORGE_CONFIG_DIR": str(Path(self._tmp.name) / "cfg"),
               "IMAGEFORGE_DATA_DIR": str(Path(self._tmp.name) / "data")}
        with mock.patch.dict(os.environ, env):
            app = gui.ImageForgeApp(self.root, load_config())
            probes = {"llama": lambda url: {"ok": True, "message": "L ok"},
                      "comfy": lambda url: {"ok": True, "message": "C ok"}}
            wiz = SetupWizard(self.root, app, first_run=True, probes=probes)
            wiz.layout_var.set("remote")
            wiz.next()                              # -> connect
            wiz.comfy_var.set("192.168.1.20")
            wiz.test("comfy")
            for _ in range(50):                     # let the tests finish
                self.root.update()
                if all(wiz.results.values()):
                    break
                self.root.after(20)
            self.assertEqual(wiz.comfy_var.get(), "http://192.168.1.20:8188")
            self.assertEqual(wiz.comfy_result.get(), "C ok")
            with mock.patch.object(messagebox, "askyesno", return_value=True):
                wiz.next()                          # -> names
            self.assertEqual(wiz.step, 2)
            self.assertIn("192.168.1.20", wiz.worker_hint.get())
            wiz.worker_var.set("Tower")
            wiz.next()                              # save
            data = json.loads(user_config_path().read_text())
            self.assertEqual(data["comfy"]["url"], "http://192.168.1.20:8188")
            self.assertEqual(data["machines"],
                             {"controller": None, "worker": "Tower"})
            self.assertEqual(app.comfy_title.get(), "Tower (ComfyUI)")
            self.assertEqual(app.llama_title.get(),
                             "This computer (llama.cpp)")

    def test_helpers(self):
        from imageforge.gui import short_gpu, short_model
        self.assertEqual(short_gpu("cuda:0 NVIDIA GeForce RTX 2060 SUPER : "
                                   "cudaMallocAsync"),
                         "NVIDIA GeForce RTX 2060 SUPER")
        self.assertEqual(short_model("/m/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-"
                                     "00002.gguf"), "Qwen4-35B-A3B-UD-Q4_K_XL")


if __name__ == "__main__":
    unittest.main()
