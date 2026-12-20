"""Image sizes, starting image (baseline candidate) and live streaming."""

import json
import random
import tempfile
import threading
import unittest
from pathlib import Path

from imageforge import orchestrator as O
from imageforge import sizes
from imageforge.creative import CreativeError
from imageforge.llama_client import LlamaCancelled, LlamaClient, LlamaError
from imageforge.orchestrator import Orchestrator

from .helpers import (FakeComfy, FakeDirector, FakeLlama, config, evaluation,
                      refinement, registry)

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None

CRIT = ["a red car", "a workshop"]
GOOD = evaluation(CRIT, scores=9, verdict="accept")


class SizeTests(unittest.TestCase):
    def test_presets(self):
        self.assertEqual(sizes.preset_size("fast", "1:1"), (768, 768))
        self.assertEqual(sizes.preset_size("standard", "16:9"), (1344, 768))
        self.assertEqual(sizes.preset_size("standard", "16:9", "portrait"),
                         (768, 1344))
        self.assertEqual(sizes.preset_size("high", "1:1", "portrait"),
                         (1216, 1216))
        for q in sizes.QUALITIES:
            for a in sizes.ASPECTS:
                w, h = sizes.preset_size(q, a)
                self.assertEqual((w % 32, h % 32), (0, 0))
                self.assertGreaterEqual(w, h)
        with self.assertRaises(ValueError):
            sizes.preset_size("ultra", "1:1")

    def test_quality_tiers_grow(self):
        for a in sizes.ASPECTS:
            px = [sizes.preset_size(q, a)[0] * sizes.preset_size(q, a)[1]
                  for q in sizes.QUALITIES]
            self.assertEqual(px, sorted(px))

    def test_resolve_size_explicit_override(self):
        self.assertEqual(sizes.resolve_size({"quality": "standard",
                                             "aspect": "4:3"}), (1152, 896))
        self.assertEqual(sizes.resolve_size({"quality": "standard",
                                             "aspect": "4:3", "width": 640,
                                             "height": 640}), (640, 640))

    def test_nearest_preset(self):
        self.assertEqual(sizes.nearest_preset(4032, 3024, "fast")[:2],
                         ("4:3", "landscape"))
        self.assertEqual(sizes.nearest_preset(1080, 1920, "standard"),
                         ("16:9", "portrait", (768, 1344)))
        self.assertEqual(sizes.nearest_preset(500, 510, "high")[:2],
                         ("1:1", "landscape"))

    def test_crop_fraction(self):
        self.assertAlmostEqual(sizes.crop_fraction(1000, 1000, 768, 768), 0)
        self.assertAlmostEqual(sizes.crop_fraction(2000, 1000, 1000, 1000),
                               0.5)


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.events = []

    def tearDown(self):
        self._tmp.cleanup()

    def make(self, comfy=None, director=None, gen=None, cancel=None,
             **loop):
        cfg = config(self.tmp / "runs", **loop)
        cfg["generation"].update(gen or {})
        self.comfy = comfy or FakeComfy()
        self.director = director or FakeDirector(criteria=CRIT)
        return Orchestrator(cfg, self.comfy, self.director, registry(),
                            on_event=self.events.append, cancel=cancel,
                            rng=random.Random(9))

    def image(self, w, h, name="start.jpg", colour=(200, 40, 40)) -> Path:
        if Image is None:
            self.skipTest("Pillow not installed")
        p = self.tmp / name
        Image.new("RGB", (w, h), colour).save(p)
        return p


class RunSizeTests(Base):
    def test_preset_reaches_both_workflows(self):
        d = FakeDirector(criteria=CRIT, evals=[evaluation(CRIT, scores=7),
                                               GOOD],
                         refines=[refinement("img2img", "sharper", 0.4)])
        self.make(director=d, gen={"quality": "standard", "aspect": "16:9",
                                   "orientation": "portrait"}).run("b")
        t2i, i2i = self.comfy.submitted
        self.assertEqual((t2i["4"]["inputs"]["width"],
                          t2i["4"]["inputs"]["height"]), (768, 1344))
        self.assertEqual((i2i["9"]["inputs"]["width"],
                          i2i["9"]["inputs"]["height"]), (768, 1344))

    def test_default_is_current_fast_square(self):
        self.make().run("b")
        wf = self.comfy.submitted[0]
        self.assertEqual((wf["4"]["inputs"]["width"],
                          wf["4"]["inputs"]["height"]), (768, 768))


class StartImageTests(Base):
    def test_baseline_accepted_without_generating(self):
        src = self.image(900, 600)
        d = FakeDirector(criteria=CRIT, evals=[GOOD])
        r = self.make(director=d).run("b", start_image=src)
        self.assertEqual(r.outcome, O.ACCEPTED)
        self.assertIn("starting image", r.stop_reason)
        self.assertEqual(self.comfy.submitted, [])
        self.assertEqual(r.best_iteration, 0)
        self.assertEqual(r.best_operation, "input")
        self.assertIsNotNone(d.plan_image)          # planner saw the image
        run = Path(r.run_dir)
        self.assertTrue((run / "input.png").exists())
        self.assertEqual((run / "best.png").stat().st_ino,
                         (run / "input.png").stat().st_ino)
        self.assertEqual(r.to_dict()["iterations"], 0)

    def test_fitted_to_nearest_preset(self):
        src = self.image(1080, 1920)                # 9:16 portrait
        self.make(director=FakeDirector(criteria=CRIT, evals=[GOOD]),
                  gen={"quality": "standard"}).run("b", start_image=src)
        ev = next(e for e in self.events if e["type"] == "start_image")
        self.assertEqual(ev["size"], [768, 1344])
        self.assertEqual((ev["aspect"], ev["orientation"]),
                         ("16:9", "portrait"))
        with Image.open(ev["image"]) as im:
            self.assertEqual(im.size, (768, 1344))

    def test_refines_from_baseline(self):
        src = self.image(800, 800)
        d = FakeDirector(criteria=CRIT,
                         evals=[evaluation(CRIT, scores=6),
                                evaluation(CRIT, scores=9, verdict="accept")],
                         refines=[refinement("img2img", "red car, workshop",
                                             denoise=0.5)])
        r = self.make(director=d).run("b", start_image=src)
        self.assertEqual(r.outcome, O.ACCEPTED)
        self.assertEqual(r.best_iteration, 1)
        wf = self.comfy.submitted[0]
        self.assertTrue(wf["4"]["inputs"]["image"].endswith("_it00.png"))
        self.assertEqual(d.refine_kwargs[0]["operations"],
                         ["txt2img", "img2img"])
        self.assertIn("starting image", d.refine_kwargs[0]["best_prompt"])
        self.assertEqual(d.refine_kwargs[0]["tried_prompts"], [])
        self.assertEqual(r.candidates[1].slot, 1)    # input not counted

    def test_baseline_kept_when_generations_are_worse(self):
        src = self.image(800, 800)
        d = FakeDirector(criteria=CRIT, evals=[evaluation(CRIT, scores=8)] +
                         [evaluation(CRIT, scores=4)] * 3)
        r = self.make(director=d).run("b", start_image=src)
        self.assertEqual(r.outcome, O.ITERATION_LIMIT)
        self.assertEqual(r.best_iteration, 0)
        self.assertEqual(len(self.comfy.submitted), 3)

    def test_unreadable_image(self):
        bad = self.tmp / "bad.png"
        bad.write_bytes(b"not an image")
        r = self.make().run("b", start_image=bad)
        self.assertEqual(r.outcome, O.INVALID_INPUT)
        self.assertEqual(self.comfy.submitted, [])

    def test_baseline_evaluation_failure_falls_back_to_img2img(self):
        src = self.image(800, 800)
        d = FakeDirector(criteria=CRIT, evals=[CreativeError("bad"), GOOD])
        r = self.make(director=d).run("b", start_image=src)
        self.assertEqual(r.outcome, O.ACCEPTED)
        wf = self.comfy.submitted[0]
        self.assertEqual(wf["4"]["class_type"], "LoadImage")
        self.assertEqual(wf["2"]["inputs"]["text"],
                         "red car, workshop, warm light")   # plan prompt

    def test_refine_failure_from_baseline(self):
        src = self.image(800, 800)
        d = FakeDirector(criteria=CRIT, evals=[evaluation(CRIT, scores=5),
                                               GOOD],
                         refines=[CreativeError("bad")])
        r = self.make(director=d).run("b", start_image=src)
        self.assertEqual(r.outcome, O.ACCEPTED)
        self.assertEqual(self.comfy.submitted[0]["4"]["class_type"],
                         "LoadImage")

    def test_reuse_best_seed_mode_with_baseline(self):
        src = self.image(800, 800)
        d = FakeDirector(criteria=CRIT, evals=[evaluation(CRIT, scores=5)])
        r = self.make(director=d, gen={"seed_mode": "reuse_best"},
                      max_iterations=1).run("b", start_image=src)
        self.assertIsInstance(r.candidates[1].action.seed, int)


class FakeStream:
    headers = {"Content-Type": "text/event-stream"}
    status_code = 200

    def __init__(self, lines):
        self.lines = lines
        self.closed = False

    def iter_lines(self):
        yield from self.lines

    def close(self):
        self.closed = True


def sse(obj) -> bytes:
    return b"data: " + json.dumps(obj).encode()


class StreamingTests(unittest.TestCase):
    def chunks(self):
        return [sse({"choices": [{"delta": {"reasoning_content": "Hmm, "}}]}),
                b"",
                sse({"choices": [{"delta": {"reasoning_content": "red."}}]}),
                sse({"choices": [{"delta": {"content": '{"a": '}}]}),
                sse({"choices": [{"delta": {"content": "1}"},
                                  "finish_reason": "stop"}],
                     "timings": {"prompt_ms": 500, "predicted_ms": 1500,
                                 "predicted_n": 4}}),
                b"data: [DONE]"]

    def client(self, lines):
        c = LlamaClient("http://x/v1", model="m")
        self.resp = FakeStream(lines)
        c.session.post = lambda *a, **k: self.resp
        return c

    def test_stream_parsed_and_reported(self):
        c = self.client(self.chunks())
        seen = []
        c.on_delta = lambda r, t: seen.append((r, t))
        text, finish = c.chat([], temperature=0, max_tokens=10)
        self.assertEqual((text, finish), ('{"a": 1}', "stop"))
        self.assertEqual(len(seen), 4)
        self.assertEqual(c.total_compute_s, 2.0)
        entry = c.transcript[-1]
        self.assertEqual(entry["reasoning"], "Hmm, red.")
        self.assertEqual(entry["tokens"], 4)
        self.assertTrue(self.resp.closed)

    def test_cancel_mid_stream_closes_connection(self):
        c = self.client(self.chunks())
        ev = threading.Event()
        c.cancel_event = ev
        c.on_delta = lambda r, t: ev.set()
        with self.assertRaises(LlamaCancelled):
            c.chat([], temperature=0, max_tokens=10)
        self.assertTrue(self.resp.closed)
        self.assertFalse(issubclass(LlamaCancelled, LlamaError))

    def test_server_error_chunk(self):
        c = self.client([sse({"error": {"message": "context full"}})])
        with self.assertRaises(LlamaError):
            c.chat([], temperature=0, max_tokens=10)


class OrchestratorStreamTests(Base):
    def test_cancel_during_model_request(self):
        class Cancelling(FakeDirector):
            def evaluate(self, *a, **k):
                raise LlamaCancelled("stop")
        r = self.make(director=Cancelling(criteria=CRIT)).run("b")
        self.assertEqual(r.outcome, O.CANCELLED)
        self.assertIn("evaluate", r.stop_reason)

    def test_live_events_and_saved_reasoning(self):
        class StreamingLlama(FakeLlama):
            on_delta = None
            cancel_event = None
            transcript: list = []

        llama = StreamingLlama()
        llama.transcript = []

        class D(FakeDirector):
            def evaluate(self, *a, **k):
                llama.on_delta("thinking about it", "")
                llama.transcript.append({"reasoning": "thinking about it",
                                         "content": "{}", "tokens": 1,
                                         "finish_reason": "stop",
                                         "wall_s": 0.1, "compute_s": 0.1})
                return super().evaluate(*a, **k)

        r = self.make(director=D(criteria=CRIT, llama=llama,
                                 evals=[GOOD])).run("b")
        types = [e["type"] for e in self.events]
        self.assertIn("model_started", types)
        self.assertIn("model_stream", types)
        self.assertIn("model_finished", types)
        stream = next(e for e in self.events if e["type"] == "model_stream")
        self.assertEqual(stream["role"], "evaluate")
        self.assertEqual(stream["reasoning"], "thinking about it")
        files = list((Path(r.run_dir) / "reasoning").glob("*evaluate*"))
        self.assertEqual(len(files), 1)
        self.assertIn("thinking about it", files[0].read_text())
        # Live-only events are not persisted.
        logged = (Path(r.run_dir) / "events.jsonl").read_text()
        self.assertNotIn("model_stream", logged)


class GuiTests(unittest.TestCase):
    def setUp(self):
        try:
            import tkinter as tk
            self.root = tk.Tk()
            self.root.withdraw()
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"no display: {exc}")
        self._tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.root.destroy()
        self._tmp.cleanup()

    def test_sliders_and_start_image(self):
        from imageforge import gui
        app = gui.ImageForgeApp(self.root, config(Path(self._tmp.name)))
        self.assertIn("768 × 768", app.size_var.get())
        self.assertFalse(app.orient_slider._enabled)     # 1:1
        app.quality_slider._select(1)
        app.aspect_slider._select(2)
        self.assertTrue(app.orient_slider._enabled)
        app.orient_slider._select(1)
        self.assertIn("768 × 1344", app.size_var.get())
        app.seed_mode_slider._select(1)
        app.seed_var.set("1234")
        cfg = app._run_config()
        self.assertEqual((cfg["generation"]["seed_mode"],
                          cfg["generation"]["seed"]), ("fixed", 1234))
        app._set_running(True)
        self.assertFalse(app.seed_mode_slider._enabled)
        app._set_running(False)
        self.assertTrue(app.seed_mode_slider._enabled)
        self.assertEqual((cfg["generation"]["quality"],
                          cfg["generation"]["aspect"],
                          cfg["generation"]["orientation"]),
                         ("standard", "16:9", "portrait"))
        if Image is None:
            return
        p = Path(self._tmp.name) / "photo.jpg"
        Image.new("RGB", (1600, 1200), (10, 120, 200)).save(p)
        app.start_image_path = None
        photo, size = gui.photo_from_file(str(p), gui.PREVIEW_SIZE)
        self.assertEqual(size, (1600, 1200))
        self.assertLessEqual(max(photo.width(), photo.height()),
                             gui.PREVIEW_SIZE)
        app._start_image_size = size
        app.start_image_path = str(p)
        app._size_changed()
        self.assertIn("1152 × 896", app.size_var.get())
        self.assertIn("follows the starting image", app.size_var.get())
        self.assertFalse(app.aspect_slider._enabled)
        app._clear_start_image()
        self.assertTrue(app.aspect_slider._enabled)


if __name__ == "__main__":
    unittest.main()
