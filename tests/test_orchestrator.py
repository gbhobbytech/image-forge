import json
import random
import tempfile
import threading
import unittest
from pathlib import Path

from imageforge import orchestrator as O
from imageforge.creative import CreativeError
from imageforge.orchestrator import Orchestrator

from .helpers import (FakeComfy, FakeDirector, FakeLlama, config, evaluation,
                      refinement, registry)

CRIT = ["a red car", "a workshop"]
GOOD = evaluation(CRIT, scores=9, verdict="accept")


def seeds_of(comfy):
    return [w["5"]["inputs"]["seed"] for w in comfy.submitted]


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.events = []

    def tearDown(self):
        self._tmp.cleanup()

    def make(self, comfy=None, director=None, cancel=None, gen=None,
             **loop):
        cfg = config(self.tmp, **loop)
        cfg["generation"].update(gen or {})
        self.comfy = comfy or FakeComfy()
        self.director = director or FakeDirector(criteria=CRIT)
        return Orchestrator(cfg, self.comfy, self.director, registry(),
                            on_event=self.events.append, cancel=cancel,
                            rng=random.Random(1234))

    def types(self):
        return [e["type"] for e in self.events]


class LoopTests(Base):
    def test_accepts_first_image(self):
        r = self.make(director=FakeDirector(criteria=CRIT, evals=[GOOD])) \
            .run("a red car outside a workshop")
        self.assertEqual(r.outcome, O.ACCEPTED)
        self.assertEqual(len(r.candidates), 1)
        self.assertEqual(r.best_iteration, 1)
        self.assertTrue(Path(r.best_image).exists())
        self.assertNotIn("refine", self.director.calls)
        saved = json.loads((Path(r.run_dir) / "result.json").read_text())
        self.assertEqual(saved["outcome"], "accepted")
        for name in ("state.json", "events.jsonl", "plan.json", "run.log",
                     "iter01.png", "iter01.json", "iter01.workflow.json"):
            self.assertTrue((Path(r.run_dir) / name).exists(), name)

    def test_iteration_limit_respected(self):
        r = self.make(max_iterations=3).run("brief")
        self.assertEqual(r.outcome, O.ITERATION_LIMIT)
        self.assertEqual(len(self.comfy.submitted), 3)
        self.assertEqual(self.director.calls.count("refine"), 2)

    def test_default_limit_is_three(self):
        self.make()
        self.assertEqual(self.make().max_iterations, 3)

    def test_inferior_newer_image_not_accepted_as_best(self):
        d = FakeDirector(criteria=CRIT, evals=[
            evaluation(CRIT, scores=8), evaluation(CRIT, scores=5),
            evaluation(CRIT, scores=6)])
        r = self.make(director=d).run("brief")
        self.assertEqual(r.best_iteration, 1)
        self.assertNotIn("compare", d.calls)   # gap >= margin: no pairwise
        self.assertEqual(self.types().count("best_retained"), 2)
        # The best file is the first image, not the newest.
        self.assertEqual(Path(r.best_image).read_bytes(),
                         Path(r.candidates[0].image_path).read_bytes())

    def test_pairwise_decides_close_scores(self):
        d = FakeDirector(criteria=CRIT,
                         evals=[evaluation(CRIT, scores=7),
                                evaluation(CRIT, scores=7),
                                evaluation(CRIT, scores=7)],
                         compares=[False, True])
        r = self.make(director=d).run("brief")
        self.assertEqual(d.calls.count("compare"), 2)
        self.assertEqual(r.best_iteration, 3)

    def test_equal_comparison_keeps_existing_best(self):
        d = FakeDirector(criteria=CRIT,
                         evals=[evaluation(CRIT, scores=7),
                                evaluation(CRIT, scores=7)],
                         compares=[None])
        r = self.make(director=d, max_iterations=2).run("brief")
        self.assertEqual(r.best_iteration, 1)

    def test_comparison_failure_falls_back_to_score(self):
        d = FakeDirector(criteria=CRIT,
                         evals=[evaluation(CRIT, scores=7),
                                evaluation(CRIT, scores=8)],
                         compares=[CreativeError("garbage")])
        r = self.make(director=d, max_iterations=2).run("brief")
        self.assertEqual(r.best_iteration, 2)   # +1.0 >= min_improvement

    def test_img2img_refinement_uses_best_image(self):
        d = FakeDirector(criteria=CRIT,
                         evals=[evaluation(CRIT, scores=7), GOOD],
                         refines=[refinement("img2img", "sharper red car",
                                             denoise=0.95)])
        r = self.make(director=d).run("brief")
        self.assertEqual(r.outcome, O.ACCEPTED)
        wf = self.comfy.submitted[1]
        self.assertEqual(wf["4"]["class_type"], "LoadImage")
        self.assertTrue(wf["4"]["inputs"]["image"].startswith("imageforge/"))
        self.assertEqual(wf["5"]["inputs"]["denoise"], 0.7)   # clamped
        self.assertEqual(len(self.comfy.uploads), 1)
        self.assertEqual(r.candidates[1].action.source_iteration, 1)
        self.assertEqual(r.best_operation, "img2img")
        self.assertEqual(r.best_template, "sdxl_base_img2img")
        # img2img was offered once an image existed
        self.assertEqual(d.refine_kwargs[0]["operations"],
                         ["txt2img", "img2img"])

    def test_refinement_stop(self):
        d = FakeDirector(criteria=CRIT, refines=[refinement("stop")])
        r = self.make(director=d).run("brief")
        self.assertEqual(r.outcome, O.NO_IMPROVEMENT)
        self.assertEqual(len(self.comfy.submitted), 1)

    def test_acceptance_requires_all_criteria_and_score(self):
        d = FakeDirector(criteria=CRIT, evals=[
            evaluation(CRIT, scores=9, verdict="accept", met=[True, False])])
        r = self.make(director=d, max_iterations=1).run("brief")
        self.assertEqual(r.outcome, O.ITERATION_LIMIT)
        d = FakeDirector(criteria=CRIT, evals=[
            evaluation(CRIT, scores=9, verdict="accept",
                       defects=[{"description": "x", "severity": "major"}])])
        r = self.make(director=d, max_iterations=1).run("brief")
        self.assertEqual(r.outcome, O.ITERATION_LIMIT)

    def test_context_given_to_refine_is_bounded(self):
        d = FakeDirector(criteria=CRIT)
        self.make(director=d, max_iterations=8).run("brief")
        for kw in d.refine_kwargs:
            self.assertLessEqual(len(kw["tried_prompts"]), 8)
            self.assertNotIn("history", kw)


class SafeguardTests(Base):
    def test_all_generations_fail_without_crashing(self):
        comfy = FakeComfy(fail=[True] * 10)
        r = self.make(comfy=comfy, max_consecutive_failures=5).run("brief")
        self.assertEqual(r.outcome, O.ITERATION_LIMIT)
        self.assertIsNone(r.best_iteration)
        self.assertIsNone(r.best_image)
        self.assertEqual(len(comfy.submitted), 3)
        self.assertTrue(all(c.error for c in r.candidates))

    def test_consecutive_failure_limit(self):
        comfy = FakeComfy(fail=[True, True, True])
        r = self.make(comfy=comfy).run("brief")
        self.assertEqual(r.outcome, O.TOO_MANY_FAILURES)
        self.assertEqual(len(comfy.submitted), 2)

    def test_recovers_after_one_failure(self):
        comfy = FakeComfy(fail=[True, False])
        d = FakeDirector(criteria=CRIT, evals=[GOOD])
        r = self.make(comfy=comfy, director=d).run("brief")
        self.assertEqual(r.outcome, O.ACCEPTED)
        self.assertEqual(r.best_iteration, 2)

    def test_invalid_evaluations(self):
        d = FakeDirector(criteria=CRIT, evals=[CreativeError("bad json"),
                                               CreativeError("bad json")])
        r = self.make(director=d).run("brief")
        self.assertEqual(r.outcome, O.TOO_MANY_FAILURES)
        # The unevaluated image is still kept rather than lost.
        self.assertEqual(r.best_iteration, 1)
        self.assertIsNone(r.best_score)

    def test_evaluated_candidate_replaces_unevaluated_best(self):
        d = FakeDirector(criteria=CRIT, evals=[CreativeError("bad"),
                                               evaluation(CRIT, scores=3)])
        r = self.make(director=d, max_iterations=2).run("brief")
        self.assertEqual(r.best_iteration, 2)

    def test_planning_failure_falls_back(self):
        d = FakeDirector(plan_error=True, evals=[evaluation(
            ["x"], scores=9, verdict="accept")])
        r = self.make(director=d).run("a lighthouse in fog")
        self.assertEqual(r.outcome, O.ACCEPTED)
        self.assertEqual(self.comfy.submitted[0]["2"]["inputs"]["text"],
                         "a lighthouse in fog")

    def test_refinement_failure_varies_seed(self):
        d = FakeDirector(criteria=CRIT, refines=[CreativeError("x"),
                                                 refinement("stop")])
        r = self.make(director=d).run("brief")
        self.assertEqual(len(self.comfy.submitted), 2)
        a, b = r.candidates[0].action, r.candidates[1].action
        self.assertEqual(a.positive, b.positive)
        self.assertNotEqual(a.seed, b.seed)

    def test_repetitive_prompt_reasked_then_stalls(self):
        same = "red car, workshop, warm light"
        d = FakeDirector(criteria=CRIT,
                         refines=[refinement("txt2img", same)] * 6)
        r = self.make(director=d, max_iterations=6).run("brief")
        self.assertEqual(r.outcome, O.STALLED)
        # Each refinement step asked twice before accepting a repeat.
        self.assertTrue(d.refine_kwargs[1]["avoid_note"])
        self.assertLess(len(self.comfy.submitted), 6)

    def test_service_unavailable(self):
        r = self.make(comfy=FakeComfy(healthy=False)).run("brief")
        self.assertEqual(r.outcome, O.WORKER_UNAVAILABLE)
        r = self.make(director=FakeDirector(
            llama=FakeLlama(healthy=False))).run("brief")
        self.assertEqual(r.outcome, O.MODEL_UNAVAILABLE)
        r = self.make(director=FakeDirector(
            llama=FakeLlama(vision=False))).run("brief")
        self.assertEqual(r.outcome, O.MODEL_UNAVAILABLE)

    def test_cancel(self):
        cancel = threading.Event()
        cancel.set()
        r = self.make(cancel=cancel).run("brief")
        self.assertEqual(r.outcome, O.CANCELLED)
        self.assertEqual(self.comfy.submitted, [])

    def test_unexpected_exception_is_contained(self):
        class Boom(FakeDirector):
            def evaluate(self, *a, **k):
                raise ZeroDivisionError("boom")
        r = self.make(director=Boom(criteria=CRIT)).run("brief")
        self.assertEqual(r.outcome, O.ERROR)
        self.assertEqual(r.best_iteration, None)
        self.assertTrue((Path(r.run_dir) / "result.json").exists())


class SeedTests(Base):
    def test_distinct_seeds_by_default(self):
        r = self.make(max_iterations=5).run("brief")
        seeds = seeds_of(self.comfy)
        self.assertEqual(len(seeds), 5)
        self.assertEqual(len(set(seeds)), 5)
        for s in seeds:
            self.assertIsInstance(s, int)
            self.assertTrue(0 <= s <= 2**32 - 1)
        for c in r.candidates:
            self.assertEqual(c.seed_submitted, c.action.seed)
            self.assertTrue(c.seed_confirmed)

    def test_distinct_seeds_even_with_same_prompt(self):
        same = "red car, workshop"
        d = FakeDirector(criteria=CRIT,
                         refines=[CreativeError("x")] * 4)
        self.make(director=d, max_iterations=4).run("brief", initial_prompt=same)
        seeds = seeds_of(self.comfy)
        self.assertEqual(len(set(seeds)), 4)
        self.assertEqual({w["2"]["inputs"]["text"]
                          for w in self.comfy.submitted}, {same})

    def test_failure_retries_get_new_seed(self):
        comfy = FakeComfy(fail=[True, False])
        self.make(comfy=comfy, max_iterations=2).run("brief")
        s = seeds_of(comfy)
        self.assertNotEqual(s[0], s[1])

    def test_configured_seed_starts_unique_sequence(self):
        self.make(gen={"seed": 42}).run("brief")
        s = seeds_of(self.comfy)
        self.assertEqual(s[0], 42)
        self.assertEqual(len(set(s)), 3)

    def test_fixed_seed_mode_reuses_seed(self):
        d = FakeDirector(criteria=CRIT)   # distinct prompts each refinement
        self.make(director=d, gen={"seed": 7, "seed_mode": "fixed"}) \
            .run("brief")
        self.assertEqual(seeds_of(self.comfy), [7, 7, 7])

    def test_fixed_seed_never_repeats_identical_request(self):
        same = "red car, workshop"
        d = FakeDirector(criteria=CRIT, refines=[CreativeError("x")] * 3)
        self.make(director=d, gen={"seed": 7, "seed_mode": "fixed"}) \
            .run("brief", initial_prompt=same)
        s = seeds_of(self.comfy)
        self.assertEqual(s[0], 7)
        self.assertEqual(len(set(s)), 3)

    def test_reuse_best_seed_mode(self):
        d = FakeDirector(criteria=CRIT)
        self.make(director=d, gen={"seed_mode": "reuse_best"}).run("brief")
        s = seeds_of(self.comfy)
        self.assertEqual(s[0], s[1])
        self.assertEqual(s[1], s[2])

    def test_duplicate_image_not_counted(self):
        # Second output has identical pixels to the first (e.g. cached).
        comfy = FakeComfy(pixels=[1, 1, 2, 3], cached=[False, True])
        r = self.make(comfy=comfy).run("brief")
        self.assertEqual(len(comfy.submitted), 4)
        dup = r.candidates[1]
        self.assertFalse(dup.counted)
        self.assertEqual(dup.duplicate_of, 1)
        self.assertTrue(dup.sampler_cached)
        self.assertIsNone(dup.evaluation)
        self.assertEqual(sum(c.counted for c in r.candidates), 3)
        self.assertEqual(self.director.calls.count("evaluate"), 3)
        self.assertEqual(r.to_dict()["iterations"], 3)
        self.assertNotEqual(r.best_iteration, 2)
        s = seeds_of(comfy)
        self.assertEqual(len(set(s)), 4)

    def test_duplicates_are_bounded(self):
        comfy = FakeComfy(pixels=[5] * 10)
        r = self.make(comfy=comfy, max_duplicate_retries=2).run("brief")
        self.assertEqual(r.outcome, O.DUPLICATE_OUTPUTS)
        self.assertEqual(len(comfy.submitted), 4)   # 1 + 3 duplicates
        self.assertEqual(r.best_iteration, 1)


if __name__ == "__main__":
    unittest.main()
