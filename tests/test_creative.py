import random
import unittest

from imageforge.creative import (CreativeDirector, CreativeError,
                                 parse_evaluation, prompt_similarity,
                                 score_evaluation)
from imageforge.llama_client import LlamaError, extract_json

from .helpers import evaluation, png

CRITERIA = ["a red car", "a workshop", "warm light"]


class ExtractJsonTests(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(extract_json('{"a": 1}'), {"a": 1})

    def test_fenced_and_prose(self):
        self.assertEqual(extract_json('```json\n{"a": [1, 2]}\n```'),
                         {"a": [1, 2]})
        self.assertEqual(extract_json('Sure! {"a": "}"} trailing'),
                         {"a": "}"})

    def test_invalid(self):
        for bad in ("", "   ", "no json here", '{"a": ', "[1, 2]"):
            with self.assertRaises(LlamaError):
                extract_json(bad)


class EvaluationParsingTests(unittest.TestCase):
    def test_normalises(self):
        data = evaluation(CRITERIA, scores={"brief_adherence": 14,
                                            "composition": "7",
                                            "consistency": -2,
                                            "image_quality": 8.6},
                          defects=[{"description": "extra wheel",
                                    "severity": "catastrophic"},
                                   {"description": "", "severity": "minor"}])
        ev = parse_evaluation(data, CRITERIA)
        self.assertEqual(ev.scores, {"brief_adherence": 10, "composition": 7,
                                     "consistency": 0, "image_quality": 9})
        self.assertEqual(ev.defects, [{"description": "extra wheel",
                                       "severity": "major"}])

    def test_missing_criteria_count_as_unmet(self):
        data = evaluation(CRITERIA)
        data["criteria"] = data["criteria"][:1]
        ev = parse_evaluation(data, CRITERIA)
        self.assertEqual(ev.criteria_met, 1)
        self.assertEqual(ev.unmet, ["a workshop", "warm light"])

    def test_missing_scores_rejected(self):
        data = evaluation(CRITERIA)
        del data["scores"]["composition"]
        with self.assertRaises(CreativeError):
            parse_evaluation(data, CRITERIA)
        with self.assertRaises(CreativeError):
            parse_evaluation({"verdict": "accept"}, CRITERIA)

    def test_invalid_verdict_defaults_to_refine(self):
        data = evaluation(CRITERIA, verdict="maybe")
        self.assertEqual(parse_evaluation(data, CRITERIA).verdict, "refine")

    def test_scoring_penalties(self):
        ev = parse_evaluation(evaluation(CRITERIA, scores=8), CRITERIA)
        self.assertEqual(score_evaluation(ev), 8.0)
        ev = parse_evaluation(evaluation(
            CRITERIA, scores=8, met=[True, False, True],
            defects=[{"description": "a", "severity": "major"},
                     {"description": "b", "severity": "critical"}]),
            CRITERIA)
        self.assertAlmostEqual(score_evaluation(ev), 8 - 0.5 - 1.5 - 0.4)


class SimilarityTests(unittest.TestCase):
    def test_similarity(self):
        self.assertEqual(prompt_similarity("A red car, sunset",
                                           "a RED car sunset!"), 1.0)
        self.assertLess(prompt_similarity("red car at sunset",
                                          "blue boat at dawn"), 0.5)


class FakeChatLlama:
    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def chat_json(self, system, user, *, schema, images=None,
                  temperature=0.2, max_tokens=2048):
        self.requests.append({"system": system, "user": user,
                              "schema": schema, "images": images})
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


class DirectorTests(unittest.TestCase):
    def test_plan_keeps_user_criteria(self):
        llama = FakeChatLlama([{"interpretation": "x",
                                "acceptance_criteria": ["model one"],
                                "positive_prompt": '"red car, barn"',
                                "negative_prompt": "blur"}])
        plan = CreativeDirector(llama).plan("brief", ["user one"])
        self.assertEqual(plan.criteria, ["user one"])
        self.assertEqual(plan.positive_prompt, "red car, barn")

    def test_plan_empty_prompt_rejected(self):
        llama = FakeChatLlama([{"interpretation": "x",
                                "acceptance_criteria": ["c"],
                                "positive_prompt": "  ",
                                "negative_prompt": ""}])
        with self.assertRaises(CreativeError):
            CreativeDirector(llama).plan("brief")

    def test_transport_error_becomes_creative_error(self):
        llama = FakeChatLlama([LlamaError("timeout")])
        with self.assertRaises(CreativeError):
            CreativeDirector(llama).evaluate(png(), "b", CRITERIA, "p")

    def test_evaluation_request_is_compact(self):
        llama = FakeChatLlama([evaluation(CRITERIA)])
        CreativeDirector(llama).evaluate(png(), "b" * 10000, CRITERIA, "p")
        req = llama.requests[0]
        self.assertEqual(len(req["images"]), 1)
        self.assertLess(len(req["user"]), 4500)   # brief is clipped
        self.assertEqual(req["schema"]["properties"]["criteria"]["minItems"],
                         3)

    def test_compare_maps_randomised_order(self):
        for seed in range(6):
            rng = random.Random(seed)
            new_first = random.Random(seed).random() < 0.5
            # The model always prefers whichever image shows the new one.
            answer = "A" if new_first else "B"
            llama = FakeChatLlama([{"preferred": answer,
                                    "confidence": "high", "reason": "r"}])
            cmp = CreativeDirector(llama, rng=rng).compare(
                png(1), png(2), "b", CRITERIA)
            self.assertTrue(cmp.new_is_better)
            imgs = llama.requests[0]["images"]
            self.assertEqual(imgs[0], png(2) if new_first else png(1))

    def test_compare_equal(self):
        llama = FakeChatLlama([{"preferred": "equal", "confidence": "low",
                                "reason": "r"}])
        cmp = CreativeDirector(llama).compare(png(1), png(2), "b", CRITERIA)
        self.assertIsNone(cmp.new_is_better)

    def test_refine_lists_met_criteria_to_keep(self):
        ev = parse_evaluation(evaluation(CRITERIA, met=[True, False, True]),
                              CRITERIA)
        llama = FakeChatLlama([{"decision": "txt2img", "rationale": "r",
                                "positive_prompt": "p",
                                "negative_prompt": "", "denoise": 0,
                                "expected_improvement": ""}])
        CreativeDirector(llama).refine(
            "b", CRITERIA, best_prompt="p", best_operation="txt2img",
            best_eval=ev, latest_note="", tried_prompts=["p"], remaining=2,
            operations=["txt2img", "img2img"])
        user = llama.requests[0]["user"]
        keep = user.split("(keep these):")[1].split("BEST IMAGE")[0]
        self.assertIn("a red car", keep)
        self.assertIn("warm light", keep)
        self.assertNotIn("a workshop", keep)

    def test_refine_only_offers_given_operations(self):
        llama = FakeChatLlama([{"decision": "img2img", "rationale": "r",
                                "positive_prompt": "p",
                                "negative_prompt": "", "denoise": 0.4,
                                "expected_improvement": ""}])
        with self.assertRaises(CreativeError):
            CreativeDirector(llama).refine(
                "b", CRITERIA, best_prompt="p", best_operation="txt2img",
                best_eval=None, latest_note="", tried_prompts=[],
                remaining=2, operations=["txt2img"])
        schema = llama.requests[0]["schema"]
        self.assertEqual(schema["properties"]["decision"]["enum"],
                         ["txt2img", "stop"])
        self.assertNotIn('"img2img"', llama.requests[0]["system"])


if __name__ == "__main__":
    unittest.main()
