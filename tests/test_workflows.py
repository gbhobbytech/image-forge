import copy
import json
import unittest

from imageforge.workflows import (CAPABILITIES, WorkflowError,
                                  WorkflowRegistry, WorkflowTemplate,
                                  build_template, canvas_to_api,
                                  detect_format, validate_api)

from .helpers import ROOT, canvas, object_info, registry


class CanvasConversionTests(unittest.TestCase):
    def test_detects_formats(self):
        self.assertEqual(detect_format(canvas("SDXL_Base_TXT2IMG_v1.json")),
                         "canvas")
        api = canvas_to_api(canvas("SDXL_Base_TXT2IMG_v1.json"),
                            object_info())
        self.assertEqual(detect_format(api), "api")
        tpl = json.loads((ROOT / "workflows" /
                          "sdxl_base_txt2img.template.json").read_text())
        self.assertEqual(detect_format(tpl), "template")
        with self.assertRaises(WorkflowError):
            detect_format({"foo": 1})

    def test_txt2img_widgets_mapped_by_name(self):
        api = canvas_to_api(canvas("SDXL_Base_TXT2IMG_v1.json"),
                            object_info())
        ks = api["5"]["inputs"]
        # widgets_values [42, "fixed", 24, 6.5, ...]: the "fixed" control
        # value must be skipped, not mapped to steps.
        self.assertEqual((ks["seed"], ks["steps"], ks["cfg"]), (42, 24, 6.5))
        self.assertEqual((ks["sampler_name"], ks["scheduler"],
                          ks["denoise"]), ("dpmpp_2m", "karras", 1.0))
        self.assertEqual(ks["positive"], ["2", 0])
        self.assertEqual(ks["latent_image"], ["4", 0])
        self.assertEqual(api["1"]["inputs"]["ckpt_name"],
                         "sd_xl_base_1.0.safetensors")
        self.assertEqual(api["4"]["inputs"],
                         {"width": 768, "height": 768, "batch_size": 1})

    def test_img2img_graph(self):
        api = canvas_to_api(canvas("SDXL_Base_IMG2IMG_v1.json"),
                            object_info())
        self.assertEqual(api["9"]["inputs"]["image"], ["4", 0])
        self.assertEqual(api["8"]["inputs"]["pixels"], ["9", 0])
        self.assertEqual(api["9"]["inputs"]["crop"], "center")
        self.assertEqual(api["5"]["inputs"]["denoise"], 0.45)

    def test_unknown_node_rejected(self):
        c = canvas("SDXL_Base_TXT2IMG_v1.json")
        c["nodes"][0]["type"] = "NotInstalledNode"
        with self.assertRaises(WorkflowError):
            canvas_to_api(c, object_info())

    def test_committed_templates_match_source_canvases(self):
        for kind, src in (("txt2img", "SDXL_Base_TXT2IMG_v1.json"),
                          ("img2img", "SDXL_Base_IMG2IMG_v1.json")):
            built = build_template(canvas(src), object_info(),
                                   name="x", kind=kind)
            committed = json.loads((ROOT / "workflows" /
                                    f"sdxl_base_{kind}.template.json"
                                    ).read_text())
            self.assertEqual(built["workflow"], committed["workflow"])
            self.assertEqual(built["parameters"], committed["parameters"])


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.oi = object_info()
        self.tpl = WorkflowTemplate.load(
            ROOT / "workflows" / "sdxl_base_txt2img.template.json")

    def test_template_valid(self):
        self.assertEqual(validate_api(self.tpl.build({}), self.oi), [])

    def test_negative_seed_rejected(self):
        # The failure seen in the original run (seed -1).
        problems = validate_api(self.tpl.build({"seed": -1}), self.oi)
        self.assertTrue(any("below the minimum" in p for p in problems))

    def test_unknown_checkpoint_rejected(self):
        api = self.tpl.build({})
        api["1"]["inputs"]["ckpt_name"] = "invented_model.safetensors"
        problems = validate_api(api, self.oi)
        self.assertTrue(any("not available" in p for p in problems))

    def test_bad_link_rejected(self):
        api = self.tpl.build({})
        api["5"]["inputs"]["positive"] = ["1", 0]   # MODEL, not CONDITIONING
        problems = validate_api(api, self.oi)
        self.assertTrue(any("expects CONDITIONING" in p for p in problems))

    def test_unknown_parameter_rejected(self):
        with self.assertRaises(WorkflowError):
            self.tpl.build({"sead": 5})

    def test_build_substitutes_without_mutating_template(self):
        before = copy.deepcopy(self.tpl.workflow)
        api = self.tpl.build({"positive_prompt": "a fox", "seed": 7,
                              "width": 832, "cfg": 5})
        self.assertEqual(api["2"]["inputs"]["text"], "a fox")
        self.assertEqual(api["5"]["inputs"]["seed"], 7)
        self.assertEqual(api["4"]["inputs"]["width"], 832)
        self.assertIsInstance(api["5"]["inputs"]["cfg"], float)
        self.assertEqual(self.tpl.workflow, before)

    def test_img2img_requires_source(self):
        tpl = WorkflowTemplate.load(
            ROOT / "workflows" / "sdxl_base_img2img.template.json")
        with self.assertRaises(WorkflowError):
            tpl.build({})
        api = tpl.build({"source_image": "imageforge/x.png"})
        self.assertEqual(api["4"]["inputs"]["image"], "imageforge/x.png")
        self.assertEqual(validate_api(api, self.oi,
                                      skip_values=tpl.runtime_skip()), [])


class RegistryTests(unittest.TestCase):
    def test_select_by_capability(self):
        reg = registry()
        self.assertEqual(reg.select("txt2img").name, "sdxl_base_txt2img")
        self.assertEqual(reg.select("img2img").name, "sdxl_base_img2img")
        self.assertIsNone(reg.select("inpaint"))
        self.assertEqual(reg.capabilities(), {"txt2img", "img2img"})

    def test_unavailable_template_excluded(self):
        reg = registry()
        oi = object_info()
        del oi["ImageScale"]
        problems = reg.validate(oi)
        self.assertIn("sdxl_base_img2img", problems)
        self.assertIsNone(reg.select("img2img"))
        self.assertEqual(reg.select("txt2img").name, "sdxl_base_txt2img")

    def _future_template(self, caps, extra_params):
        data = json.loads((ROOT / "workflows" /
                           "sdxl_base_img2img.template.json").read_text())
        data["name"] = "future"
        data["capabilities"] = caps
        data["parameters"].update(extra_params)
        return data

    def test_capability_requirements_enforced(self):
        # An inpaint template must expose a mask parameter.
        with self.assertRaises(WorkflowError):
            WorkflowTemplate.from_dict(self._future_template(["inpaint"], {}))

    def test_future_capability_template_loads(self):
        data = self._future_template(["inpaint"], {"mask_image": {
            "type": "mask", "targets": [["4", "image"]], "default": None}})
        tpl = WorkflowTemplate.from_dict(data)
        self.assertIn("mask_image", tpl.image_parameters)
        reg = WorkflowRegistry([tpl])
        self.assertEqual(reg.select("inpaint").name, "future")

    def test_every_capability_is_described(self):
        for cap, spec in CAPABILITIES.items():
            self.assertIn("params", spec)
            self.assertIn("source_image", spec)
            self.assertIn("mask", spec)


if __name__ == "__main__":
    unittest.main()
