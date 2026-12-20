import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from imageforge import cli
from imageforge.config import load_config
from imageforge.imaging import embedded_input, pixel_hash, png_text

from .helpers import png


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, data) -> Path:
        p = Path(self._tmp.name) / "config.json"
        p.write_text(json.dumps(data))
        return p

    def test_defaults_load_without_settings(self):
        cfg = load_config()
        self.assertIsNone(cfg["_config_path"])      # first run
        self.assertEqual(cfg["loop"]["max_iterations"], 3)
        self.assertEqual(cfg["generation"]["seed_mode"], "unique")
        self.assertEqual(cfg["comfy"]["url"], "http://127.0.0.1:8188")
        self.assertTrue(cfg["workflows"]["paths"])
        self.assertTrue(all(Path(p).exists()
                            for p in cfg["workflows"]["paths"]))

    def test_partial_config_merges_defaults(self):
        cfg = load_config(self.write({"loop": {"max_iterations": 5}}))
        self.assertEqual(cfg["loop"]["max_iterations"], 5)
        self.assertEqual(cfg["loop"]["accept_score"], 8.0)
        self.assertTrue(cfg["output_dir"].endswith("runs"))

    def test_invalid_values_rejected(self):
        for bad in ({"loop": {"max_iterations": 0}},
                    {"generation": {"seed": -1}},
                    {"generation": {"seed_mode": "fixed"}},
                    {"generation": {"width": 1001}},
                    {"generation": {"denoise_min": 0.8,
                                    "denoise_max": 0.5}}):
            with self.assertRaises(ValueError, msg=bad):
                load_config(self.write(bad))


class CliTests(unittest.TestCase):
    def test_empty_brief_is_usage_error(self):
        self.assertEqual(cli.main(["run", "--brief", "  "]), 2)

    def test_missing_brief_file(self):
        self.assertEqual(cli.main(["--brief-file", "/nonexistent/x.txt"]), 2)

    def test_workflows_listing(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(cli.main(["workflows", "--json"]), 0)
        names = [t["name"] for t in json.loads(out.getvalue())["templates"]]
        self.assertEqual(names, ["sdxl_base_img2img", "sdxl_base_txt2img"])


class ImagingTests(unittest.TestCase):
    def test_pixel_hash_ignores_metadata(self):
        a = png(1, {"prompt": '{"5": {"inputs": {"seed": 1}}}'})
        b = png(1, {"prompt": '{"5": {"inputs": {"seed": 2}}}'})
        self.assertNotEqual(a, b)
        self.assertEqual(pixel_hash(a), pixel_hash(b))
        self.assertNotEqual(pixel_hash(png(1)), pixel_hash(png(2)))

    def test_stdlib_fallback_matches_behaviour(self):
        from imageforge import imaging
        a, b = png(3, {"x": "1"}), png(3, {"x": "2"})
        self.assertEqual(imaging._png_data_hash(a), imaging._png_data_hash(b))
        self.assertNotEqual(imaging._png_data_hash(a),
                            imaging._png_data_hash(png(4)))

    def test_embedded_seed(self):
        data = png(1, {"prompt": json.dumps(
            {"5": {"inputs": {"seed": 123}}})})
        self.assertEqual(png_text(data)["prompt"][:5], '{"5":')
        self.assertEqual(embedded_input(data, "5", "seed"), 123)
        self.assertIsNone(embedded_input(png(1), "5", "seed"))


if __name__ == "__main__":
    unittest.main()
