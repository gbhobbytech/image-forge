"""Per-user settings, migration, display names, setup and memory release."""

import json
import os
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from imageforge import config as config_mod
from imageforge.config import (display_names, host_label, load_config,
                               migrate_legacy_config, save_settings)
from imageforge.onboarding import (LAYOUT_LOCAL, LAYOUT_REMOTE,
                                   SetupChoices, describe_comfy,
                                   describe_llama, interactive_setup,
                                   normalise_url)
from imageforge.orchestrator import Orchestrator
from imageforge.paths import user_config_path, user_workflows_dir

from .helpers import ROOT, FakeComfy, FakeDirector, config, registry


class IsolatedSettings(unittest.TestCase):
    """Each test gets empty per-user config and data folders."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self._env = mock.patch.dict(os.environ, {
            "IMAGEFORGE_CONFIG_DIR": str(self.tmp / "config"),
            "IMAGEFORGE_DATA_DIR": str(self.tmp / "data")})
        self._env.start()

    def tearDown(self):
        self._env.stop()
        self._tmp.cleanup()


class NormaliseUrlTests(unittest.TestCase):
    def test_bare_addresses_get_scheme_port_and_path(self):
        self.assertEqual(normalise_url("192.168.1.20", "comfy"),
                         "http://192.168.1.20:8188")
        self.assertEqual(normalise_url("192.168.1.20", "llama"),
                         "http://192.168.1.20:8080/v1")
        self.assertEqual(normalise_url("gpu-box:9000", "llama"),
                         "http://gpu-box:9000/v1")
        self.assertEqual(normalise_url(" https://x.lan/ ", "comfy"),
                         "https://x.lan:8188")
        self.assertEqual(normalise_url("http://h:8080/v1/", "llama"),
                         "http://h:8080/v1")
        self.assertEqual(normalise_url("http://[::1]:8188", "comfy"),
                         "http://[::1]:8188")

    def test_unusable_input_rejected(self):
        for bad in ("", "   ", "ftp://host", "http://", "host:port"):
            with self.assertRaises(ValueError, msg=bad):
                normalise_url(bad, "comfy")


class DisplayNameTests(unittest.TestCase):
    def test_names_default_to_address(self):
        cfg = {"machines": {"controller": None, "worker": ""},
               "llama": {"url": "http://127.0.0.1:8080/v1"},
               "comfy": {"url": "http://192.168.1.20:8188"}}
        self.assertEqual(display_names(cfg),
                         {"controller": "This computer",
                          "worker": "192.168.1.20"})

    def test_given_names_win(self):
        cfg = {"machines": {"controller": "Desk", "worker": " Tower "},
               "llama": {"url": "http://127.0.0.1:8080/v1"},
               "comfy": {"url": "http://10.0.0.5:8188"}}
        self.assertEqual(display_names(cfg),
                         {"controller": "Desk", "worker": "Tower"})

    def test_host_label(self):
        self.assertEqual(host_label("http://localhost:1"), "This computer")
        self.assertEqual(host_label("http://gpu.lan:1"), "gpu.lan")
        self.assertEqual(host_label(None), "Unknown")


class SettingsTests(IsolatedSettings):
    def test_first_run_uses_per_user_defaults(self):
        cfg = load_config()
        self.assertIsNone(cfg["_config_path"])
        self.assertEqual(Path(cfg["output_dir"]),
                         self.tmp / "data" / "runs")
        self.assertEqual(cfg["workflows"]["paths"],
                         [str(ROOT / "workflows")])

    def test_save_merges_and_keeps_other_keys(self):
        save_settings({"loop": {"max_iterations": 5}})
        path = save_settings({"comfy": {"url": "http://10.0.0.5:8188"}})
        self.assertEqual(path, user_config_path())
        data = json.loads(path.read_text())
        self.assertEqual(data, {"loop": {"max_iterations": 5},
                                "comfy": {"url": "http://10.0.0.5:8188"}})
        cfg = load_config()
        self.assertEqual(cfg["_config_path"], str(path.resolve()))
        self.assertEqual(cfg["comfy"]["url"], "http://10.0.0.5:8188")
        self.assertEqual(cfg["comfy"]["gen_timeout"], 600)

    def test_invalid_settings_not_written(self):
        with self.assertRaises(ValueError):
            save_settings({"comfy": {"url": "not a url"}})
        self.assertFalse(user_config_path().exists())

    def test_user_workflows_folder_is_loaded_and_bundled_kept(self):
        user_workflows_dir().mkdir(parents=True)
        cfg = load_config()
        self.assertEqual(cfg["workflows"]["paths"],
                         [str(ROOT / "workflows"), str(user_workflows_dir())])

    def test_old_template_names_still_work(self):
        save_settings({"workflows": {"preferred": {
            "txt2img": "morks_sdxl_txt2img"}}})
        cfg = load_config()
        self.assertEqual(cfg["workflows"]["preferred"]["txt2img"],
                         "sdxl_base_txt2img")


class MigrationTests(IsolatedSettings):
    def legacy(self, data) -> Path:
        p = self.tmp / "legacy" / "config.json"
        p.parent.mkdir()
        p.write_text(json.dumps(data))
        return p

    def test_legacy_config_copied_once_with_absolute_paths(self):
        legacy = self.legacy({
            "machines": {"controller": "Desk", "worker": "Tower"},
            "comfy": {"url": "http://10.0.0.3:8188"},
            "workflows": {"paths": ["workflows"],
                          "preferred": {"txt2img": "morks_sdxl_txt2img"}}})
        with mock.patch.object(config_mod, "legacy_config_path",
                               return_value=legacy):
            moved = migrate_legacy_config()
            self.assertEqual(moved, user_config_path())
            self.assertIsNone(migrate_legacy_config())     # only once
        data = json.loads(moved.read_text())
        # The old default run folder was "runs" in the program folder.
        self.assertEqual(data["output_dir"], str(config_mod.PROJECT_ROOT /
                                                 "runs"))
        self.assertEqual(data["workflows"]["paths"], [])
        self.assertEqual(data["workflows"]["preferred"],
                         {"txt2img": "sdxl_base_txt2img"})
        cfg = load_config()
        self.assertEqual(display_names(cfg),
                         {"controller": "Desk", "worker": "Tower"})

    def test_no_migration_when_user_settings_exist(self):
        legacy = self.legacy({"comfy": {"url": "http://10.0.0.3:8188"}})
        save_settings({"comfy": {"url": "http://10.0.0.5:8188"}})
        with mock.patch.object(config_mod, "legacy_config_path",
                               return_value=legacy):
            self.assertIsNone(migrate_legacy_config())
        self.assertEqual(load_config()["comfy"]["url"],
                         "http://10.0.0.5:8188")


class SetupChoicesTests(IsolatedSettings):
    def test_local_shared_gpu(self):
        c = SetupChoices()
        c.apply_layout(LAYOUT_LOCAL)
        c.apply_gpus("shared")
        u = c.to_updates()
        self.assertEqual(u["llama"]["url"], "http://127.0.0.1:8080/v1")
        self.assertEqual(u["comfy"], {"url": "http://127.0.0.1:8188",
                                      "free_memory_after_job": True})
        self.assertEqual(u["machines"], {"controller": None, "worker": None})
        self.assertIsNone(u["output_dir"])
        self.assertEqual(c.shown_names(), {"controller": "This computer",
                                           "worker": "This computer"})

    def test_remote_round_trip(self):
        c = SetupChoices(layout=LAYOUT_REMOTE, llama_url="127.0.0.1",
                         comfy_url="192.168.1.20", worker_name="Tower",
                         output_dir=str(self.tmp / "my-runs"))
        from imageforge.onboarding import save_choices
        save_choices(c)
        cfg = load_config()
        self.assertEqual(cfg["comfy"]["url"], "http://192.168.1.20:8188")
        self.assertEqual(cfg["output_dir"], str(self.tmp / "my-runs"))
        again = SetupChoices.from_config(cfg)
        self.assertEqual(again.layout, LAYOUT_REMOTE)
        self.assertEqual(again.worker_name, "Tower")
        self.assertEqual(display_names(cfg),
                         {"controller": "This computer", "worker": "Tower"})

    def test_first_run_assumes_one_shared_gpu(self):
        c = SetupChoices.from_config(load_config())
        self.assertEqual((c.layout, c.gpus, c.free_memory),
                         (LAYOUT_LOCAL, "shared", True))
        c.apply_layout(LAYOUT_REMOTE)
        self.assertFalse(c.free_memory)
        c.apply_gpus("separate")
        c.apply_layout(LAYOUT_LOCAL)
        self.assertFalse(c.free_memory)

    def test_saved_settings_are_not_treated_as_first_run(self):
        save_settings({"comfy": {"free_memory_after_job": False}})
        c = SetupChoices.from_config(load_config())
        self.assertEqual((c.gpus, c.free_memory), ("separate", False))

    def test_default_runs_folder_shown_blank(self):
        self.assertEqual(SetupChoices.from_config(load_config()).output_dir,
                         "")


class DescribeTests(unittest.TestCase):
    def test_llama_messages(self):
        self.assertIn("accepts images", describe_llama(
            {"ok": True, "model": "/m/qwen.gguf", "vision": True}))
        self.assertIn("no image input", describe_llama(
            {"ok": True, "model": "x", "vision": False}))
        self.assertIn("Not reachable", describe_llama(
            {"ok": False, "error": "refused"}))

    def test_comfy_missing_model(self):
        msg = describe_comfy({"ok": True, "version": "1", "gpu": "cuda:0 RTX "
                              ": x", "problems": ["sdxl_base_txt2img: model "
                                                  "missing"]})
        self.assertIn("sd_xl_base_1.0.safetensors", msg)
        self.assertIn("RTX", msg)


class InteractiveSetupTests(IsolatedSettings):
    def run_setup(self, answers, llama_ok=True, comfy_ok=True):
        answers = list(answers)
        said = []
        code = interactive_setup(
            load_config(), ask=lambda _p: answers.pop(0), say=said.append,
            probe_l=lambda url: {"ok": llama_ok, "message": f"L {url}"},
            probe_c=lambda url: {"ok": comfy_ok, "message": f"C {url}"})
        self.assertEqual(answers, [], "not all answers were used")
        return code, "\n".join(said)

    def test_two_computers(self):
        code, out = self.run_setup([
            "2",                 # other computers
            "",                  # llama: keep 127.0.0.1
            "192.168.1.20",      # comfy
            "", "Tower",         # names
            "",                  # default runs folder
            "n"])                # don't free memory
        self.assertEqual(code, 0)
        self.assertIn("C http://192.168.1.20:8188", out)
        cfg = load_config()
        self.assertEqual(cfg["comfy"]["url"], "http://192.168.1.20:8188")
        self.assertFalse(cfg["comfy"]["free_memory_after_job"])
        self.assertEqual(display_names(cfg),
                         {"controller": "This computer", "worker": "Tower"})

    def test_one_computer_shared_gpu_defaults(self):
        code, out = self.run_setup(["1", "1", "", "", "", "", "", ""])
        self.assertEqual(code, 0)
        self.assertIn("Start llama.cpp first", out)
        cfg = load_config()
        self.assertTrue(cfg["comfy"]["free_memory_after_job"])
        self.assertEqual(cfg["comfy"]["url"], "http://127.0.0.1:8188")

    def test_unreachable_address_can_be_corrected(self):
        answers = ["2", "", "n", "", "", "", "", "", ""]
        # llama fails once: "Use anyway?" n -> asked again, then accepted
        results = iter([False, True])
        said = []
        code = interactive_setup(
            load_config(), ask=lambda _p: answers.pop(0), say=said.append,
            probe_l=lambda url: {"ok": next(results), "message": "L"},
            probe_c=lambda url: {"ok": True, "message": "C"})
        self.assertEqual(code, 0)
        self.assertEqual(answers, [])


class FreeMemoryTests(unittest.TestCase):
    def run_loop(self, enabled: bool) -> FakeComfy:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = config(Path(tmp), max_iterations=2)
            cfg["comfy"]["free_memory_after_job"] = enabled
            comfy = FakeComfy(fail=[True])     # also after a failed job
            Orchestrator(cfg, comfy, FakeDirector(), registry(),
                         rng=random.Random(1)).run("a red car")
        return comfy

    def test_models_unloaded_after_each_job_when_enabled(self):
        comfy = self.run_loop(True)
        self.assertEqual(comfy.freed, comfy.n)
        self.assertGreaterEqual(comfy.n, 2)

    def test_not_unloaded_by_default(self):
        self.assertEqual(self.run_loop(False).freed, 0)


if __name__ == "__main__":
    unittest.main()
