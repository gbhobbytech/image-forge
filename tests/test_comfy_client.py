"""ComfyClient against a local stub HTTP server (no real worker needed)."""

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from imageforge.comfy_client import ComfyCancelled, ComfyClient, ComfyError

from .helpers import png


class Stub:
    def __init__(self):
        self.mode = "ok"          # ok | reject | exec_error | vanish
        self.polls = 0
        self.uploads = []
        self.deleted = []
        self.prompts = []


def make_handler(stub: Stub):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, code, data):
            body = json.dumps(data).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/system_stats":
                return self._json(200, {"system": {"comfyui_version": "t"},
                                        "devices": [{}]})
            if u.path == "/queue":
                running = [] if stub.mode == "vanish" else \
                    [[0, pid] for pid in stub.prompts]
                return self._json(200, {"queue_running": running,
                                        "queue_pending": []})
            if u.path.startswith("/history/"):
                pid = u.path.split("/")[-1]
                stub.polls += 1
                if stub.mode in ("vanish", "hang") or stub.polls < 2:
                    return self._json(200, {})
                if stub.mode == "exec_error":
                    return self._json(200, {pid: {"status": {
                        "status_str": "error", "completed": False,
                        "messages": [["execution_error", {
                            "node_type": "KSampler",
                            "exception_message": "CUDA out of memory"}]]},
                        "outputs": {}}})
                return self._json(200, {pid: {
                    "status": {"status_str": "success", "completed": True,
                               "messages": [
                                   ["execution_start", {"timestamp": 1000}],
                                   ["execution_cached",
                                    {"nodes": ["1"], "timestamp": 1000}],
                                   ["execution_success",
                                    {"timestamp": 3500}]]},
                    "outputs": {"7": {"images": [{
                        "filename": "out.png", "subfolder": "imageforge",
                        "type": "output"}]}}}})
            if u.path == "/view":
                q = parse_qs(u.query)
                assert q["filename"] == ["out.png"], q
                body = png(9)
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self._json(404, {})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(n)
            if self.path == "/prompt":
                data = json.loads(body)
                if stub.mode == "reject":
                    return self._json(400, {
                        "error": {"message": "Prompt outputs failed "
                                             "validation"},
                        "node_errors": {"5": {"errors": [{
                            "message": "Value -1 smaller than min of 0",
                            "details": "seed"}]}}})
                stub.prompts.append(data["prompt_id"])
                return self._json(200, {"prompt_id": data["prompt_id"],
                                        "number": 1, "node_errors": {}})
            if self.path == "/upload/image":
                stub.uploads.append(body)
                return self._json(200, {"name": "src.png",
                                        "subfolder": "imageforge",
                                        "type": "input"})
            if self.path in ("/queue", "/interrupt", "/free"):
                stub.deleted.append((self.path, json.loads(body)))
                return self._json(200, {})
            self._json(404, {})
    return H


class ComfyClientTests(unittest.TestCase):
    def setUp(self):
        self.stub = Stub()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0),
                                          make_handler(self.stub))
        threading.Thread(target=self.server.serve_forever,
                         daemon=True).start()
        port = self.server.server_address[1]
        self.client = ComfyClient(f"http://127.0.0.1:{port}",
                                  poll_interval=0.01, gen_timeout=5)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def test_free_memory_unloads_models_only(self):
        self.client.free_memory()
        # Models only: the execution cache (free_memory) is left alone.
        self.assertIn(("/free", {"unload_models": True}), self.stub.deleted)

    def test_run_success(self):
        res = self.client.run({"1": {"class_type": "X", "inputs": {}}})
        self.assertEqual(res.image_bytes, png(9))
        self.assertAlmostEqual(res.worker_exec_s, 2.5)
        self.assertEqual(res.cached_nodes, ["1"])

    def test_rejection_is_summarised(self):
        self.stub.mode = "reject"
        with self.assertRaises(ComfyError) as cm:
            self.client.run({})
        self.assertIn("smaller than min", str(cm.exception))

    def test_execution_error(self):
        self.stub.mode = "exec_error"
        with self.assertRaises(ComfyError) as cm:
            self.client.run({})
        self.assertIn("CUDA out of memory", str(cm.exception))

    def test_vanished_job_detected(self):
        self.stub.mode = "vanish"
        with self.assertRaises(ComfyError) as cm:
            self.client.run({})
        self.assertIn("disappeared", str(cm.exception))

    def test_timeout_cancels_only_own_job(self):
        self.stub.mode = "hang"
        self.client.gen_timeout = 0.2
        with self.assertRaises(ComfyError):
            self.client.run({})
        pid = self.stub.prompts[0]
        self.assertIn(("/queue", {"delete": [pid]}), self.stub.deleted)
        self.assertIn(("/interrupt", {"prompt_id": pid}), self.stub.deleted)

    def test_cancel_event(self):
        self.stub.mode = "hang"
        ev = threading.Event()
        ev.set()
        with self.assertRaises(ComfyCancelled):
            self.client.run({}, cancel=ev)

    def test_upload(self):
        name = self.client.upload_image(png(1), "src.png",
                                        subfolder="imageforge")
        self.assertEqual(name, "imageforge/src.png")
        self.assertIn(b'name="subfolder"', self.stub.uploads[0])
        self.assertIn(png(1), self.stub.uploads[0])

    def test_unreachable(self):
        c = ComfyClient("http://127.0.0.1:9", http_timeout=1)
        with self.assertRaises(ComfyError):
            c.health()


if __name__ == "__main__":
    unittest.main()
