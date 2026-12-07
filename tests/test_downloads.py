# SPDX-License-Identifier: GPL-3.0-or-later
"""
Tests the weight downloads against a local HTTP server (no internet):

    PYTHONPATH=src python -m unittest discover -s tests -v
"""
import hashlib
import json
import os
import struct
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from ai_video_edit.comfy import downloads

PAYLOAD = bytes(range(256)) * 4000  # ~1 MB


class Handler(BaseHTTPRequestHandler):
    hits = []
    gate = None  # an Event the response waits for, to keep a download "in progress"
    ranges = True  # False: behave like a server that ignores Range
    fail_once = set()  # range starts whose first request is answered with a 500
    throttle_once = set()  # range starts whose first request is answered with a 429 and Retry-After: 7
    delay = 0.0  # seconds each ranged response takes
    active = peak = 0  # requests being served at once, and the most there have been
    lock = threading.Lock()

    def log_message(self, *args):
        pass

    def do_GET(self):
        rng = self.headers.get("Range")
        Handler.hits.append((self.path, rng, self.headers.get("Authorization")))
        if self.path.startswith("/missing"):
            self.send_error(404)
            return
        if rng and Handler.ranges and rng != "bytes=0-0":
            with Handler.lock:
                Handler.active += 1
                Handler.peak = max(Handler.peak, Handler.active)
            time.sleep(Handler.delay)
            with Handler.lock:
                Handler.active -= 1
        if rng and Handler.ranges:
            first, _, last = rng.split("=")[1].partition("-")
            first, last = int(first), int(last) if last else len(PAYLOAD) - 1
            if first in Handler.fail_once:
                Handler.fail_once.discard(first)
                self.send_error(500)
                return
            if first in Handler.throttle_once:
                Handler.throttle_once.discard(first)
                self.send_response(429)
                self.send_header("Retry-After", "7")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            body = PAYLOAD[first:last + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {first}-{first + len(body) - 1}/{len(PAYLOAD)}")
        else:
            body = PAYLOAD
            self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if Handler.gate is not None and len(body) > 1:
            self.wfile.write(body[:1000])
            self.wfile.flush()
            Handler.gate.wait(10)
            self.wfile.write(body[1000:])
        else:
            self.wfile.write(body)


class ServerCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self._cwd = os.getcwd()
        os.chdir(self.tmp)
        Handler.hits, Handler.gate, Handler.ranges, Handler.fail_once = [], None, True, set()
        Handler.throttle_once = set()
        Handler.delay, Handler.active, Handler.peak = 0.0, 0, 0
        patch = mock.patch.object(downloads, "PART_SIZE", 100_000)  # ~11 parts of the test payload
        patch.start()
        self.addCleanup(patch.stop)

    def tearDown(self):
        os.chdir(self._cwd)
        self._tmp.cleanup()



def safetensors_bytes(header: dict, data: bytes) -> bytes:
    encoded = json.dumps(header).encode()
    return struct.pack("<Q", len(encoded)) + encoded + data


class RenameKeysTest(unittest.TestCase):
    def test_renames_only_the_header(self):
        tmp = Path(tempfile.mkdtemp())
        data = bytes(range(48))
        header = {
            "__metadata__": {"format": "pt"},
            "blocks.0.diff_m": {"dtype": "BF16", "shape": [1, 6, 2], "data_offsets": [0, 24]},
            "blocks.0.q.lora_up.weight": {"dtype": "BF16", "shape": [2, 6], "data_offsets": [24, 48]},
        }
        (tmp / "a").write_bytes(safetensors_bytes(header, data))
        count = downloads.rename_safetensors_keys(tmp / "a", tmp / "b", {".diff_m": ".modulation.diff"})
        self.assertEqual(count, 1)
        raw = (tmp / "b").read_bytes()
        (length,) = struct.unpack("<Q", raw[:8])
        self.assertEqual(length % 8, 0)
        renamed = json.loads(raw[8:8 + length])
        self.assertEqual(set(renamed), {"__metadata__", "blocks.0.modulation.diff", "blocks.0.q.lora_up.weight"})
        self.assertEqual(renamed["blocks.0.modulation.diff"], header["blocks.0.diff_m"])
        self.assertEqual(raw[8 + length:], data)

    def test_a_clash_is_refused(self):
        tmp = Path(tempfile.mkdtemp())
        header = {"a.x": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
                  "a.y": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]}}
        (tmp / "a").write_bytes(safetensors_bytes(header, bytes(8)))
        with self.assertRaises(downloads.DownloadError):
            downloads.rename_safetensors_keys(tmp / "a", tmp / "b", {".x": ".y"})


class DownloadTests(ServerCase):
    def test_download_and_verify(self):
        dest = self.tmp / "a/b.bin"
        downloads.download_file(self.url + "/f", dest, sha256=hashlib.sha256(PAYLOAD).hexdigest(), size=len(PAYLOAD))
        self.assertEqual(dest.read_bytes(), PAYLOAD)
        self.assertFalse(dest.with_name("b.bin.part").exists())

    def test_a_file_that_is_not_safetensors_cannot_be_converted(self):
        dest = self.tmp / "models" / "b.safetensors"
        with self.assertRaises(downloads.DownloadError):
            downloads.download_file(self.url + "/f", dest, rename_keys={".diff_m": ".modulation.diff"})
        self.assertEqual(list(dest.parent.iterdir()), [])

    def test_existing_file_is_not_downloaded_again(self):
        dest = self.tmp / "b.bin"
        dest.write_bytes(b"x")
        downloads.download_file(self.url + "/f", dest)
        self.assertEqual(Handler.hits, [])

    def test_file_is_fetched_in_parts_over_several_connections(self):
        dest = self.tmp / "b.bin"
        downloads.download_file(self.url + "/f", dest, sha256=hashlib.sha256(PAYLOAD).hexdigest())
        self.assertEqual(dest.read_bytes(), PAYLOAD)
        ranges = [h[1] for h in Handler.hits if h[1] != "bytes=0-0"]
        self.assertEqual(len(ranges), -(-len(PAYLOAD) // 100_000))
        self.assertEqual(sorted(downloads.os.listdir(self.tmp)), ["b.bin"])  # no .part or .json left

    def test_parts_are_fetched_at_the_same_time(self):
        Handler.delay = 0.2
        with mock.patch.dict(os.environ, {"DOWNLOAD_CONNECTIONS": "4"}):
            downloads.download_file(self.url + "/f", self.tmp / "b.bin")
        self.assertEqual(Handler.peak, 4)

    def test_progress_reaches_the_total(self):
        seen = []
        downloads.download_file(self.url + "/f", self.tmp / "b.bin", progress=lambda done, total: seen.append((done, total)))
        self.assertEqual(max(seen), (len(PAYLOAD), len(PAYLOAD)))

    def test_continues_with_the_missing_parts(self):
        dest, part = self.tmp / "b.bin", self.tmp / "b.bin.part"
        with open(part, "wb") as f:  # the first three parts are there, the rest is zeros
            f.write(PAYLOAD[:300_000])
            f.truncate(len(PAYLOAD))
        part.with_name("b.bin.part.json").write_text(
            json.dumps({"total": len(PAYLOAD), "part_size": 100_000, "done": [0, 1, 2]}))
        downloads.download_file(self.url + "/f", dest, sha256=hashlib.sha256(PAYLOAD).hexdigest())
        self.assertEqual(dest.read_bytes(), PAYLOAD)
        starts = {int(h[1].split("=")[1].split("-")[0]) for h in Handler.hits if h[1] != "bytes=0-0"}
        self.assertEqual(min(starts), 300_000)

    def test_stale_partial_file_starts_over(self):
        part = self.tmp / "b.bin.part"
        part.write_bytes(b"junk")
        downloads.download_file(self.url + "/f", self.tmp / "b.bin")
        self.assertEqual((self.tmp / "b.bin").read_bytes(), PAYLOAD)

    def test_a_failed_part_is_retried(self):
        Handler.fail_once = {200_000}
        with mock.patch.object(downloads.time, "sleep"):
            downloads.download_file(self.url + "/f", self.tmp / "b.bin", sha256=hashlib.sha256(PAYLOAD).hexdigest())
        self.assertEqual((self.tmp / "b.bin").read_bytes(), PAYLOAD)

    def test_a_throttled_part_is_retried_after_the_time_the_server_asks_for(self):
        Handler.throttle_once = {200_000}
        with mock.patch.object(downloads.time, "sleep") as sleep:
            downloads.download_file(self.url + "/f", self.tmp / "b.bin", sha256=hashlib.sha256(PAYLOAD).hexdigest())
        self.assertEqual((self.tmp / "b.bin").read_bytes(), PAYLOAD)
        sleep.assert_any_call(7)

    def test_server_without_range_support_is_fetched_in_one_piece(self):
        Handler.ranges = False
        downloads.download_file(self.url + "/f", self.tmp / "b.bin", sha256=hashlib.sha256(PAYLOAD).hexdigest())
        self.assertEqual((self.tmp / "b.bin").read_bytes(), PAYLOAD)

    def test_wrong_checksum_or_size_leaves_no_file(self):
        dest = self.tmp / "b.bin"
        with self.assertRaisesRegex(downloads.DownloadError, "sha256"):
            downloads.download_file(self.url + "/f", dest, sha256="0" * 64)
        with self.assertRaisesRegex(downloads.DownloadError, "expected 5 bytes"):
            downloads.download_file(self.url + "/f", dest, size=5)
        self.assertEqual(list(self.tmp.iterdir()), [])

    def test_http_error(self):
        with self.assertRaisesRegex(downloads.DownloadError, "404"):
            downloads.download_file(self.url + "/missing", self.tmp / "b.bin")
        self.assertEqual(len(Handler.hits), 1)  # not retried

    def test_token_only_goes_to_huggingface(self):
        with mock.patch.dict(os.environ, {"HF_TOKEN": "secret"}):
            self.assertEqual(downloads._headers("https://huggingface.co/x"), {"Authorization": "Bearer secret"})
            self.assertEqual(downloads._headers("https://cdn-lfs.huggingface.co/x"), {"Authorization": "Bearer secret"})
            self.assertEqual(downloads._headers("https://evilhuggingface.co/x"), {})
            self.assertEqual(downloads._headers(self.url + "/f"), {})


if __name__ == "__main__":
    unittest.main()
