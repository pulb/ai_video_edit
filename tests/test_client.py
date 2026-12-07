# SPDX-License-Identifier: GPL-3.0-or-later
"""The ComfyUI client's websocket loop and history parsing, against a scripted websocket."""
import json
import threading
import unittest
from unittest import mock

import websocket

from ai_video_edit.comfy import client
from ai_video_edit.core.errors import GenerationCancelled, GenerationError
from ai_video_edit.core.types import GenerationProgress, ProgressStage


def msg(kind: str, **data) -> str:
    return json.dumps({"type": kind, "data": data})


class FakeSocket:
    def __init__(self, frames):
        self.frames = list(frames)

    def connect(self, *args, **kwargs):
        pass

    def settimeout(self, _):
        pass

    def recv(self):
        if not self.frames:
            raise websocket.WebSocketTimeoutException()
        return self.frames.pop(0)

    def close(self):
        pass


def run(frames, prompt_reply=None, samplers=("44",), **kwargs):
    reply = mock.Mock(json=mock.Mock(return_value=prompt_reply or {"prompt_id": "p1"}), status_code=200)
    events = []
    with mock.patch.object(client.websocket, "WebSocket", return_value=FakeSocket(frames)), \
            mock.patch.object(client.requests, "post", return_value=reply) as post:
        pid = client.submit_workflow_and_wait({"1": {}}, "cid", samplers, events.append, **kwargs)
    return pid, events, post


class SubmitTest(unittest.TestCase):
    def test_progress_sequence(self):
        frames = [
            b"binary preview",
            msg("execution_start", prompt_id="p1"),
            msg("executing", node="10", prompt_id="p1"),
            msg("progress", node="44", value=1, max=8, prompt_id="p1"),
            msg("progress", node="44", value=1, max=8, prompt_id="other"),
            msg("progress", node="30", value=3, max=9, prompt_id="p1"),
            msg("progress", node="44", value=8, max=8, prompt_id="p1"),
            msg("executing", node="50", prompt_id="p1"),
            msg("executing", node=None, prompt_id="p1"),
        ]
        pid, events, post = run(frames)
        self.assertEqual(pid, "p1")
        self.assertEqual(post.call_args.kwargs["json"], {"prompt": {"1": {}}, "client_id": "cid"})
        self.assertEqual(events, [
            GenerationProgress(ProgressStage.LOADING),
            GenerationProgress(ProgressStage.SAMPLING, 1, 8),
            GenerationProgress(ProgressStage.SAMPLING, 8, 8),
            GenerationProgress(ProgressStage.FINISHING),
        ])

    def test_two_samplers_count_on(self):
        frames = [
            msg("execution_start", prompt_id="p1"),
            msg("progress", node="40", value=1, max=2, prompt_id="p1"),
            msg("progress", node="40", value=2, max=2, prompt_id="p1"),
            msg("executing", node="41", prompt_id="p1"),
            msg("progress", node="41", value=1, max=2, prompt_id="p1"),
            msg("progress", node="41", value=2, max=2, prompt_id="p1"),
            msg("executing", node="50", prompt_id="p1"),
            msg("progress", node="52", value=5, max=80, prompt_id="p1"),
            msg("executing", node=None, prompt_id="p1"),
        ]
        _, events, _ = run(frames, samplers=("40", "41"), total_steps=4)
        self.assertEqual(events, [
            GenerationProgress(ProgressStage.LOADING),
            GenerationProgress(ProgressStage.SAMPLING, 1, 4),
            GenerationProgress(ProgressStage.SAMPLING, 2, 4),
            GenerationProgress(ProgressStage.SAMPLING, 3, 4),
            GenerationProgress(ProgressStage.SAMPLING, 4, 4),
            GenerationProgress(ProgressStage.FINISHING),
        ])

    def test_queued(self):
        frames = [
            json.dumps({"type": "status", "data": {"status": {"exec_info": {"queue_remaining": 2}}}}),
            msg("executing", node=None, prompt_id="p1"),
        ]
        _, events, _ = run(frames)
        self.assertEqual(events[-1].stage, ProgressStage.QUEUED)

    def test_execution_error(self):
        frames = [msg("execution_error", prompt_id="p1", exception_message="Allocation on device failed")]
        with self.assertRaisesRegex(GenerationError, "Allocation on device"):
            run(frames)

    def test_rejected_workflow(self):
        reply = {"error": {"message": "Prompt outputs failed validation"},
                 "node_errors": {"1": {"errors": [{"message": "Invalid video file", "details": "x.mp4"}]}}}
        with self.assertRaisesRegex(GenerationError, "node 1: Invalid video file x.mp4"):
            run([], prompt_reply=reply)

    def test_cancel(self):
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(GenerationCancelled):
            run([], cancel=cancel)

    def test_max_time(self):
        with mock.patch.object(client, "MAX_GENERATION_SECONDS", 0):
            with self.assertRaisesRegex(GenerationError, "longer than"):
                run([])


class HistoryTest(unittest.TestCase):
    def test_saved_files(self):
        entry = {"outputs": {
            "1": {"images": [{"filename": "in.mp4", "type": "input"}]},
            "53": {"images": [{"filename": "character_swap_00001_.mp4", "subfolder": "ai_video_edit", "type": "output"}], "animated": [True]},
        }}
        self.assertEqual([f["filename"] for f in client.saved_files(entry)], ["character_swap_00001_.mp4"])
        self.assertEqual(client.saved_files({}), [])


class SettingsTest(unittest.TestCase):
    def test_read_settings(self):
        with mock.patch.dict("os.environ", {"COMFY_GENERATION_TIMEOUT": "120", "COMFY_GENERATION_MAX_TIME": ""}):
            client.read_settings()
            self.assertEqual(client.STALL_TIMEOUT_SECONDS, 120)
            self.assertEqual(client.MAX_GENERATION_SECONDS, client.DEFAULT_MAX_GENERATION_SECONDS)
        with mock.patch.dict("os.environ", {"COMFY_GENERATION_TIMEOUT": "soon"}):
            with self.assertRaises(ValueError):
                client.read_settings()
        client.read_settings()


if __name__ == "__main__":
    unittest.main()
