# SPDX-License-Identifier: GPL-3.0-or-later
"""DiffusersImageToVideoModel and its file list, with the pipeline stubbed out (no torch or diffusers needed)."""
import os
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from ai_video_edit import comfy_model, diffusers_image_to_video as dmod
from ai_video_edit.core.errors import GenerationCancelled, GenerationError
from ai_video_edit.core.types import GenerationProgress, ImageToVideoParams, ProgressStage, Quality
from ai_video_edit.models import get_model


def files() -> list:
    return comfy_model.load_data("wan22_diffusers", "files")["files"]


class FilesTest(unittest.TestCase):
    def test_pipeline_files_are_pinned_and_complete(self):
        pipeline = [f for f in files() if f["folder"].startswith(str(dmod.PIPELINE_DIR))]
        subfolders = {f["folder"][len(str(dmod.PIPELINE_DIR)):].strip("/") for f in pipeline}
        self.assertTrue({"transformer", "transformer_2", "text_encoder", "tokenizer", "vae", "scheduler"} <= subfolders)
        self.assertIn("model_index.json", {f["name"] for f in pipeline if f["folder"] == str(dmod.PIPELINE_DIR)})
        for f in pipeline:
            self.assertRegex(f["url"], r"^https://huggingface\.co/[^/]+/[^/]+/resolve/[0-9a-f]{40}/")
            self.assertTrue(f["url"].endswith("/" + f["name"]), f)
            self.assertEqual(len(f["sha256"]), 64)
            self.assertGreater(f["size"], 0)

    def test_rife_is_listed(self):
        self.assertIn(dmod.RIFE_MODEL, {f["name"] for f in files()})

    def test_registry(self):
        self.assertIsInstance(get_model("wan22_diffusers"), dmod.DiffusersImageToVideoModel)


class HelpersTest(unittest.TestCase):
    def test_fit_image_crops_to_the_canvas(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "a.png")
            Image.new("L", (1080, 1920)).save(path)
            image = dmod.fit_image(path, (480, 832))
        self.assertEqual((image.mode, image.size), ("RGB", (480, 832)))

    def test_to_uint8_clips_and_rounds(self):
        frames = np.array([[[[-0.5, 0.5, 2.0]]]], dtype=np.float32)
        self.assertEqual(next(dmod.to_uint8(frames)).tolist(), [[[0, 128, 255]]])


class SetupTest(unittest.TestCase):
    def test_loading_then_ready(self):
        model = dmod.DiffusersImageToVideoModel()
        loaded = threading.Event()
        with mock.patch.object(dmod, "load_pipeline", side_effect=lambda _path: loaded.wait(5) and "pipe"):
            model._launch()
            self.assertEqual(model.setup_progress().message, "Loading the model")
            loaded.set()
            self.assertTrue(model._ready.wait(5))
        self.assertTrue(model.setup_progress().done)
        self.assertEqual(model._pipe, "pipe")

    def test_load_failure_is_shown(self):
        model = dmod.DiffusersImageToVideoModel()
        with mock.patch.object(dmod, "load_pipeline", side_effect=RuntimeError("no GPU")), \
                mock.patch("traceback.print_exc"):
            model._load()
        self.assertIn("RuntimeError: no GPU", model.setup_progress().error)


class GenerateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.image = os.path.join(self.tmp, "start.png")
        Image.new("RGB", (1080, 1920)).save(self.image)
        self.model = dmod.DiffusersImageToVideoModel()
        self.model._ready.set()

    def generate(self, params, **kwargs):
        frames = np.zeros((5, 8, 8, 3), dtype=np.float32)
        with mock.patch.object(self.model, "_run", return_value=frames) as run, \
                mock.patch.object(dmod, "new_work_file", return_value=os.path.join(self.tmp, "out.mp4")), \
                mock.patch.object(dmod.media, "write_video") as write:
            result = self.model.generate(params, **kwargs)
        return result, run, write

    def test_runs_the_pipeline_and_writes_the_video(self):
        progress = []
        result, run, write = self.generate(ImageToVideoParams(self.image, "a wave", seed=3, interpolation=1),
                                           on_progress=progress.append)
        self.assertEqual((result.video_path, result.actual_seed), (os.path.join(self.tmp, "out.mp4"), 3))
        image, last_image, _params, canvas, frames, seed = run.call_args.args[:6]
        self.assertEqual((image.size, last_image, canvas, seed), ((480, 832), None, (480, 832), 3))
        self.assertEqual(frames % 4, 1)
        self.assertEqual(write.call_args.args[1], 16)
        self.assertEqual([p.stage for p in progress], [ProgressStage.PREPARING, ProgressStage.FINISHING])

    def test_interpolates(self):
        with mock.patch.object(dmod, "interpolate", return_value=np.zeros((9, 8, 8, 3))) as interpolate:
            _result, _run, write = self.generate(ImageToVideoParams(self.image, "a wave", interpolation=2))
        self.assertEqual(interpolate.call_args.args[1], 2)
        self.assertEqual(write.call_args.args[1], 32)

    def test_only_turbo(self):
        with self.assertRaises(GenerationError):
            self.generate(ImageToVideoParams(self.image, "a wave", quality=Quality.FULL))

    def test_waits_for_the_gpu_and_can_be_cancelled(self):
        cancel = threading.Event()
        progress = []

        def on_progress(p: GenerationProgress):
            progress.append(p.stage)
            if p.stage is ProgressStage.QUEUED:
                cancel.set()

        self.model._gpu.acquire()
        try:
            with self.assertRaises(GenerationCancelled):
                self.generate(ImageToVideoParams(self.image, "a wave"), on_progress=on_progress, cancel=cancel)
        finally:
            self.model._gpu.release()
        self.assertEqual(progress, [ProgressStage.PREPARING, ProgressStage.QUEUED])
        self.assertTrue(self.model._gpu.acquire(blocking=False))


if __name__ == "__main__":
    unittest.main()
