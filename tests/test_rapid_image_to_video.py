# SPDX-License-Identifier: GPL-3.0-or-later
"""The Rapid AIO workflow and file list, its build_workflow() and RapidImageToVideoModel, with ComfyUI stubbed out."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from ai_video_edit import comfy_model
from ai_video_edit.core.errors import GenerationError
from ai_video_edit.core.types import GenerationResult, ImageToVideoParams, Quality
from ai_video_edit.models import get_model
from ai_video_edit.rapid_image_to_video import RapidImageToVideoModel, build_workflow


def template() -> dict:
    return comfy_model.load_data("wan22_rapid", "workflow")


def files() -> list:
    return comfy_model.load_data("wan22_rapid", "files")["files"]


def assert_closed(case: unittest.TestCase, wf: dict) -> None:
    for node in wf.values():
        for value in node["inputs"].values():
            if isinstance(value, list):
                case.assertIn(value[0], wf)


class FilesTest(unittest.TestCase):
    def test_workflow_names_the_files_of_the_file_list(self):
        wf = template()
        used = {wf["10"]["inputs"]["ckpt_name"], wf["17"]["inputs"]["clip_name"], wf["51"]["inputs"]["model_name"]}
        self.assertEqual(used, {f["name"] for f in files()})

    def test_file_list_entries_are_complete(self):
        for f in files():
            self.assertTrue(f["url"].startswith("https://huggingface.co/"), f)
            self.assertTrue(f["url"].endswith("/" + f["name"]), f)
            self.assertEqual(len(f["sha256"]), 64)
            self.assertGreater(f["size"], 0)
            self.assertTrue(f["folder"].startswith("models/"))

    def test_registry(self):
        self.assertIsInstance(get_model("wan22_rapid"), RapidImageToVideoModel)


class BuildWorkflowTest(unittest.TestCase):
    def build(self, end=None, **kwargs):
        params = ImageToVideoParams("s.png", " she waves ", **kwargs)
        wf = build_workflow(template(), "s_up.png", end, (832, 480), params, 7)
        assert_closed(self, wf)
        return wf

    def test_defaults(self):
        wf = self.build()
        self.assertEqual(wf["1"]["inputs"]["image"], "s_up.png")
        self.assertNotIn("2", wf)
        self.assertNotIn("19", wf)
        self.assertEqual(wf["22"]["inputs"]["text"], "she waves")
        cond = wf["30"]
        self.assertEqual(cond["class_type"], "WanImageToVideo")
        self.assertEqual((cond["inputs"]["width"], cond["inputs"]["height"], cond["inputs"]["length"]), (832, 480, 121))
        self.assertEqual(cond["inputs"]["clip_vision_output"], ["18", 0])
        s = wf["40"]["inputs"]
        self.assertEqual((s["seed"], s["steps"], s["cfg"], s["sampler_name"], s["scheduler"], s["denoise"]),
                         (7, 4, 1.0, "euler_ancestral", "beta", 1.0))
        self.assertEqual(wf["14"]["inputs"], {"model": ["10", 0], "shift": 8.0})
        self.assertEqual(wf["53"]["inputs"], {"images": ["52", 0], "fps": 48.0})

    def test_last_image(self):
        wf = self.build(end="e_up.png", end_image_path="e.png")
        cond = wf["30"]
        self.assertEqual(cond["class_type"], "WanFirstLastFrameToVideo")
        self.assertNotIn("clip_vision_output", cond["inputs"])
        self.assertEqual((cond["inputs"]["end_image"], cond["inputs"]["clip_vision_start_image"], cond["inputs"]["clip_vision_end_image"]),
                         (["2", 0], ["18", 0], ["19", 0]))
        self.assertEqual(wf["2"]["inputs"]["image"], "e_up.png")
        self.assertEqual(wf["19"]["inputs"]["image"], ["2", 0])

    def test_interpolation_off(self):
        wf = self.build(interpolation=1, seconds=10)
        self.assertNotIn("51", wf)
        self.assertEqual(wf["53"]["inputs"], {"images": ["50", 0], "fps": 24.0})
        self.assertEqual(wf["30"]["inputs"]["length"], 241)

    def test_template_is_not_changed(self):
        self.build(end="e_up.png")
        self.assertIn("clip_vision_output", template()["30"]["inputs"])


class GenerateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.image = os.path.join(self.tmp, "start.png")
        Image.new("RGB", (1080, 1920)).save(self.image)

    def run_generate(self, params):
        model = RapidImageToVideoModel()
        model._process = mock.Mock()
        model._ready.set()
        with mock.patch.object(comfy_model.comfy_client, "upload_file", side_effect=lambda p: "up_" + Path(p).name), \
                mock.patch.object(comfy_model.comfy_client, "submit_workflow_and_wait", return_value="pid") as submit, \
                mock.patch.object(comfy_model.comfy_client, "fetch_output_video", return_value="/work/out.mp4"):
            return model.generate(params), submit

    def test_submits_one_sampler(self):
        result, submit = self.run_generate(ImageToVideoParams(self.image, "a wave", seed=3))
        self.assertEqual(result, GenerationResult("/work/out.mp4", 3))
        workflow, _client_id, samplers = submit.call_args.args[:3]
        self.assertEqual(list(samplers), ["40"])
        self.assertEqual(submit.call_args.kwargs["total_steps"], 4)
        self.assertEqual(workflow["40"]["inputs"]["seed"], 3)
        self.assertEqual((workflow["30"]["inputs"]["width"], workflow["30"]["inputs"]["height"]), (480, 832))

    def test_only_one_quality(self):
        for quality in (Quality.FULL, Quality.BALANCED):
            with self.subTest(quality=quality), self.assertRaises(GenerationError):
                self.run_generate(ImageToVideoParams(self.image, "a wave", quality=quality))


if __name__ == "__main__":
    unittest.main()
