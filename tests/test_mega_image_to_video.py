# SPDX-License-Identifier: GPL-3.0-or-later
"""The Rapid AIO Mega workflow and file list, its build_workflow() and MegaImageToVideoModel, with ComfyUI stubbed out."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from ai_video_edit import comfy_model
from ai_video_edit.core.errors import GenerationError
from ai_video_edit.core.types import GenerationResult, ImageToVideoParams, Quality
from ai_video_edit.mega_image_to_video import MegaImageToVideoModel, build_workflow
from ai_video_edit.models import get_model


def template() -> dict:
    return comfy_model.load_data("wan22_mega", "workflow")


def files() -> list:
    return comfy_model.load_data("wan22_mega", "files")["files"]


def assert_closed(case: unittest.TestCase, wf: dict) -> None:
    for node in wf.values():
        for value in node["inputs"].values():
            if isinstance(value, list):
                case.assertIn(value[0], wf)


class FilesTest(unittest.TestCase):
    def test_workflow_names_the_files_of_the_file_list(self):
        wf = template()
        self.assertEqual({wf["10"]["inputs"]["ckpt_name"], wf["51"]["inputs"]["model_name"]}, {f["name"] for f in files()})

    def test_file_list_entries_are_complete(self):
        for f in files():
            self.assertTrue(f["url"].startswith("https://huggingface.co/"), f)
            self.assertTrue(f["url"].endswith("/" + f["name"]), f)
            self.assertEqual(len(f["sha256"]), 64)
            self.assertGreater(f["size"], 0)
            self.assertTrue(f["folder"].startswith("models/"))

    def test_registry(self):
        self.assertIsInstance(get_model("wan22_mega"), MegaImageToVideoModel)


class BuildWorkflowTest(unittest.TestCase):
    def build(self, end=None, **kwargs):
        params = ImageToVideoParams("s.png", " she waves ", **kwargs)
        wf = build_workflow(template(), "s_up.png", end, (832, 480), params, 7)
        assert_closed(self, wf)
        return wf

    def test_start_image_only(self):
        wf = self.build()
        self.assertEqual(wf["1"]["inputs"]["image"], "s_up.png")
        for node in ("2", "32", "34", "35", "36", "37", "38", "24", "25"):
            self.assertNotIn(node, wf)
        vace = wf["30"]["inputs"]
        self.assertEqual((vace["width"], vace["height"], vace["length"], vace["strength"]), (832, 480, 81, 1.0))
        self.assertEqual((vace["control_video"], vace["control_masks"]), (["31", 0], ["26", 0]))
        self.assertEqual(wf["26"]["inputs"]["image"], ["33", 0])
        self.assertEqual((wf["31"]["inputs"]["width"], wf["31"]["inputs"]["height"], wf["31"]["inputs"]["crop"]), (832, 480, "center"))
        self.assertEqual((wf["33"]["inputs"]["batch_size"], wf["33"]["inputs"]["color"]), (1, 0))
        s = wf["40"]["inputs"]
        self.assertEqual((s["seed"], s["steps"], s["cfg"], s["sampler_name"], s["scheduler"]), (7, 4, 1.0, "dpmpp_sde", "beta"))
        self.assertEqual(s["latent_image"], ["30", 2])
        self.assertEqual(wf["14"]["inputs"], {"model": ["10", 0], "shift": 8.0})
        self.assertEqual(wf["53"]["inputs"], {"images": ["52", 0], "fps": 32.0})

    def test_last_image(self):
        wf = self.build(end="e_up.png", end_image_path="e.png", seconds=10, interpolation=1)
        self.assertEqual(wf["2"]["inputs"]["image"], "e_up.png")
        self.assertEqual(wf["30"]["inputs"]["length"], 161)
        self.assertEqual(wf["30"]["inputs"]["control_video"], ["38", 0])
        # start, grey frames, end; the mask 0 on the images, 1 between
        self.assertEqual((wf["37"]["inputs"], wf["38"]["inputs"]),
                         ({"image1": ["31", 0], "image2": ["36", 0]}, {"image1": ["37", 0], "image2": ["32", 0]}))
        self.assertEqual((wf["24"]["inputs"], wf["25"]["inputs"], wf["26"]["inputs"]["image"]),
                         ({"image1": ["33", 0], "image2": ["34", 0]}, {"image1": ["24", 0], "image2": ["33", 0]}, ["25", 0]))
        self.assertEqual([(wf[n]["inputs"]["batch_size"], wf[n]["inputs"]["color"]) for n in ("34", "35")],
                         [(159, 0xFFFFFF), (159, 0)])
        self.assertEqual((wf["36"]["inputs"]["blend_factor"], wf["36"]["inputs"]["blend_mode"]), (0.5, "normal"))
        for node in ("31", "32", "33", "34", "35"):
            self.assertEqual((wf[node]["inputs"]["width"], wf[node]["inputs"]["height"]), (832, 480))
        self.assertEqual(wf["53"]["inputs"], {"images": ["50", 0], "fps": 16.0})

    def test_frame_rate(self):
        for fps, length in ((20, 101), (24, 121)):
            with self.subTest(fps=fps):
                wf = self.build(fps=fps, interpolation=2)
                self.assertEqual(wf["30"]["inputs"]["length"], length)
                self.assertEqual(wf["53"]["inputs"]["fps"], 2.0 * fps)

    def test_template_is_not_changed(self):
        self.build(end="e_up.png")
        self.assertEqual(template()["30"]["inputs"]["control_video"], ["38", 0])


class GenerateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.image = os.path.join(self.tmp, "start.png")
        Image.new("RGB", (1080, 1920)).save(self.image)

    def run_generate(self, params):
        model = MegaImageToVideoModel()
        model._process = mock.Mock()
        model._ready.set()
        with mock.patch.object(comfy_model.comfy_client, "upload_file", side_effect=lambda p: "up_" + Path(p).name), \
                mock.patch.object(comfy_model.comfy_client, "submit_workflow_and_wait", return_value="pid") as submit, \
                mock.patch.object(comfy_model.comfy_client, "fetch_output_video", return_value="/work/out.mp4"):
            return model.generate(params), submit

    def test_submits_one_sampler(self):
        result, submit = self.run_generate(ImageToVideoParams(self.image, "a wave", seed=3))
        self.assertEqual(result, GenerationResult("/work/out.mp4", 3))
        self.assertEqual(list(submit.call_args.args[2]), ["40"])
        self.assertEqual(submit.call_args.kwargs["total_steps"], 4)

    def test_only_one_quality(self):
        for quality in (Quality.FULL, Quality.BALANCED):
            with self.subTest(quality=quality), self.assertRaises(GenerationError):
                self.run_generate(ImageToVideoParams(self.image, "a wave", quality=quality))

    def test_frame_rates(self):
        for fps in (None, 16, 20, 24):
            with self.subTest(fps=fps):
                self.run_generate(ImageToVideoParams(self.image, "a wave", fps=fps))
        with self.assertRaisesRegex(GenerationError, "16 fps, 20 fps, 24 fps"):
            self.run_generate(ImageToVideoParams(self.image, "a wave", fps=30))

    def test_needs_vace(self):
        self.assertIn("WanVaceToVideo", MegaImageToVideoModel.required_nodes)


if __name__ == "__main__":
    unittest.main()
