# SPDX-License-Identifier: GPL-3.0-or-later
"""The Wan 2.2 workflow and file list, its frame and canvas rules, build_workflow() and ImageToVideoModel, with ComfyUI stubbed out."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from ai_video_edit import comfy_model
from ai_video_edit.core.errors import GenerationError
from ai_video_edit.core.types import (
    SEED_MAX, GenerationResult, ImageToVideoParams, ProgressStage, Quality, i2v_canvas_size, i2v_frames,
)
from ai_video_edit.image_to_video import ImageToVideoModel, build_workflow
from ai_video_edit.models import MODELS, get_model


def template() -> dict:
    return comfy_model.load_data("wan22_i2v", "workflow")


def files() -> list:
    return comfy_model.load_data("wan22_i2v", "files")["files"]


def assert_closed(case: unittest.TestCase, wf: dict) -> None:
    """Every link points at a node that is in the workflow."""
    for node in wf.values():
        for value in node["inputs"].values():
            if isinstance(value, list):
                case.assertIn(value[0], wf)


class RulesTest(unittest.TestCase):
    def test_frames(self):
        self.assertEqual(i2v_frames(5), 81)
        self.assertEqual(i2v_frames(1), 17)
        self.assertEqual(i2v_frames(0.2), 17)
        self.assertEqual(i2v_frames(3.5), 57)
        self.assertEqual(i2v_frames(60), 161)
        self.assertEqual(i2v_frames(5, 24), 121)
        for tenths in range(10, 101, 5):
            self.assertEqual(i2v_frames(tenths / 10) % 4, 1)

    def test_canvas_size(self):
        self.assertEqual(i2v_canvas_size(1920, 1080), (832, 480))
        self.assertEqual(i2v_canvas_size(1080, 1920), (480, 832))
        self.assertEqual(i2v_canvas_size(1000, 1000), (624, 624))
        self.assertEqual(i2v_canvas_size(4000, 1000), (832, 480))  # clamped; the image is cropped
        self.assertEqual(i2v_canvas_size(1024, 768), (736, 544))
        self.assertEqual(i2v_canvas_size(1920, 1080, "720p (slower)"), (1280, 720))
        for w, h in ((1024, 768), (777, 1333), (500, 300)):
            self.assertEqual([side % 16 for side in i2v_canvas_size(w, h)], [0, 0])


class FilesTest(unittest.TestCase):
    def test_workflow_names_the_files_of_the_file_list(self):
        wf = template()
        used = {wf["10"]["inputs"]["unet_name"], wf["11"]["inputs"]["unet_name"], wf["12"]["inputs"]["lora_name"],
                wf["13"]["inputs"]["lora_name"], wf["20"]["inputs"]["clip_name"], wf["21"]["inputs"]["vae_name"],
                wf["51"]["inputs"]["model_name"]}
        self.assertEqual(used, {f["name"] for f in files()})

    def test_file_list_entries_are_complete(self):
        for f in files():
            self.assertTrue(f["url"].startswith("https://huggingface.co/"), f)
            if f.get("rename_keys"):  # stored under its own name: its contents differ from the download's
                self.assertEqual(f["url"].rsplit("/", 1)[1].replace(".safetensors", "_comfyui.safetensors"), f["name"])
            else:
                self.assertTrue(f["url"].endswith("/" + f["name"]), f)
            self.assertEqual(len(f["sha256"]), 64)
            self.assertGreater(f["size"], 0)
            self.assertTrue(f["folder"].startswith("models/"))

    def test_registry(self):
        self.assertEqual(sorted(MODELS), ["character_swap", "wan22_diffusers", "wan22_i2v", "wan22_mega", "wan22_rapid"])
        self.assertIsInstance(get_model("wan22_i2v"), ImageToVideoModel)
        with self.assertRaisesRegex(ValueError, "character_swap, wan22_diffusers, wan22_i2v, wan22_mega, wan22_rapid"):
            get_model("wan")


class BuildWorkflowTest(unittest.TestCase):
    def build(self, end=None, canvas=(832, 480), **kwargs):
        params = ImageToVideoParams("s.png", kwargs.pop("prompt", " she waves "), **kwargs)
        wf = build_workflow(template(), "s_up.png", end, canvas, params, 7)
        assert_closed(self, wf)
        return wf

    def test_defaults_are_the_turbo_recipe_with_2x_interpolation(self):
        wf = self.build(negative_prompt=" blurry ")
        self.assertEqual(wf["1"]["inputs"]["image"], "s_up.png")
        self.assertNotIn("2", wf)
        self.assertEqual((wf["22"]["inputs"]["text"], wf["23"]["inputs"]["text"]), ("she waves", "blurry"))
        cond = wf["30"]
        self.assertEqual(cond["class_type"], "WanImageToVideo")
        self.assertEqual((cond["inputs"]["width"], cond["inputs"]["height"], cond["inputs"]["length"]), (832, 480, 81))
        self.assertNotIn("end_image", cond["inputs"])
        high, low = wf["40"]["inputs"], wf["41"]["inputs"]
        for s in (high, low):
            self.assertEqual((s["noise_seed"], s["steps"], s["cfg"], s["sampler_name"], s["scheduler"]), (7, 4, 1.0, "euler", "simple"))
        self.assertEqual((high["start_at_step"], high["end_at_step"], high["add_noise"], high["return_with_leftover_noise"]),
                         (0, 2, "enable", "enable"))
        self.assertEqual((low["start_at_step"], low["end_at_step"], low["add_noise"], low["return_with_leftover_noise"]),
                         (2, 10000, "disable", "disable"))
        self.assertEqual(low["latent_image"], ["40", 0])
        self.assertEqual((wf["14"]["inputs"]["model"], wf["15"]["inputs"]["model"]), (["12", 0], ["13", 0]))
        self.assertEqual(wf["52"]["inputs"]["multiplier"], 2)
        self.assertEqual(wf["53"]["inputs"], {"images": ["52", 0], "fps": 32.0})

    def test_last_image(self):
        wf = self.build(end="e_up.png", end_image_path="e.png")
        self.assertEqual(wf["30"]["class_type"], "WanFirstLastFrameToVideo")
        self.assertEqual(wf["30"]["inputs"]["end_image"], ["2", 0])
        self.assertEqual(wf["2"]["inputs"]["image"], "e_up.png")

    def test_full_quality_drops_the_turbo_loras(self):
        wf = self.build(quality=Quality.FULL)
        self.assertNotIn("12", wf)
        self.assertNotIn("13", wf)
        self.assertEqual((wf["14"]["inputs"]["model"], wf["15"]["inputs"]["model"]), (["10", 0], ["11", 0]))
        self.assertEqual((wf["40"]["inputs"]["steps"], wf["40"]["inputs"]["cfg"], wf["40"]["inputs"]["end_at_step"]), (20, 3.5, 10))
        self.assertEqual(wf["41"]["inputs"]["start_at_step"], 10)

    def test_balanced_runs_the_first_steps_without_the_lora(self):
        wf = self.build(quality=Quality.BALANCED)
        first, high, low = wf["39"]["inputs"], wf["40"]["inputs"], wf["41"]["inputs"]
        self.assertEqual(wf["16"]["inputs"]["model"], ["10", 0])
        self.assertEqual((first["model"], high["model"], low["model"]), (["16", 0], ["14", 0], ["15", 0]))
        self.assertEqual((wf["14"]["inputs"]["model"], wf["15"]["inputs"]["model"]), (["12", 0], ["13", 0]))
        steps = [(s["start_at_step"], s["end_at_step"], s["cfg"], s["add_noise"], s["return_with_leftover_noise"])
                 for s in (first, high, low)]
        self.assertEqual(steps, [(0, 2, 3.5, "enable", "enable"), (2, 4, 1.0, "disable", "enable"),
                                 (4, 10000, 1.0, "disable", "disable")])
        self.assertEqual((first["latent_image"], high["latent_image"], low["latent_image"]), (["30", 2], ["39", 0], ["40", 0]))
        for s in (first, high, low):
            self.assertEqual((s["steps"], s["noise_seed"]), (8, 7))

    def test_other_qualities_have_no_balanced_nodes(self):
        for quality in (Quality.TURBO, Quality.FULL):
            wf = self.build(quality=quality)
            self.assertNotIn("39", wf)
            self.assertNotIn("16", wf)
            self.assertEqual(wf["40"]["inputs"]["latent_image"], ["30", 2])

    def test_interpolation(self):
        wf = self.build(interpolation=1, seconds=10)
        self.assertNotIn("51", wf)
        self.assertNotIn("52", wf)
        self.assertEqual(wf["53"]["inputs"], {"images": ["50", 0], "fps": 16.0})
        self.assertEqual(wf["30"]["inputs"]["length"], 161)
        wf = self.build(interpolation=4)
        self.assertEqual((wf["52"]["inputs"]["multiplier"], wf["53"]["inputs"]["fps"]), (4, 64.0))

    def test_template_is_not_changed(self):
        self.build(end="e_up.png", quality=Quality.FULL, interpolation=1)
        wf = template()
        self.assertEqual((wf["30"]["class_type"], wf["12"]["class_type"]), ("WanImageToVideo", "LoraLoaderModelOnly"))


def ready_model() -> ImageToVideoModel:
    model = ImageToVideoModel()
    model._process = mock.Mock()
    model._ready.set()
    return model


class GenerateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.image = os.path.join(self.tmp, "start.png")
        Image.new("RGB", (1080, 1920)).save(self.image)

    def run_generate(self, params, **kwargs):
        model = ready_model()
        with mock.patch.object(comfy_model.comfy_client, "upload_file", side_effect=lambda p: "up_" + Path(p).name), \
                mock.patch.object(comfy_model.comfy_client, "submit_workflow_and_wait", return_value="pid") as submit, \
                mock.patch.object(comfy_model.comfy_client, "fetch_output_video", return_value="/work/out.mp4"):
            result = model.generate(params, **kwargs)
        return result, submit

    def test_submits_and_returns_the_video(self):
        stages = []
        params = ImageToVideoParams(self.image, "a wave", end_image_path=self.image, seed=99)
        result, submit = self.run_generate(params, on_progress=lambda p: stages.append(p.stage))
        self.assertEqual(result, GenerationResult("/work/out.mp4", 99))
        workflow, _client_id, samplers = submit.call_args.args[:3]
        self.assertEqual(list(samplers), ["40", "41"])
        self.assertEqual(submit.call_args.kwargs["total_steps"], 4)
        self.assertEqual((workflow["30"]["inputs"]["width"], workflow["30"]["inputs"]["height"]), (480, 832))
        self.assertEqual((workflow["1"]["inputs"]["image"], workflow["2"]["inputs"]["image"]), ("up_start.png", "up_start.png"))
        self.assertEqual(stages, [ProgressStage.PREPARING])

    def test_balanced_progress_counts_three_samplers(self):
        _, submit = self.run_generate(ImageToVideoParams(self.image, "a wave", quality=Quality.BALANCED))
        self.assertEqual(list(submit.call_args.args[2]), ["39", "40", "41"])
        self.assertEqual(submit.call_args.kwargs["total_steps"], 8)

    def test_random_seed(self):
        result, submit = self.run_generate(ImageToVideoParams(self.image, "a wave"))
        self.assertTrue(0 <= result.actual_seed <= SEED_MAX)
        self.assertEqual(submit.call_args.args[0]["41"]["inputs"]["noise_seed"], result.actual_seed)

    def test_refused_requests(self):
        small = os.path.join(self.tmp, "small.png")
        Image.new("RGB", (100, 100)).save(small)
        cases = [
            ImageToVideoParams("", "a wave"),
            ImageToVideoParams(self.image, " "),
            ImageToVideoParams(self.image, "a wave", resolution="4K"),
            ImageToVideoParams(self.image, "a wave", interpolation=3),
            ImageToVideoParams(self.image, "a wave", fps=24),
            ImageToVideoParams(self.image, "a wave", seed=SEED_MAX + 1),
            ImageToVideoParams(small, "a wave"),
            ImageToVideoParams(os.path.join(self.tmp, "missing.png"), "a wave"),
        ]
        for params in cases:
            with self.subTest(params=params), self.assertRaises(GenerationError):
                self.run_generate(params)

    def test_missing_nodes_hint(self):
        model = ImageToVideoModel()
        process = mock.Mock(poll=mock.Mock(return_value=None))
        with mock.patch.object(comfy_model.comfy_client, "is_ready", return_value=True), \
                mock.patch.object(comfy_model.comfy_client, "missing_nodes", return_value=["FrameInterpolate"]) as missing:
            model._watch_comfy(process)
        self.assertIn("FrameInterpolate", missing.call_args.args[0])
        self.assertIn("frame interpolation", model.setup_progress().error)


if __name__ == "__main__":
    unittest.main()
