# SPDX-License-Identifier: GPL-3.0-or-later
"""The Wan-Animate-2 workflow and file list, its frame grid, build_workflow() and AnimateModel, with ComfyUI stubbed out."""
import unittest
from pathlib import Path
from unittest import mock

from ai_video_edit import animate, comfy_model
from ai_video_edit.animate import AnimateModel, build_workflow
from ai_video_edit.core.errors import GenerationError
from ai_video_edit.core.media import PreparedClip
from ai_video_edit.core.types import ANIMATE_GRID, SEED_MAX, AnimateParams, GenerationResult, ProgressStage

SHORT = PreparedClip("/work/clip.mp4", frames=81, width=1080, height=1920, has_audio=True)
LONG = PreparedClip("/work/clip.mp4", frames=161, width=1344, height=768, has_audio=False)


def template() -> dict:
    return comfy_model.load_data("wan_animate2", "workflow")


def assert_closed(case: unittest.TestCase, wf: dict) -> None:
    """Every link points at a node that is in the workflow."""
    for node in wf.values():
        for value in node["inputs"].values():
            if isinstance(value, list):
                case.assertIn(value[0], wf)


class GridTest(unittest.TestCase):
    def test_grid(self):
        self.assertIsNone(ANIMATE_GRID.snap(16))
        self.assertEqual(ANIMATE_GRID.snap(17), 17)
        self.assertEqual(ANIMATE_GRID.snap(100), 97)
        self.assertEqual(ANIMATE_GRID.snap(10_000), 161)
        for n in range(17, 300):
            self.assertEqual(ANIMATE_GRID.snap(n) % 4, 1)


class FilesTest(unittest.TestCase):
    def test_workflow_names_the_files_of_the_file_list(self):
        wf = template()
        used = {wf["10"]["inputs"]["unet_name"], wf["20"]["inputs"]["clip_name"], wf["21"]["inputs"]["vae_name"],
                wf["22"]["inputs"]["clip_name"]}
        files = comfy_model.load_data("wan_animate2", "files")["files"]
        self.assertEqual(used, {f["name"] for f in files})
        for f in files:
            self.assertTrue(f["url"].startswith("https://huggingface.co/Comfy-Org/Wan-Animate-2/resolve/main/"), f)
            self.assertTrue(f["url"].endswith(f"/{Path(f['folder']).name}/{f['name']}"), f)
            self.assertEqual(len(f["sha256"]), 64)

    def test_shares_the_text_encoder_with_wan22(self):
        wan22 = {f["name"]: f["sha256"] for f in comfy_model.load_data("wan22_i2v", "files")["files"]}
        encoder = [f for f in comfy_model.load_data("wan_animate2", "files")["files"] if f["role"] == "text_encoder"][0]
        self.assertEqual(wan22[encoder["name"]], encoder["sha256"])


class BuildWorkflowTest(unittest.TestCase):
    def build(self, clip=SHORT, canvas=(480, 832), **kwargs):
        params = AnimateParams("v.mp4", "c.png", prompt=kwargs.pop("prompt", " a robot "), **kwargs)
        wf = build_workflow(template(), clip, "clip_up.mp4", "c_up.png", canvas, params, 7)
        assert_closed(self, wf)
        return wf

    def test_one_window(self):
        wf = self.build(motion_prompt=" dancing ", pose_strength=0.8)
        self.assertEqual((wf["1"]["inputs"]["file"], wf["3"]["inputs"]["image"]), ("clip_up.mp4", "c_up.png"))
        for node in ("4", "5"):
            self.assertEqual((wf[node]["inputs"]["width"], wf[node]["inputs"]["height"], wf[node]["inputs"]["crop"]), (480, 832, "center"))
        self.assertEqual((wf["23"]["inputs"]["text"], wf["25"]["inputs"]["text"]), ("a robot", "dancing"))
        cond = wf["30"]["inputs"]
        self.assertEqual((cond["width"], cond["height"], cond["length"], cond["pose_strength"]), (480, 832, 81, 0.8))
        self.assertEqual(cond["positive_pose"], ["25", 0])
        self.assertNotIn("11", wf)
        self.assertEqual((wf["12"]["inputs"]["model"], wf["12"]["inputs"]["device"]), (["10", 0], "gpu"))
        sampler = wf["42"]["inputs"]
        self.assertEqual((sampler["noise_seed"], sampler["cfg"], sampler["model"]), (7, 1.0, ["13", 0]))
        self.assertEqual((wf["41"]["inputs"]["steps"], wf["40"]["inputs"]["sampler_name"]), (animate.STEPS, "lcm"))
        self.assertEqual(wf["53"]["inputs"]["audio"], ["2", 1])
        self.assertEqual(wf["53"]["inputs"]["fps"], 24.0)

    def test_long_silent_video_without_motion_prompt(self):
        wf = self.build(LONG, canvas=(832, 480))
        self.assertEqual(wf["30"]["inputs"]["length"], 161)
        self.assertEqual(wf["12"]["inputs"]["model"], ["11", 0])
        self.assertEqual(wf["12"]["inputs"]["device"], "cpu")
        self.assertNotIn("25", wf)
        self.assertNotIn("positive_pose", wf["30"]["inputs"])
        self.assertNotIn("audio", wf["53"]["inputs"])

    def test_template_is_not_changed(self):
        self.build(LONG)
        self.assertIn("11", template())


def ready_model() -> AnimateModel:
    model = AnimateModel()
    model._process = mock.Mock()
    model._ready.set()
    return model


class GenerateTest(unittest.TestCase):
    def run_generate(self, params, **kwargs):
        model = ready_model()
        with mock.patch.object(animate, "prepare_clip", return_value=SHORT) as prepare, \
                mock.patch.object(comfy_model.comfy_client, "upload_file", side_effect=lambda p: "up_" + Path(p).name), \
                mock.patch.object(comfy_model.comfy_client, "submit_workflow_and_wait", return_value="pid") as submit, \
                mock.patch.object(comfy_model.comfy_client, "fetch_output_video", return_value="/work/out.mp4"):
            result = model.generate(params, **kwargs)
        return result, submit, prepare

    def test_submits_and_returns_the_video(self):
        stages = []
        result, submit, prepare = self.run_generate(AnimateParams("v.mp4", "c.png", prompt="a robot", seed=99), on_progress=lambda p: stages.append(p.stage))
        self.assertEqual(result, GenerationResult("/work/out.mp4", 99))
        self.assertIs(prepare.call_args.args[1], ANIMATE_GRID)
        workflow, _client_id, samplers = submit.call_args.args[:3]
        self.assertEqual(list(samplers), [animate.SAMPLER_NODE])
        self.assertEqual(submit.call_args.kwargs["total_steps"], animate.STEPS)
        self.assertEqual((workflow["30"]["inputs"]["width"], workflow["30"]["inputs"]["height"]), (480, 832))
        self.assertEqual(stages, [ProgressStage.PREPARING])

    def test_random_seed(self):
        result, submit, _ = self.run_generate(AnimateParams("v.mp4", "c.png", prompt="a robot"))
        self.assertTrue(0 <= result.actual_seed <= SEED_MAX)
        self.assertEqual(submit.call_args.args[0]["42"]["inputs"]["noise_seed"], result.actual_seed)

    def test_refused_requests(self):
        cases = [
            AnimateParams("", "c.png", prompt="a robot"),
            AnimateParams("v.mp4", "", prompt="a robot"),
            AnimateParams("v.mp4", "c.png", prompt=" "),
            AnimateParams("v.mp4", "c.png", prompt="Character appearance description: \nBackground description:  "),
            AnimateParams("v.mp4", "c.png", prompt="a robot", resolution="4K"),
            AnimateParams("v.mp4", "c.png", prompt="a robot", pose_strength=3),
            AnimateParams("v.mp4", "c.png", prompt="a robot", seed=-1),
        ]
        for params in cases:
            with self.subTest(params=params), self.assertRaises(GenerationError):
                self.run_generate(params)

    def test_clip_problem_is_a_generation_error(self):
        model = ready_model()
        with mock.patch.object(animate, "prepare_clip", side_effect=animate.MediaError("too short")):
            with self.assertRaisesRegex(GenerationError, "too short"):
                model.generate(AnimateParams("v.mp4", "c.png", prompt="a robot"))


if __name__ == "__main__":
    unittest.main()
