# SPDX-License-Identifier: GPL-3.0-or-later
"""The bundled workflow and file list, build_workflow() and CharacterSwapModel (with the setup comfy_model.py gives it), with ComfyUI stubbed out."""
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from ai_video_edit import character_swap, comfy_model
from ai_video_edit.character_swap import CharacterSwapModel, build_workflow
from ai_video_edit.core.errors import GenerationError
from ai_video_edit.core.media import PreparedClip
from ai_video_edit.core.types import SEED_MAX, GenerationResult, ProgressStage, Quality, Soundtrack, SwapParams

CLIP = PreparedClip("/work/clip.mp4", frames=124, width=1344, height=768, has_audio=True)
SILENT = PreparedClip("/work/clip.mp4", frames=90, width=480, height=852, has_audio=False)


def template() -> dict:
    return comfy_model.load_data("character_swap", "workflow")


def load_models() -> dict:
    return comfy_model.load_data("character_swap", "files")


def links(wf: dict) -> set:
    return {tuple(v) for node in wf.values() for v in node["inputs"].values() if isinstance(v, list)}


def assert_closed(case: unittest.TestCase, wf: dict) -> None:
    """Every link points at a node that is in the workflow."""
    for node_id, _ in links(wf):
        case.assertIn(node_id, wf)


class FilesTest(unittest.TestCase):
    def test_workflow_names_the_files_of_the_model_list(self):
        names = {f["name"] for f in load_models()["files"]}
        wf = template()
        used = {wf["10"]["inputs"]["unet_name"], wf["12"]["inputs"]["lora_name"], wf["13"]["inputs"]["lora_name"],
                wf["20"]["inputs"]["clip_name"], wf["21"]["inputs"]["vae_name"], wf["22"]["inputs"]["vae_name"]}
        self.assertEqual(used, names)

    def test_model_list_entries_are_complete(self):
        for f in load_models()["files"]:
            self.assertTrue(f["url"].startswith("https://huggingface.co/"), f)
            self.assertTrue(f["url"].endswith("/" + f["name"]), f)
            self.assertEqual(len(f["sha256"]), 64)
            self.assertGreater(f["size"], 0)
            self.assertTrue(f["folder"].startswith("models/"))

    def test_template_is_closed(self):
        assert_closed(self, template())


class BuildWorkflowTest(unittest.TestCase):
    def build(self, clip=CLIP, **kwargs):
        params = SwapParams("v.mp4", "c.png", **kwargs)
        wf = build_workflow(template(), clip, "clip_up.mp4", "c_up.png", params, 7)
        assert_closed(self, wf)
        return wf

    def test_defaults_are_the_turbo_recipe(self):
        wf = self.build(prompt=" swap the man ")
        self.assertEqual(wf["1"]["inputs"]["file"], "clip_up.mp4")
        self.assertEqual(wf["3"]["inputs"]["image"], "c_up.png")
        ref = wf["30"]["inputs"]
        self.assertEqual((ref["prompt"], ref["width"], ref["height"], ref["length"], ref["ref_image_size"]),
                         ("swap the man", 1344, 768, 124, "match"))
        self.assertEqual(ref["ref_video_audios.ref_video_audio_0"], ["2", 1])
        self.assertEqual(wf["13"]["inputs"]["model"], ["12", 0])
        self.assertEqual(wf["42"]["inputs"]["sampler_name"], "er_sde")
        self.assertEqual((wf["43"]["inputs"]["scheduler"], wf["43"]["inputs"]["steps"]), ("normal", 8))
        self.assertEqual(wf["40"]["inputs"]["noise_seed"], 7)
        self.assertEqual(wf["52"]["inputs"]["audio"], ["2", 1])  # the original sound
        self.assertNotIn("51", wf)

    def test_full_quality_drops_the_turbo_lora(self):
        wf = self.build(quality=Quality.FULL, lora_strength=0.5)
        self.assertNotIn("12", wf)
        self.assertEqual(wf["13"]["inputs"]["model"], ["11", 0])
        self.assertEqual(wf["13"]["inputs"]["strength_model"], 0.5)
        self.assertEqual((wf["42"]["inputs"]["sampler_name"], wf["43"]["inputs"]["scheduler"], wf["43"]["inputs"]["steps"]),
                         ("res_multistep", "simple", 20))

    def test_generated_sound(self):
        wf = self.build(soundtrack=Soundtrack.GENERATED)
        self.assertEqual(wf["52"]["inputs"]["audio"], ["51", 0])

    def test_silent_clip(self):
        for soundtrack in Soundtrack:
            wf = self.build(SILENT, soundtrack=soundtrack)
            self.assertNotIn("ref_video_audios.ref_video_audio_0", wf["30"]["inputs"])
            if soundtrack is Soundtrack.ORIGINAL:
                self.assertNotIn("audio", wf["52"]["inputs"])
                self.assertNotIn("51", wf)

    def test_canvas_follows_the_clip_and_resolution(self):
        wf = self.build(SILENT, resolution="576p (faster)", detailed_reference=True)
        ref = wf["30"]["inputs"]
        self.assertEqual((ref["width"], ref["height"], ref["length"], ref["ref_image_size"]), (576, 1024, 90, "max"))

    def test_template_is_not_changed(self):
        self.build(quality=Quality.FULL, soundtrack=Soundtrack.GENERATED)
        self.assertEqual(template()["12"]["class_type"], "LoraLoaderModelOnly")


class SetupTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self._cwd = os.getcwd()
        os.chdir(self.tmp)

    def tearDown(self):
        os.chdir(self._cwd)

    def test_all_files_missing_are_downloaded(self):
        model = CharacterSwapModel()
        self.assertEqual(len(model.pending_downloads()), len(load_models()["files"]))
        self.assertGreater(model.download_size(), 40e9)

    def test_present_files_are_not_downloaded(self):
        for f in load_models()["files"]:
            path = Path(f["folder"]) / f["name"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")
        model = CharacterSwapModel()
        self.assertEqual(model.pending_downloads(), [])
        with mock.patch.object(model, "_launch_comfy") as launch:
            model.start()
        launch.assert_called_once()

    def test_downloads_then_comfy(self):
        model = CharacterSwapModel()
        done = threading.Event()

        def fake_run(items, status, cancel, on_done):
            status.message = "Downloading"
            self.assertFalse(model.setup_progress().done)
            on_done()
            status.finished.set()
            done.set()

        with mock.patch.object(comfy_model.downloads, "run_downloads", side_effect=fake_run), \
                mock.patch.object(model, "_launch_comfy") as launch:
            model.start()
            done.wait(5)
        launch.assert_called_once()

    def test_failed_download_is_an_error(self):
        model = CharacterSwapModel()
        model._download_status = comfy_model.downloads.DownloadStatus()
        model._download_status.fail("HTTP 404")
        self.assertIn("HTTP 404", model.setup_progress().error)

    def test_watch(self):
        cases = [
            (dict(poll=1), None, "exit code 1"),
            (dict(poll=None), ["MiniMaxH3ReferenceToVideo"], "MiniMax-H3 support"),
            (dict(poll=None), [], None),
        ]
        for proc, missing, error in cases:
            model = CharacterSwapModel()
            process = mock.Mock(poll=mock.Mock(return_value=proc["poll"]))
            model._process = process
            with mock.patch.object(comfy_model.comfy_client, "is_ready", return_value=True), \
                    mock.patch.object(comfy_model.comfy_client, "missing_nodes", return_value=missing):
                model._watch_comfy(process)
            progress = model.setup_progress()
            if error:
                self.assertIn(error, progress.error)
            else:
                self.assertTrue(progress.done)
                self.assertIsNone(progress.error)


def ready_model() -> CharacterSwapModel:
    model = CharacterSwapModel()
    model._process = mock.Mock()
    model._ready.set()
    return model


class GenerateTest(unittest.TestCase):
    def run_generate(self, params, **kwargs):
        model = ready_model()
        with mock.patch.object(character_swap, "prepare_clip", return_value=CLIP), \
                mock.patch.object(comfy_model.comfy_client, "upload_file", side_effect=lambda p: "up_" + Path(p).name), \
                mock.patch.object(comfy_model.comfy_client, "submit_workflow_and_wait", return_value="pid") as submit, \
                mock.patch.object(comfy_model.comfy_client, "fetch_output_video", return_value="/work/out.mp4"):
            result = model.generate(params, **kwargs)
        return result, submit

    def test_submits_and_returns_the_video(self):
        stages = []
        result, submit = self.run_generate(SwapParams("v.mp4", "c.png", seed=99), on_progress=lambda p: stages.append(p.stage))
        self.assertEqual(result, GenerationResult("/work/out.mp4", 99))
        workflow, _client_id, samplers = submit.call_args.args[:3]
        self.assertEqual(list(samplers), [character_swap.SAMPLER_NODE])
        self.assertEqual(submit.call_args.kwargs["total_steps"], 8)
        self.assertEqual(workflow["1"]["inputs"]["file"], "up_clip.mp4")
        self.assertEqual(workflow["3"]["inputs"]["image"], "up_c.png")
        self.assertEqual(stages, [ProgressStage.PREPARING])

    def test_random_seed(self):
        result, submit = self.run_generate(SwapParams("v.mp4", "c.png", seed=None))
        self.assertTrue(0 <= result.actual_seed <= SEED_MAX)
        self.assertEqual(submit.call_args.args[0]["40"]["inputs"]["noise_seed"], result.actual_seed)

    def test_clip_problem_is_a_generation_error(self):
        model = ready_model()
        with mock.patch.object(character_swap, "prepare_clip", side_effect=character_swap.MediaError("too short")):
            with self.assertRaisesRegex(GenerationError, "too short"):
                model.generate(SwapParams("v.mp4", "c.png"))

    def test_refused_requests(self):
        cases = [
            SwapParams("", "c.png"),
            SwapParams("v.mp4", ""),
            SwapParams("v.mp4", "c.png", prompt="  "),
            SwapParams("v.mp4", "c.png", resolution="4K"),
            SwapParams("v.mp4", "c.png", quality=Quality.BALANCED),
            SwapParams("v.mp4", "c.png", lora_strength=3),
            SwapParams("v.mp4", "c.png", seed=-1),
        ]
        for params in cases:
            with self.subTest(params=params), self.assertRaises(GenerationError):
                self.run_generate(params)

    def test_refused_while_setting_up(self):
        model = CharacterSwapModel()
        model._process = mock.Mock()
        with self.assertRaisesRegex(GenerationError, "still being set up"):
            model.generate(SwapParams("v.mp4", "c.png"))


if __name__ == "__main__":
    unittest.main()
