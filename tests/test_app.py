# SPDX-License-Identifier: GPL-3.0-or-later
"""Startup checks and the configuration report."""
import os
import tempfile
import unittest
from unittest import mock

from ai_video_edit import app
from ai_video_edit.character_swap import CharacterSwapModel
from ai_video_edit.comfy_model import ComfyModel
from ai_video_edit.core.errors import StartupError
from ai_video_edit.image_to_video import ImageToVideoModel


class StartTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self._cwd = os.getcwd()
        os.chdir(self.tmp)

    def tearDown(self):
        os.chdir(self._cwd)

    def start(self, env, comfy=True, workflow=None):
        if comfy:
            open("main.py", "w").close()
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(ComfyModel, "start") as start:
            model = app.start_model(workflow)
        return model, start

    def test_requires_the_password_when_asked_to(self):
        with self.assertRaises(StartupError) as caught:
            self.start({"REQUIRE_PASSWORD": "1"})
        self.assertEqual(caught.exception.area, "Password")

    def test_requires_comfyui(self):
        with self.assertRaises(StartupError) as caught:
            self.start({}, comfy=False)
        self.assertEqual(caught.exception.area, "ComfyUI")

    def test_invalid_settings(self):
        for env in ({"COMFY_GENERATION_MAX_TIME": "-1"}, {"DOWNLOAD_CONNECTIONS": "many"}, {"COMFY_EXTRA_ARGS": "'unclosed"}):
            with self.subTest(env=env), self.assertRaises(StartupError) as caught:
                self.start(env)
            self.assertEqual(caught.exception.area, "Configuration")

    def test_starts(self):
        model, start = self.start({"REQUIRE_PASSWORD": "1", "APP_PASSWORD": "pw"})
        start.assert_called_once()
        self.assertIsInstance(model, CharacterSwapModel)

    def test_workflow_choice(self):
        model, _ = self.start({"MODEL_WORKFLOW": "wan22_i2v"})
        self.assertIsInstance(model, ImageToVideoModel)
        model, _ = self.start({"MODEL_WORKFLOW": "wan22_i2v"}, workflow="character_swap")
        self.assertIsInstance(model, CharacterSwapModel)
        with self.assertRaises(StartupError) as caught:
            self.start({"MODEL_WORKFLOW": "nope"})
        self.assertEqual(caught.exception.area, "Workflow")
        self.assertNotIn("nope", caught.exception.detail)

    def test_list_workflows(self):
        with mock.patch("builtins.print") as printed:
            app.main(["--list-workflows"])
        self.assertIn("wan22_i2v: Wan 2.2 I2V A14B", printed.call_args.args[0])

    def test_config_report_hides_secrets(self):
        with mock.patch.dict(os.environ, {"HF_TOKEN": "secret-token", "APP_PASSWORD": "secret-pw"}, clear=True):
            text = app.describe_config(CharacterSwapModel())
        self.assertNotIn("secret", text)
        self.assertIn("HF_TOKEN:", text)
        self.assertIn("6 file(s)", text)


if __name__ == "__main__":
    unittest.main()
