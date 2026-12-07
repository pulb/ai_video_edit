# SPDX-License-Identifier: GPL-3.0-or-later
"""Startup checks and the configuration report."""
import os
import tempfile
import unittest
from unittest import mock

from ai_video_edit import app
from ai_video_edit.character_swap import CharacterSwapModel
from ai_video_edit.core.errors import StartupError


class StartTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self._cwd = os.getcwd()
        os.chdir(self.tmp)

    def tearDown(self):
        os.chdir(self._cwd)

    def start(self, env, comfy=True):
        if comfy:
            open("main.py", "w").close()
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(CharacterSwapModel, "start") as start:
            model = app.start_model()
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
        _, start = self.start({"REQUIRE_PASSWORD": "1", "APP_PASSWORD": "pw"})
        start.assert_called_once()

    def test_config_report_hides_secrets(self):
        with mock.patch.dict(os.environ, {"HF_TOKEN": "secret-token", "APP_PASSWORD": "secret-pw"}, clear=True):
            text = app.describe_config(CharacterSwapModel())
        self.assertNotIn("secret", text)
        self.assertIn("HF_TOKEN:", text)
        self.assertIn("6 file(s)", text)


if __name__ == "__main__":
    unittest.main()
