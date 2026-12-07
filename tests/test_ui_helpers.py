# SPDX-License-Identifier: GPL-3.0-or-later
"""The UI's pure helpers (no NiceGUI needed)."""
import os
import unittest
from unittest import mock

from ai_video_edit.core.types import GenerationProgress, ProgressStage
from ai_video_edit.ui import helpers


class HelpersTest(unittest.TestCase):
    def test_describe_progress(self):
        self.assertEqual(helpers.describe_progress(GenerationProgress(ProgressStage.PREPARING), 5), "Preparing the inputs… · 0:05")
        sampling = GenerationProgress(ProgressStage.SAMPLING, 3, 8)
        self.assertEqual(helpers.describe_progress(sampling, 75), "Generating: step 3 of 8 · 1:15")
        self.assertEqual(helpers.describe_progress(sampling, 1, cancelling=True), "Cancelling… · 0:01")
        self.assertEqual(helpers.progress_fraction(sampling), 3 / 8)
        self.assertIsNone(helpers.progress_fraction(GenerationProgress(ProgressStage.LOADING)))

    def test_duration_problem(self):
        self.assertIsNone(helpers.duration_problem(None))
        self.assertIsNone(helpers.duration_problem(1.625))
        self.assertIsNone(helpers.duration_problem(60))
        self.assertIn("at least 1.6", helpers.duration_problem(1.5))

    def test_describe_video(self):
        self.assertEqual(helpers.describe_video(None, None, None, "768p"), "")
        self.assertEqual(helpers.describe_video(6, 640, 360, "768p"), "6.0 s · 640 × 360 · swaps 5.9 s at 1344 × 768")
        self.assertEqual(helpers.describe_video(20, 1080, 1920, "576p (faster)"),
                         "20.0 s · 1080 × 1920 · swaps the first 13.7 s at 576 × 1024")
        self.assertEqual(helpers.describe_video(1, None, None, "768p"), "1.0 s")

    def test_describe_i2v(self):
        self.assertEqual(helpers.describe_i2v(None, "480p", 5, 1), "5.0 s: 81 frames, 16 fps")
        self.assertEqual(helpers.describe_i2v((1920, 1080), "480p", 5, 2),
                         "5.0 s: 81 frames at 832 × 480, 16 fps, interpolated to 32 fps")
        self.assertEqual(helpers.describe_i2v((1000, 1000), "720p (slower)", 10, 4),
                         "10.0 s: 161 frames at 960 × 960, 16 fps, interpolated to 64 fps")

    def test_animate_video(self):
        from ai_video_edit.core.types import ANIMATE_GRID, i2v_canvas_size

        self.assertIn("at least 0.7", helpers.duration_problem(0.5, ANIMATE_GRID))
        self.assertEqual(helpers.describe_video(10, 1920, 1080, "480p", ANIMATE_GRID, "animates", i2v_canvas_size),
                         "10.0 s · 1920 × 1080 · animates the first 6.7 s at 832 × 480")

    def test_storage_secret(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            a, b = helpers.storage_secret("pw"), helpers.storage_secret("other")
            self.assertNotEqual(a, b)
            self.assertNotIn("pw", a)
        with mock.patch.dict(os.environ, {"APP_STORAGE_SECRET": "fixed"}):
            self.assertEqual(helpers.storage_secret("pw"), "fixed")


if __name__ == "__main__":
    unittest.main()
