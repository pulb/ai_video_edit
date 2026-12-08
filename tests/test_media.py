# SPDX-License-Identifier: GPL-3.0-or-later
"""The frame grid and canvas rules, and prepare_clip() and to_animated_webp() on clips made here (needs PyAV, which ComfyUI brings)."""
import os
import tempfile
import unittest
from fractions import Fraction

import numpy as np

from ai_video_edit.core.types import MAX_FRAMES, MIN_FRAMES, canvas_size, snap_frames

try:
    import av
    from PIL import Image
except ImportError:  # pragma: no cover
    av = None


class GridTest(unittest.TestCase):
    def test_snap_frames(self):
        self.assertIsNone(snap_frames(MIN_FRAMES - 1))
        self.assertEqual(snap_frames(MIN_FRAMES), MIN_FRAMES)
        self.assertEqual(snap_frames(144), 141)  # 6 s
        self.assertEqual(snap_frames(10_000), MAX_FRAMES)
        for n in range(MIN_FRAMES, 400):
            self.assertEqual(snap_frames(n) % 17, 5)

    def test_canvas_size(self):
        self.assertEqual(canvas_size(1920, 1080), (1344, 768))
        self.assertEqual(canvas_size(640, 360), (1344, 768))
        self.assertEqual(canvas_size(1080, 1920), (768, 1344))
        self.assertEqual(canvas_size(1000, 1000), (768, 768))
        self.assertEqual(canvas_size(1024, 768), (1024, 768))
        self.assertEqual(canvas_size(1920, 1080, "576p (faster)"), (1024, 576))


@unittest.skipIf(av is None, "PyAV is not installed")
class ClipTestCase(unittest.TestCase):
    """Makes test clips; has no tests of its own."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def make(self, name, fps, seconds, size=(320, 180), tone=True):
        """Frame k shows a red bar at x = 4k, so the resampling can be checked."""
        path = os.path.join(self.tmp, name)
        with av.open(path, "w") as out:
            video = out.add_stream("libx264", rate=fps)
            video.width, video.height = size
            video.pix_fmt = "yuv420p"
            sound = out.add_stream("aac", rate=44100, layout="mono") if tone else None
            for k in range(int(fps * seconds)):
                pixels = np.zeros((size[1], size[0], 3), np.uint8)
                pixels[:, (4 * k) % size[0]:(4 * k) % size[0] + 4, 0] = 255
                for packet in video.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
                    out.mux(packet)
            for packet in video.encode():
                out.mux(packet)
            if sound is not None:
                wave = (0.3 * np.sin(2 * np.pi * 440 * np.arange(int(44100 * seconds)) / 44100)).astype(np.float32)[None]
                for offset in range(0, wave.shape[1], 1024):
                    frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(wave[:, offset:offset + 1024]), format="flt", layout="mono")
                    frame.sample_rate, frame.pts, frame.time_base = 44100, offset, Fraction(1, 44100)
                    for packet in sound.encode(frame):
                        out.mux(packet)
                for packet in sound.encode():
                    out.mux(packet)
        return path


class PrepareClipTest(ClipTestCase):
    def test_30fps_clip_is_resampled_and_trimmed(self):
        from ai_video_edit.core.media import prepare_clip

        clip = prepare_clip(self.make("a.mp4", 30, 3))
        self.assertEqual((clip.frames, clip.width, clip.height, clip.has_audio), (56, 320, 180, True))
        with av.open(clip.path) as c:
            stream = c.streams.video[0]
            self.assertEqual(stream.average_rate, 24)
            frames = [f.to_ndarray(format="rgb24") for f in c.decode(stream)]
            self.assertEqual(len(frames), 56)
            for i in (0, 24, 48):  # 1 s at 24 fps is source frame 30
                bar = np.where(frames[i][90, :, 0] > 128)[0]
                self.assertAlmostEqual(int(bar.min()), (4 * round(i * 30 / 24)) % 320, delta=2)
        with av.open(clip.path) as c:
            audio = c.streams.audio[0]
            self.assertEqual((audio.rate, audio.channels), (48000, 2))
            samples = sum(f.samples for f in c.decode(audio))
            self.assertAlmostEqual(samples / 48000, 56 / 24, delta=0.05)

    def test_silent_large_clip_is_scaled_to_the_canvas(self):
        from ai_video_edit.core.media import prepare_clip

        clip = prepare_clip(self.make("b.mp4", 24, 2, size=(1920, 1080), tone=False))
        self.assertEqual((clip.frames, clip.width, clip.height, clip.has_audio), (39, 1344, 768, False))

    def test_refused(self):
        from ai_video_edit.core.media import MediaError, prepare_clip

        with self.assertRaisesRegex(MediaError, "at least"):
            prepare_clip(self.make("c.mp4", 24, 1))
        still = os.path.join(self.tmp, "d.png")
        Image.new("RGB", (64, 64)).save(still)
        with self.assertRaisesRegex(MediaError, "not a video"):
            prepare_clip(still)
        text = os.path.join(self.tmp, "e.mp4")
        with open(text, "w") as f:
            f.write("not a video")
        with self.assertRaises(MediaError):
            prepare_clip(text)


if __name__ == "__main__":
    unittest.main()


class AnimatedWebpTest(ClipTestCase):
    def frames(self, path):
        """The WebP's frames as (bar position, duration in ms), and its loop count."""
        with Image.open(path) as im:
            out = []
            for i in range(im.n_frames):
                im.seek(i)
                im.load()
                bar = np.where(np.asarray(im.convert("RGB"))[90, :, 0] > 128)[0]
                out.append((int(bar.min()), im.info["duration"]))
            return out, im.info.get("loop")

    def test_same_frames_and_timing(self):
        from ai_video_edit.core.media import to_animated_webp

        path = to_animated_webp(self.make("a.mp4", 16, 2, tone=True))
        self.assertTrue(path.endswith(".webp"))
        frames, loop = self.frames(path)
        self.assertEqual(loop, 0)  # forever
        self.assertEqual(len(frames), 32)
        self.assertAlmostEqual(sum(d for _, d in frames), 2000, delta=2)
        for k in (0, 5, 31):
            self.assertAlmostEqual(frames[k][0], 4 * k, delta=2)

    def test_fast_video_keeps_every_second_frame(self):
        from ai_video_edit.core.media import WEBP_MAX_FPS, to_animated_webp

        frames, _ = self.frames(to_animated_webp(self.make("a.mp4", 96, 1, tone=False)))
        self.assertEqual(len(frames), 48)
        self.assertGreaterEqual(min(d for _, d in frames), 1000 // WEBP_MAX_FPS)
        self.assertAlmostEqual(sum(d for _, d in frames), 1000, delta=2)
        for k in (0, 10, 47):
            self.assertAlmostEqual(frames[k][0], (4 * 2 * k) % 320, delta=2)

    def test_refused(self):
        from ai_video_edit.core.media import MediaError, to_animated_webp
        from ai_video_edit.core.paths import WORK_DIR

        before = set(WORK_DIR.iterdir())
        not_a_video = os.path.join(self.tmp, "x.mp4")
        with open(not_a_video, "w") as f:
            f.write("no video")
        with self.assertRaises(MediaError):
            to_animated_webp(not_a_video)
        self.assertEqual(set(WORK_DIR.iterdir()), before)  # nothing left behind
