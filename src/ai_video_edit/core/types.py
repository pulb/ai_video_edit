# SPDX-License-Identifier: GPL-3.0-or-later
"""
Data contracts between the UI (ui/) and the models (character_swap.py,
image_to_video.py, animate.py), MiniMax-H3's frame and canvas rules (ComfyUI's
comfy_extras/nodes_minimax_h3.py) and Wan's (comfy_extras/nodes_wan.py).
"""
import math
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

FPS = 24
CANVAS_MULTIPLE = 32
# The generated length, in frames at 24 fps: MiniMax-H3 generates 17k + 5 frames.
MIN_FRAMES = 39  # 1.6 s
MAX_FRAMES = 328  # 13.7 s; the Space this follows generates 2 to 14 s
BEST_SECONDS = (3, 5)  # the LoRA's card: short continuous shots work best
MIN_IMAGE_SIDE = 256
SEED_MAX = 2 ** 64 - 1
DEFAULT_SEED = 904231  # the LoRA training run's sample seed

# Generation size: the short edge of the canvas, which follows the clip's aspect ratio.
RESOLUTIONS = {"768p": (768, 768 * 1344), "576p (faster)": (576, 576 * 1024)}
DEFAULT_RESOLUTION = "768p"

DEFAULT_PROMPT = (
    "Replace the selected person in <Video 1> with the character in <Picture 1>. Keep the reference character's "
    "face, hair and clothing. Follow the source performance's pose, gaze, expression and movement. Preserve the "
    "scene and the other people."
)


# Wan 2.2 image-to-video: 16 fps, 4k + 1 frames, each side a multiple of 16.
I2V_FPS = 16
I2V_FRAME_STEP = 4
I2V_CANVAS_MULTIPLE = 16
I2V_MIN_SECONDS = 1.0
I2V_MAX_SECONDS = 10.0  # 161 frames; Wan 2.2 is trained on 81 (5 s), longer videos can loop or drift
I2V_DEFAULT_SECONDS = 5.0
# Generation size: the canvas has the area of (long, short) and the start image's aspect ratio, clamped to long : short.
I2V_RESOLUTIONS = {"480p": (832, 480), "720p (slower)": (1280, 720)}
I2V_DEFAULT_RESOLUTION = "480p"
# Frame interpolation (RIFE): the generated frames are multiplied by this, and so is the frame rate.
INTERPOLATIONS = (1, 2, 4)
DEFAULT_INTERPOLATION = 2
# Wan 2.2's own default negative prompt (its ComfyUI templates').
DEFAULT_NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，"
    "多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)


class Quality(Enum):
    """Turbo: a model's few-step LoRA recipe; Full: its regular sampling without it (see the models' RECIPES)."""

    TURBO = "turbo"
    FULL = "full"


class Soundtrack(Enum):
    ORIGINAL = "original"  # the source clip's own sound, trimmed to the result
    GENERATED = "generated"  # the sound MiniMax-H3 generated with the video


@dataclass(frozen=True)
class FrameGrid:
    """The clip lengths a model takes, in frames at 24 fps: step × k + remainder, from min_frames to max_frames."""

    step: int
    remainder: int
    min_frames: int
    max_frames: int

    def snap(self, source_frames: int) -> Optional[int]:
        """The generated length for a clip of source_frames: the longest on the grid within it and max_frames, None if too short."""
        n = min(source_frames, self.max_frames)
        while n >= self.min_frames and n % self.step != self.remainder:
            n -= 1
        return n if n >= self.min_frames else None


SWAP_GRID = FrameGrid(17, 5, MIN_FRAMES, MAX_FRAMES)


def snap_frames(source_frames: int) -> Optional[int]:
    """The character swap's length for a clip of source_frames at 24 fps (17k + 5 frames), None if too short."""
    return SWAP_GRID.snap(source_frames)


# Wan-Animate-2: the driving video at 24 fps (as its reference inference
# script), 4k + 1 frames. Up to 81 frames are generated in one window; a
# longer video in overlapping windows of 81 (ComfyUI's context windows, as in
# its Wan Animate 2 template), which costs memory per window.
ANIMATE_GRID = FrameGrid(4, 1, 17, 161)  # 0.7 to 6.7 s
ANIMATE_WINDOW_FRAMES = 81
DEFAULT_ANIMATE_PROMPT = "Character appearance description: \nBackground description: "
MAX_POSE_STRENGTH = 2.0


def canvas_size(width: int, height: int, resolution: str = DEFAULT_RESOLUTION) -> Tuple[int, int]:
    """
    The generation's (width, height) for a clip of this shape: the given short
    edge, its area capped like MiniMax-H3's own 768p canvas (adapt_canvas() in
    ComfyUI), each side a multiple of 32.
    """
    short_edge, max_pixels = RESOLUTIONS[resolution]
    ratio = width / height
    w, h = (short_edge * ratio, short_edge) if ratio >= 1 else (short_edge, short_edge / ratio)
    if w * h > max_pixels:
        scale = math.sqrt(max_pixels / (w * h))
        w, h = w * scale, h * scale
    return (max(CANVAS_MULTIPLE, round(w / CANVAS_MULTIPLE) * CANVAS_MULTIPLE),
            max(CANVAS_MULTIPLE, round(h / CANVAS_MULTIPLE) * CANVAS_MULTIPLE))


def i2v_frames(seconds: float) -> int:
    """The number of frames (4k + 1, at 16 fps) for a video of about this length, within I2V_MIN/MAX_SECONDS."""
    seconds = min(max(seconds, I2V_MIN_SECONDS), I2V_MAX_SECONDS)
    return round(seconds * I2V_FPS / I2V_FRAME_STEP) * I2V_FRAME_STEP + 1


def i2v_canvas_size(width: int, height: int, resolution: str = I2V_DEFAULT_RESOLUTION) -> Tuple[int, int]:
    """
    The generation's (width, height) for a start image of this shape: the area
    of the resolution's (long, short), the image's aspect ratio clamped to
    long : short (WanImageToVideo crops the image to the canvas' centre), each
    side a multiple of 16.
    """
    long_side, short_side = I2V_RESOLUTIONS[resolution]
    ratio = min(max(width / height, short_side / long_side), long_side / short_side)
    area = long_side * short_side
    w, h = math.sqrt(area * ratio), math.sqrt(area / ratio)
    return (max(I2V_CANVAS_MULTIPLE, round(w / I2V_CANVAS_MULTIPLE) * I2V_CANVAS_MULTIPLE),
            max(I2V_CANVAS_MULTIPLE, round(h / I2V_CANVAS_MULTIPLE) * I2V_CANVAS_MULTIPLE))


@dataclass(frozen=True)
class SwapParams:
    """One generation. seed None means a random one."""

    video_path: str
    image_path: str
    prompt: str = DEFAULT_PROMPT
    resolution: str = DEFAULT_RESOLUTION
    quality: Quality = Quality.TURBO
    lora_strength: float = 1.0
    detailed_reference: bool = False  # the photo at up to 2048 px short edge instead of the canvas' size: slower
    soundtrack: Soundtrack = Soundtrack.ORIGINAL
    seed: Optional[int] = None


@dataclass(frozen=True)
class ImageToVideoParams:
    """One image-to-video generation. end_image_path, if set, is the last frame; seed None means a random one."""

    image_path: str
    prompt: str
    end_image_path: Optional[str] = None
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT
    seconds: float = I2V_DEFAULT_SECONDS
    resolution: str = I2V_DEFAULT_RESOLUTION
    quality: Quality = Quality.TURBO
    interpolation: int = DEFAULT_INTERPOLATION
    seed: Optional[int] = None


def animate_prompt_given(prompt: str) -> bool:
    """Whether the prompt says more than DEFAULT_ANIMATE_PROMPT's headings."""
    for heading in DEFAULT_ANIMATE_PROMPT.split("\n"):
        prompt = prompt.replace(heading.strip(), "")
    return bool(prompt.strip())


@dataclass(frozen=True)
class AnimateParams:
    """
    One character animation: the character in image_path performs the motion
    of the video at video_path. prompt describes the character's appearance
    and the background, motion_prompt (optional) the motion. seed None means a random one.
    """

    video_path: str
    image_path: str
    prompt: str = DEFAULT_ANIMATE_PROMPT
    motion_prompt: str = ""
    resolution: str = I2V_DEFAULT_RESOLUTION
    pose_strength: float = 1.0
    seed: Optional[int] = None


class ProgressStage(Enum):
    PREPARING = "preparing"  # converting the inputs, uploading them to ComfyUI
    QUEUED = "queued"  # waiting in ComfyUI's queue behind another generation
    LOADING = "loading"  # loading the models, encoding the prompt and the references
    SAMPLING = "sampling"  # the samplers' steps
    FINISHING = "finishing"  # decoding, interpolating and saving the video


@dataclass(frozen=True)
class GenerationProgress:
    """How far one generation is. step and total are set while sampling."""

    stage: ProgressStage
    step: Optional[int] = None
    total: Optional[int] = None


@dataclass(frozen=True)
class GenerationResult:
    video_path: str
    actual_seed: int


@dataclass(frozen=True)
class SetupProgress:
    """How far the background setup (downloads, the start of ComfyUI) is."""

    done: bool = True
    message: str = ""
    error: Optional[str] = None
    fraction: Optional[float] = None
