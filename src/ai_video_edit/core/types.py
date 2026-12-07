# SPDX-License-Identifier: GPL-3.0-or-later
"""
Data contracts between the UI (ui/) and the model (character_swap.py), and
MiniMax-H3's frame and canvas rules (ComfyUI's comfy_extras/nodes_minimax_h3.py).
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


class Quality(Enum):
    """The two sampling recipes of the LoRA's author (see character_swap.py)."""

    TURBO = "turbo"
    FULL = "full"


class Soundtrack(Enum):
    ORIGINAL = "original"  # the source clip's own sound, trimmed to the result
    GENERATED = "generated"  # the sound MiniMax-H3 generated with the video


def snap_frames(source_frames: int) -> Optional[int]:
    """The generated length for a clip of source_frames at 24 fps: the longest 17k + 5 within it and MAX_FRAMES, None if shorter than MIN_FRAMES."""
    n = min(source_frames, MAX_FRAMES)
    while n >= MIN_FRAMES and n % 17 != 5:
        n -= 1
    return n if n >= MIN_FRAMES else None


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


class ProgressStage(Enum):
    PREPARING = "preparing"  # converting the clip, uploading to ComfyUI
    QUEUED = "queued"  # waiting in ComfyUI's queue behind another generation
    LOADING = "loading"  # loading the models, encoding the prompt and the references
    SAMPLING = "sampling"  # the sampler's steps
    FINISHING = "finishing"  # decoding and saving the video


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
