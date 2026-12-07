# SPDX-License-Identifier: GPL-3.0-or-later
"""Constants and helpers shared by the UI."""
import hashlib
import os
from typing import Optional, Tuple

from ai_video_edit.core.errors import GenerationError
from ai_video_edit.core.types import (
    FPS, I2V_FPS, MAX_FRAMES, MIN_FRAMES, GenerationProgress, ProgressStage, canvas_size, i2v_canvas_size, i2v_frames,
    snap_frames,
)

# This app's one accent colour: the UI reads its purple from here.
PRIMARY_COLOR = "#7c3aed"

# The grey frame of the upload boxes and of the text and select fields, and the
# lighter grey a field's frame turns while the pointer is over it.
FRAME_BORDER = "#444"
FRAME_BORDER_HOVER = "#888"

HOST = "0.0.0.0"
PORT = 7860

# Newest work-dir files trim_work_dir() never deletes: the files of the
# generation that just finished (the prepared clip, ComfyUI's copies of the
# uploads, its output, the fetched result). The files the page still uses are
# protected separately.
RECENT_FILES_KEPT = 8

# Fixed because the secret must be the same after a restart; APP_STORAGE_SECRET
# replaces the whole derivation with a random value.
_SECRET_SALT = b"ai-video-edit/session-secret/v1"
_SECRET_ITERATIONS = 200_000


def storage_secret(password: str) -> str:
    """The secret that signs the session cookie: APP_STORAGE_SECRET, else a salted PBKDF2 hash of the password."""
    configured = os.environ.get("APP_STORAGE_SECRET")
    if configured:
        return configured
    return hashlib.pbkdf2_hmac("sha256", password.encode(), _SECRET_SALT, _SECRET_ITERATIONS).hex()


PROGRESS_TEXT = {
    ProgressStage.PREPARING: "Preparing the inputs",
    ProgressStage.QUEUED: "Waiting for another generation",
    ProgressStage.LOADING: "Loading the model",
    ProgressStage.SAMPLING: "Generating",
    ProgressStage.FINISHING: "Finishing the video",
}


def describe_progress(progress: GenerationProgress, elapsed_seconds: float, cancelling: bool = False) -> str:
    """The status line over the result, e.g. "Generating: step 3 of 8 · 1:23"."""
    minutes, seconds = divmod(int(elapsed_seconds), 60)
    if cancelling:
        text = "Cancelling…"
    elif progress.stage is ProgressStage.SAMPLING and progress.step is not None and progress.total:
        text = f"{PROGRESS_TEXT[progress.stage]}: step {progress.step} of {progress.total}"
    else:
        text = PROGRESS_TEXT[progress.stage] + "…"
    return f"{text} · {minutes}:{seconds:02d}"


def progress_fraction(progress: GenerationProgress) -> Optional[float]:
    """How full the bar is while sampling, 0 to 1; None (a moving bar) otherwise."""
    if progress.stage is ProgressStage.SAMPLING and progress.step is not None and progress.total:
        return min(1.0, max(0.0, progress.step / progress.total))
    return None


def describe_error(exc: Exception) -> str:
    """The message to show the user for an exception raised by generate()."""
    return str(exc) if isinstance(exc, GenerationError) else f"Unexpected error: {exc}"


def format_duration(seconds: float) -> str:
    minutes, rest = divmod(seconds, 60)
    return f"{int(minutes)}:{rest:04.1f}" if minutes else f"{rest:.1f} s"


def duration_problem(seconds: Optional[float]) -> Optional[str]:
    """Why a clip of this length cannot be used, or None if it can (or the length is unknown)."""
    if seconds is None or snap_frames(int(seconds * FPS + 1e-6)) is not None:
        return None
    return f"The video is {format_duration(seconds)} long; it must be at least {MIN_FRAMES / FPS:.1f} seconds."


def describe_video(seconds: Optional[float], width: Optional[int], height: Optional[int], resolution: str) -> str:
    """The line under the source video: its length and size, and what is generated from it."""
    if seconds is None:
        return ""
    parts = [format_duration(seconds)]
    if width and height:
        parts.append(f"{width} × {height}")
    frames = snap_frames(int(seconds * FPS + 1e-6))
    if frames is not None:
        swap = f"swaps {'the first ' if frames == MAX_FRAMES else ''}{format_duration(frames / FPS)}"
        if width and height:
            swap += " at {} × {}".format(*canvas_size(width, height, resolution))
        parts.append(swap)
    return " · ".join(parts)


def describe_i2v(
    image_size: Optional[Tuple[int, int]], resolution: str, seconds: float, interpolation: int, fps: int = I2V_FPS,
) -> str:
    """The line under the image-to-video settings: what is generated, e.g. "5.0 s: 81 frames at 832 × 480, 16 fps, interpolated to 32 fps"."""
    frames = i2v_frames(seconds, fps)
    text = f"{format_duration((frames - 1) / fps)}: {frames} frames"
    if image_size:
        text += " at {} × {}".format(*i2v_canvas_size(*image_size, resolution))
    text += f", {fps} fps"
    if interpolation > 1:
        text += f", interpolated to {fps * interpolation} fps"
    return text
