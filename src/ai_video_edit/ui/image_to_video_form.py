# SPDX-License-Identifier: GPL-3.0-or-later
"""The image-to-video models' inputs: the start image, an optional last image, the prompt and the settings."""
from typing import Dict, List, Optional, Tuple

from nicegui import ui

from ai_video_edit.core.errors import GenerationError
from ai_video_edit.core.types import (
    DEFAULT_INTERPOLATION, DEFAULT_NEGATIVE_PROMPT, I2V_DEFAULT_RESOLUTION, I2V_DEFAULT_SECONDS, I2V_FPS, I2V_MAX_SECONDS,
    I2V_MIN_SECONDS, I2V_RESOLUTIONS, MEGA_FPS_OPTIONS, MIN_IMAGE_SIDE, RAPID_FPS, ImageToVideoParams, Quality,
)
from ai_video_edit.core.uploads import image_size
from ai_video_edit.ui.building_blocks import CARD_CLASSES, PhotoSlot, SeedFields, hint, info_button, section_title
from ai_video_edit.ui.helpers import describe_i2v

START_HINT = (
    f"The first frame of the video, at least {MIN_IMAGE_SIDE} × {MIN_IMAGE_SIDE} pixels. The video takes its aspect "
    "ratio, up to 16:9 either way; a wider or taller image is cropped to its centre."
)
END_HINT = "Optional: the frame the video ends on. Without it, the video ends wherever the motion leads."
PROMPT_HINT = (
    "Describe what happens: the motion of the subject and of the camera, e.g. \"the woman turns to the camera and "
    "smiles, slow push-in\". English and Chinese work best."
)
NEGATIVE_HINT = "What to avoid. Used by Full quality and by Balanced's first steps: Turbo samples without guidance."
QUALITY_OPTIONS = {
    Quality.TURBO.value: "Turbo (4 steps, slower motion)",
    Quality.BALANCED.value: "Balanced (8 steps)",
    Quality.FULL.value: "Full (20 steps, much slower)",
}
QUALITY_INFO = (
    "Turbo uses speed-up LoRAs, which tend to slow the motion down. Balanced runs the first steps, which decide "
    "the motion, without them, and the rest with them. Full runs without them."
)
INTERPOLATION_INFO = (
    "Frame interpolation (RIFE) adds frames between the generated ones for smoother motion; it multiplies the frame "
    "rate, takes a few seconds and does not change the length."
)
FPS_INFO = (
    "The speed-up built into the model slows the motion down. A higher frame rate plays the frames faster, so the "
    "motion is quicker; the video keeps its duration by having more frames, which takes longer to generate."
)
MEGA_FPS_LABELS = {16: "16 fps (the model's own)", 20: "20 fps (faster motion, 1.25× the time)",
                   24: "24 fps (fastest motion, 1.5× the time)"}
DURATION_INFO = "The model is trained on 5-second videos; longer ones can loop or drift."
RAPID_NOTE = (
    "Phr00t's Rapid AIO (NSFW version): one merged model with the speed-up built in, 4 steps without guidance, so no negative "
    f"prompt. It generates {RAPID_FPS} frames per second."
)
MEGA_NOTE = (
    "Phr00t's Rapid AIO Mega (NSFW version): one merged model with the speed-up built in, 4 steps without "
    "guidance, so no negative prompt. The start and last image reach it through VACE."
)
DIFFUSERS_NOTE = (
    "WAMU v2 (a Wan 2.2 merge with the speed-up built in) run with diffusers, as r3gm's Space runs it: 6 steps "
    "without guidance, so no negative prompt."
)


def interpolation_options(fps: int) -> Dict[int, str]:
    return {1: f"Off ({fps} fps)", 2: f"2× ({2 * fps} fps)", 4: f"4× ({4 * fps} fps)"}


class ImageToVideoForm:
    """Builds the input cards at the current position; params() reads them."""

    result_placeholder = "The generated video appears here"
    download_stem = "image_to_video"
    fps = I2V_FPS
    fps_options: Optional[Dict[int, str]] = None  # None: fps only, no choice
    quality_options: Optional[Dict[str, str]] = QUALITY_OPTIONS  # None: Turbo only, no choice
    uses_negative_prompt = True
    note = ""  # shown above the settings

    def __init__(self) -> None:
        self._start_size: Optional[Tuple[int, int]] = None
        with ui.card().classes(CARD_CLASSES):
            section_title("Start image")
            hint(START_HINT)
            self.start = PhotoSlot("Click to upload the start image", on_change=self._on_start_image)

        with ui.card().classes(CARD_CLASSES):
            section_title("Last image (optional)")
            hint(END_HINT)
            self.end = PhotoSlot("Click to upload the last image")

        with ui.card().classes(CARD_CLASSES):
            section_title("Prompt")
            hint(PROMPT_HINT)
            self.prompt = ui.textarea(label="Prompt").props("rows=4 outlined dark").classes("w-full")
            self.negative_prompt = None
            if self.uses_negative_prompt:
                with ui.expansion("Negative prompt").classes("w-full text-sm text-gray-400"):
                    hint(NEGATIVE_HINT)
                    self.negative_prompt = ui.textarea(value=DEFAULT_NEGATIVE_PROMPT).props("rows=3 outlined dark").classes("w-full")

            section_title("Settings")
            if self.note:
                hint(self.note)
            self.resolution = ui.select(list(I2V_RESOLUTIONS), value=I2V_DEFAULT_RESOLUTION, label="Resolution").props("outlined dark").classes("w-full")
            self.quality = None
            if self.quality_options:
                with ui.row().classes("w-full items-center no-wrap gap-0"):
                    self.quality = ui.select(self.quality_options, value=Quality.TURBO.value, label="Quality").props("outlined dark").classes("flex-1")
                    info_button(QUALITY_INFO)
            self.frame_rate = None
            if self.fps_options:
                with ui.row().classes("w-full items-center no-wrap gap-0"):
                    self.frame_rate = ui.select(self.fps_options, value=self.fps, label="Frame rate").props("outlined dark").classes("flex-1")
                    info_button(FPS_INFO)
            with ui.row().classes("w-full items-center no-wrap gap-0"):
                self.interpolation = ui.select(interpolation_options(self.fps), value=DEFAULT_INTERPOLATION, label="Frame interpolation").props("outlined dark").classes("flex-1")
                info_button(INTERPOLATION_INFO)
            with ui.column().classes("w-full gap-0"):
                with ui.row().classes("w-full items-center no-wrap gap-0"):
                    ui.label("Duration in seconds").classes("text-xs text-gray-400")
                    info_button(DURATION_INFO)
                self.seconds = ui.slider(min=I2V_MIN_SECONDS, max=I2V_MAX_SECONDS, step=0.5, value=I2V_DEFAULT_SECONDS).props("label-always").classes("w-full q-mt-lg")
            self.info = ui.label().classes("text-xs text-gray-400")
            self.seed = SeedFields(randomize=True)
        for field in (self.resolution, self.interpolation, self.seconds):
            field.on_value_change(lambda _: self._update_info())
        if self.frame_rate:
            self.frame_rate.on_value_change(lambda _: self._on_frame_rate())
        self._update_info()

    def _frame_rate(self) -> int:
        return int(self.frame_rate.value) if self.frame_rate else self.fps

    def _on_frame_rate(self) -> None:
        self.interpolation.set_options(interpolation_options(self._frame_rate()))
        self._update_info()

    def _on_start_image(self, path: Optional[str]) -> None:
        try:
            self._start_size = image_size(path) if path else None
        except OSError:  # PIL's UnidentifiedImageError included
            self._start_size = None
        self._update_info()

    def _update_info(self) -> None:
        self.info.set_text(describe_i2v(
            self._start_size, self.resolution.value, float(self.seconds.value), int(self.interpolation.value),
            self._frame_rate(),
        ))

    def params(self) -> ImageToVideoParams:
        """The request the inputs describe; raises GenerationError for one that cannot run."""
        if not self.start.path:
            raise GenerationError("Please upload a start image.")
        if not (self.prompt.value or "").strip():
            raise GenerationError("Please describe in the prompt what happens in the video.")
        return ImageToVideoParams(
            image_path=self.start.path,
            end_image_path=self.end.path,
            prompt=self.prompt.value,
            negative_prompt=(self.negative_prompt.value or "") if self.negative_prompt else "",
            seconds=float(self.seconds.value),
            resolution=self.resolution.value,
            quality=Quality(self.quality.value) if self.quality else Quality.TURBO,
            interpolation=int(self.interpolation.value),
            fps=self._frame_rate() if self.frame_rate else None,
            seed=self.seed.value(),
        )

    @staticmethod
    def uploads(params: ImageToVideoParams) -> List[str]:
        """The uploaded files the request uses, which the working folder's trim must keep."""
        return [p for p in (params.image_path, params.end_image_path) if p]


class RapidImageToVideoForm(ImageToVideoForm):
    fps = RAPID_FPS
    quality_options = None
    uses_negative_prompt = False
    note = RAPID_NOTE


class MegaImageToVideoForm(ImageToVideoForm):
    fps_options = {fps: MEGA_FPS_LABELS[fps] for fps in MEGA_FPS_OPTIONS}
    quality_options = None
    uses_negative_prompt = False
    note = MEGA_NOTE


class DiffusersImageToVideoForm(ImageToVideoForm):
    quality_options = None
    uses_negative_prompt = False
    note = DIFFUSERS_NOTE
