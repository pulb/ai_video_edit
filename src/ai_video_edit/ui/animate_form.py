# SPDX-License-Identifier: GPL-3.0-or-later
"""The character animation model's inputs: the driving video, the character's photo, the prompts and the settings."""
from typing import List

from nicegui import ui

from ai_video_edit.core.errors import GenerationError
from ai_video_edit.core.types import (
    ANIMATE_GRID, ANIMATE_WINDOW_FRAMES, DEFAULT_ANIMATE_PROMPT, FPS, I2V_DEFAULT_RESOLUTION, I2V_RESOLUTIONS,
    MAX_POSE_STRENGTH, MIN_IMAGE_SIDE, AnimateParams, animate_prompt_given, i2v_canvas_size,
)
from ai_video_edit.ui.building_blocks import CARD_CLASSES, PhotoSlot, SeedFields, VideoSlot, hint, info_button, section_title
from ai_video_edit.ui.helpers import describe_video, duration_problem

VIDEO_HINT = (
    f"The motion to copy: body, face and hands. {ANIMATE_GRID.min_frames / FPS:.1f} to "
    f"{ANIMATE_GRID.max_frames / FPS:.1f} seconds are used (a longer clip is cut to its start), at 24 fps; up to "
    f"{ANIMATE_WINDOW_FRAMES / FPS:.1f} seconds are generated in one go, longer clips in overlapping parts. The "
    "video's sound is kept. The result takes the video's aspect ratio, up to 16:9 either way."
)
CHARACTER_HINT = (
    f"The character who performs the motion, at least {MIN_IMAGE_SIDE} × {MIN_IMAGE_SIDE} pixels; its look and "
    "background are kept. It is cropped to the video's aspect ratio at its centre, so a similar framing works best."
)
PROMPT_HINT = (
    "Describe the character's appearance and the background as they are in the photo, not the motion. "
    "English or Chinese."
)
MOTION_HINT = "Optional: describe the motion, e.g. \"a man doing an energetic street dance\". Without it, the prompt above is used."
POSE_INFO = (
    "How closely the motion follows the video. 1 is the model's trained behaviour; lower values loosen it, "
    "higher values hold it tighter."
)


class AnimateForm:
    """Builds the input cards at the current position; params() reads them."""

    result_placeholder = "The animated character appears here"
    download_stem = "animate"

    def __init__(self) -> None:
        self._video_meta = {"seconds": None, "width": None, "height": None}
        with ui.card().classes(CARD_CLASSES):
            section_title("Driving video")
            hint(VIDEO_HINT)
            self.video = VideoSlot(self._on_video_metadata)
            self.video_info = ui.label().classes("text-xs text-gray-400")

        with ui.card().classes(CARD_CLASSES):
            section_title("Character")
            hint(CHARACTER_HINT)
            self.photo = PhotoSlot()

        with ui.card().classes(CARD_CLASSES):
            section_title("Prompt")
            hint(PROMPT_HINT)
            self.prompt = ui.textarea(label="Appearance and background", value=DEFAULT_ANIMATE_PROMPT).props("rows=4 outlined dark").classes("w-full")
            hint(MOTION_HINT)
            self.motion_prompt = ui.textarea(label="Motion").props("rows=2 outlined dark").classes("w-full")

            section_title("Settings")
            self.resolution = ui.select(list(I2V_RESOLUTIONS), value=I2V_DEFAULT_RESOLUTION, label="Resolution").props("outlined dark").classes("w-full")
            with ui.column().classes("w-full gap-0"):
                with ui.row().classes("w-full items-center no-wrap gap-0"):
                    ui.label("Motion strength").classes("text-xs text-gray-400")
                    info_button(POSE_INFO)
                self.pose_strength = ui.slider(min=0, max=MAX_POSE_STRENGTH, step=0.05, value=1.0).props("label-always").classes("w-full q-mt-lg")
            self.seed = SeedFields(randomize=True)
        self.resolution.on_value_change(lambda _: self._update_video_info())

    def _on_video_metadata(self, seconds, width, height) -> None:
        self._video_meta.update(seconds=seconds, width=width, height=height)
        self._update_video_info()

    def _update_video_info(self) -> None:
        meta = self._video_meta
        problem = duration_problem(meta["seconds"], ANIMATE_GRID)
        self.video_info.set_text(problem or describe_video(
            meta["seconds"], meta["width"], meta["height"], self.resolution.value, ANIMATE_GRID, "animates", i2v_canvas_size,
        ))
        self.video_info.classes(add="text-negative" if problem else "text-gray-400", remove="text-gray-400" if problem else "text-negative")

    def params(self) -> AnimateParams:
        """The request the inputs describe; raises GenerationError for one that cannot run."""
        if not self.video.path:
            raise GenerationError("Please upload a driving video.")
        problem = duration_problem(self._video_meta["seconds"], ANIMATE_GRID)
        if problem:
            raise GenerationError(problem)
        if not self.photo.path:
            raise GenerationError("Please upload a photo of the character.")
        if not animate_prompt_given(self.prompt.value or ""):
            raise GenerationError("Please describe the character and the background in the prompt.")
        return AnimateParams(
            video_path=self.video.path,
            image_path=self.photo.path,
            prompt=self.prompt.value,
            motion_prompt=self.motion_prompt.value or "",
            resolution=self.resolution.value,
            pose_strength=float(self.pose_strength.value),
            seed=self.seed.value(),
        )

    @staticmethod
    def uploads(params: AnimateParams) -> List[str]:
        """The uploaded files the request uses, which the working folder's trim must keep."""
        return [params.video_path, params.image_path]
