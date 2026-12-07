# SPDX-License-Identifier: GPL-3.0-or-later
"""The character swap model's inputs: the source video, the new character's photo, the prompt and the settings."""
from typing import List

from nicegui import ui

from ai_video_edit.character_swap import MAX_LORA_STRENGTH
from ai_video_edit.core.errors import GenerationError
from ai_video_edit.core.types import (
    BEST_SECONDS, DEFAULT_PROMPT, DEFAULT_RESOLUTION, FPS, MAX_FRAMES, MIN_FRAMES, MIN_IMAGE_SIDE, RESOLUTIONS,
    Quality, Soundtrack, SwapParams,
)
from ai_video_edit.ui.building_blocks import CARD_CLASSES, PhotoSlot, SeedFields, VideoSlot, hint, info_button, section_title
from ai_video_edit.ui.helpers import describe_video, duration_problem

VIDEO_HINT = (
    f"The performance to keep: {MIN_FRAMES / FPS:.1f} to {MAX_FRAMES / FPS:.1f} seconds are used (a longer clip is "
    f"cut to its start), at 24 fps. Short continuous shots of {BEST_SECONDS[0]} to {BEST_SECONDS[1]} seconds work best; "
    "cuts, fast motion and long clips can drift."
)
CHARACTER_HINT = (
    f"The new character, <Picture 1> in the prompt: a portrait or a character sheet, at least {MIN_IMAGE_SIDE} × "
    f"{MIN_IMAGE_SIDE} pixels. Identity, outfit and art style come from it."
)
PROMPT_HINT = (
    "Name the one person to replace in <Video 1>, e.g. \"the woman on the left\" or \"the man in the purple shirt\", "
    "and what to keep. Only one person is swapped per generation."
)
QUALITY_OPTIONS = {
    Quality.TURBO.value: "Turbo (8 steps)",
    Quality.FULL.value: "Full (20 steps, slower)",
}
SOUNDTRACK_OPTIONS = {
    Soundtrack.ORIGINAL.value: "Original sound",
    Soundtrack.GENERATED.value: "Generated sound",
}
SOUNDTRACK_INFO = (
    "The model generates sound with the video, guided by the clip's own. \"Original sound\" puts the clip's own "
    "soundtrack under the result instead, so speech stays exactly as recorded; lip sync can still drift."
)
DETAIL_INFO = (
    "Gives the model the photo at up to 2048 pixels on its short side instead of the video's size, for more "
    "identity detail. Slower, as the photo is part of every step."
)


class CharacterSwapForm:
    """Builds the input cards at the current position; params() reads them."""

    result_placeholder = "The video with the new character appears here"
    download_stem = "character_swap"

    def __init__(self) -> None:
        self._video_meta = {"seconds": None, "width": None, "height": None}
        with ui.card().classes(CARD_CLASSES):
            section_title("Source video · <Video 1>")
            hint(VIDEO_HINT)
            self.video = VideoSlot(self._on_video_metadata)
            self.video_info = ui.label().classes("text-xs text-gray-400")

        with ui.card().classes(CARD_CLASSES):
            section_title("New character · <Picture 1>")
            hint(CHARACTER_HINT)
            self.photo = PhotoSlot()

        with ui.card().classes(CARD_CLASSES):
            section_title("Prompt")
            hint(PROMPT_HINT)
            self.prompt = ui.textarea(label="Prompt", value=DEFAULT_PROMPT).props("rows=4 outlined dark").classes("w-full")

            section_title("Settings")
            with ui.row().classes("w-full items-center gap-4"):
                self.resolution = ui.select(list(RESOLUTIONS), value=DEFAULT_RESOLUTION, label="Resolution").props("outlined dark").classes("flex-1")
                self.quality = ui.select(QUALITY_OPTIONS, value=Quality.TURBO.value, label="Quality").props("outlined dark").classes("flex-1")
            with ui.row().classes("w-full items-center no-wrap gap-0"):
                self.soundtrack = ui.select(SOUNDTRACK_OPTIONS, value=Soundtrack.ORIGINAL.value, label="Sound").props("outlined dark").classes("flex-1")
                info_button(SOUNDTRACK_INFO)
            with ui.column().classes("w-full gap-0"):
                ui.label("Character LoRA strength (0 is the base model, for comparison)").classes("text-xs text-gray-400")
                self.lora_strength = ui.slider(min=0, max=MAX_LORA_STRENGTH, step=0.05, value=1.0).props("label-always").classes("w-full q-mt-lg")
            with ui.row().classes("w-full items-center no-wrap gap-0"):
                self.detailed_reference = ui.switch("Detailed reference photo", value=False)
                info_button(DETAIL_INFO)
            self.seed = SeedFields()
        self.resolution.on_value_change(lambda _: self._update_video_info())

    def _on_video_metadata(self, seconds, width, height) -> None:
        self._video_meta.update(seconds=seconds, width=width, height=height)
        self._update_video_info()

    def _update_video_info(self) -> None:
        meta = self._video_meta
        problem = duration_problem(meta["seconds"])
        self.video_info.set_text(problem or describe_video(meta["seconds"], meta["width"], meta["height"], self.resolution.value))
        self.video_info.classes(add="text-negative" if problem else "text-gray-400", remove="text-gray-400" if problem else "text-negative")

    def params(self) -> SwapParams:
        """The request the inputs describe; raises GenerationError for one that cannot run."""
        if not self.video.path:
            raise GenerationError("Please upload a video.")
        problem = duration_problem(self._video_meta["seconds"])
        if problem:
            raise GenerationError(problem)
        if not self.photo.path:
            raise GenerationError("Please upload a photo of the new character.")
        if not (self.prompt.value or "").strip():
            raise GenerationError("Please say in the prompt who to replace in <Video 1>.")
        return SwapParams(
            video_path=self.video.path,
            image_path=self.photo.path,
            prompt=self.prompt.value,
            resolution=self.resolution.value,
            quality=Quality(self.quality.value),
            lora_strength=float(self.lora_strength.value),
            detailed_reference=bool(self.detailed_reference.value),
            soundtrack=Soundtrack(self.soundtrack.value),
            seed=self.seed.value(),
        )

    @staticmethod
    def uploads(params: SwapParams) -> List[str]:
        """The uploaded files the request uses, which the working folder's trim must keep."""
        return [params.video_path, params.image_path]
