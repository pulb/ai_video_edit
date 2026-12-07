# SPDX-License-Identifier: GPL-3.0-or-later
"""
NiceGUI UI. Entry point is run(model), called through ui/__init__.py;
importing this module does nothing by itself.

One page: the source video, the photo of the new character, the prompt, the
settings, the result with its download, and Generate.
"""
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from nicegui import app, ui
from nicegui import run as nicegui_run

from ai_video_edit.character_swap import MAX_LORA_STRENGTH, CharacterSwapModel
from ai_video_edit.core.errors import GenerationCancelled, GenerationError
from ai_video_edit.core.paths import WORK_DIR, to_url, trim_work_dir
from ai_video_edit.core.types import (
    BEST_SECONDS, DEFAULT_PROMPT, DEFAULT_RESOLUTION, DEFAULT_SEED, FPS, MAX_FRAMES, MIN_FRAMES, MIN_IMAGE_SIDE,
    RESOLUTIONS, SEED_MAX, GenerationProgress, ProgressStage, Quality, Soundtrack, SwapParams,
)
from ai_video_edit.ui.assets import WIDGET_CSS
from ai_video_edit.ui.building_blocks import APP_TITLE, GROUP_BG, LOGO_SVG, LOGO_URI, PhotoSlot, StatusLine, VideoSlot, apply_dark_theme
from ai_video_edit.ui.helpers import (
    HOST, PORT, PRIMARY_COLOR, RECENT_FILES_KEPT, describe_error, describe_progress, describe_video, duration_problem,
    progress_fraction,
)
from ai_video_edit.ui.login import install_password_login
from ai_video_edit.version import VERSION

CARD_CLASSES = "w-full q-pa-md gap-2"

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


def section_title(text: str) -> None:
    ui.label(text).classes("text-sm text-weight-bold").style(f"color: {PRIMARY_COLOR}")


def hint(text: str) -> None:
    ui.label(text).classes("text-xs text-gray-400")


def info_button(text: str) -> None:
    with ui.button(icon="info").props("flat round dense size=sm").classes("text-gray-400"):
        with ui.menu():
            ui.label(text).classes("text-xs q-pa-sm").style("max-width: 280px")


# --- Page sections ---
# Each builder creates one section of the page at the current position and
# returns the widgets other code needs.


def build_header(model: CharacterSwapModel) -> StatusLine:
    with ui.row().classes("w-full items-center justify-center no-wrap gap-2"):
        ui.image(LOGO_URI).props('width=40px height=40px no-spinner alt=""')
        ui.label(APP_TITLE).classes("text-2xl font-bold text-white")
    with ui.column().classes("w-full gap-0 items-center q-mb-md"):
        for text in (f"Version {VERSION}", f"Model: {model.display_name}"):
            ui.label(text).classes("text-sm w-full text-center").style(f"color: {PRIMARY_COLOR}")
        with ui.column().classes("w-full gap-0 aive-page"):
            return StatusLine("mt-3")


@dataclass
class VideoCard:
    slot: VideoSlot
    info: ui.label


def build_video_card(on_metadata) -> VideoCard:
    with ui.card().classes(CARD_CLASSES):
        section_title("Source video · <Video 1>")
        hint(VIDEO_HINT)
        slot = VideoSlot(on_metadata)
        info = ui.label().classes("text-xs text-gray-400")
    return VideoCard(slot, info)


def build_character_card() -> PhotoSlot:
    with ui.card().classes(CARD_CLASSES):
        section_title("New character · <Picture 1>")
        hint(CHARACTER_HINT)
        return PhotoSlot()


@dataclass
class SettingsCard:
    prompt: ui.textarea
    resolution: ui.select
    quality: ui.select
    soundtrack: ui.select
    lora_strength: ui.slider
    detailed_reference: ui.switch
    seed: ui.number
    randomize_seed: ui.switch


def build_settings_card() -> SettingsCard:
    with ui.card().classes(CARD_CLASSES):
        section_title("Prompt")
        hint(PROMPT_HINT)
        prompt = ui.textarea(label="Prompt", value=DEFAULT_PROMPT).props("rows=4 outlined dark").classes("w-full")

        section_title("Settings")
        with ui.row().classes("w-full items-center gap-4"):
            resolution = ui.select(list(RESOLUTIONS), value=DEFAULT_RESOLUTION, label="Resolution").props("outlined dark").classes("flex-1")
            quality = ui.select(QUALITY_OPTIONS, value=Quality.TURBO.value, label="Quality").props("outlined dark").classes("flex-1")
        with ui.row().classes("w-full items-center no-wrap gap-0"):
            soundtrack = ui.select(SOUNDTRACK_OPTIONS, value=Soundtrack.ORIGINAL.value, label="Sound").props("outlined dark").classes("flex-1")
            info_button(SOUNDTRACK_INFO)
        with ui.column().classes("w-full gap-0"):
            ui.label("Character LoRA strength (0 is the base model, for comparison)").classes("text-xs text-gray-400")
            lora_strength = ui.slider(min=0, max=MAX_LORA_STRENGTH, step=0.05, value=1.0).props("label-always").classes("w-full q-mt-lg")
        with ui.row().classes("w-full items-center no-wrap gap-0"):
            detailed_reference = ui.switch("Detailed reference photo", value=False)
            info_button(DETAIL_INFO)
        with ui.row().classes("w-full items-center gap-4"):
            seed = ui.number(label="Seed", value=DEFAULT_SEED, min=0, max=SEED_MAX, format="%d").props("outlined dark").classes("flex-1")
            randomize_seed = ui.switch("Randomize seed", value=False).classes("flex-1")
    return SettingsCard(prompt, resolution, quality, soundtrack, lora_strength, detailed_reference, seed, randomize_seed)


@dataclass
class ResultCard:
    box: ui.element
    video: ui.video
    placeholder: ui.label
    download_btn: ui.button
    progress: StatusLine
    path: Optional[str] = None
    seed: Optional[int] = None

    def set_busy(self, busy: bool) -> None:
        """While a generation runs, its progress takes the empty frame's placeholder text's place."""
        self.placeholder.set_visibility(not busy and self.path is None)

    def show(self, path: str, seed: int) -> None:
        self.path, self.seed = path, seed
        self.video.set_source(to_url(path))
        self.video.set_visibility(True)
        self.placeholder.set_visibility(False)
        self.box.classes(add="aive-has-video")
        self.download_btn.set_enabled(True)


def build_result_card() -> ResultCard:
    with ui.card().classes(CARD_CLASSES):
        section_title("Result")
        with ui.element("div").classes("aive-result-box") as box:
            placeholder = ui.label("The video with the new character appears here").classes("aive-placeholder")
            video = ui.video("").props("playsinline").classes("aive-video")
            video.set_visibility(False)
            progress = StatusLine("aive-progress-overlay")
        with ui.row().classes("w-full items-center no-wrap gap-0"):
            ui.space()
            download_btn = (
                ui.button("Download", icon="download", color=GROUP_BG)
                .props('unelevated dense no-caps size=md text-color=primary aria-label="Download the video"')
                .classes("text-xs q-px-sm")
            )
    card = ResultCard(box, video, placeholder, download_btn, progress)
    download_btn.set_enabled(False)

    def download() -> None:
        if not card.path:
            ui.notify("No video to download yet.", type="negative")
            return
        # The file's regular address, not a single-use link: phone browsers
        # may fetch a download twice, and the second fetch of such a link fails.
        ui.download.from_url(to_url(card.path), filename=f"character_swap_{card.seed}{Path(card.path).suffix}")

    download_btn.on_click(download)
    return card


def run(model: CharacterSwapModel) -> None:
    @ui.page("/")
    async def main_page() -> None:
        ui.add_head_html(f"<style>{WIDGET_CSS}</style>")
        apply_dark_theme()
        await ui.context.client.connected()

        setup_status = build_header(model)
        video_meta = {"seconds": None, "width": None, "height": None}

        def update_video_info() -> None:
            seconds = video_meta["seconds"]
            problem = duration_problem(seconds)
            video_card.info.set_text(problem or describe_video(seconds, video_meta["width"], video_meta["height"], settings.resolution.value))
            video_card.info.classes(add="text-negative" if problem else "text-gray-400", remove="text-gray-400" if problem else "text-negative")

        def on_video_metadata(seconds, width, height) -> None:
            video_meta.update(seconds=seconds, width=width, height=height)
            update_video_info()

        with ui.column().classes("w-full gap-3 aive-page"):
            video_card = build_video_card(on_video_metadata)
            photo = build_character_card()
            settings = build_settings_card()
            result_card = build_result_card()
            generate_btn = ui.button("Generate").props("color=primary unelevated").classes("w-full")
        settings.resolution.on_value_change(lambda _: update_video_info())

        # generate() reports progress on a worker thread, which only replaces
        # this snapshot; the timer shows it, as NiceGUI elements must not be
        # changed from that thread.
        latest_progress = GenerationProgress(ProgressStage.PREPARING)
        started = 0.0
        cancel: Optional[threading.Event] = None  # set while a generation runs; Generate is its Cancel button then

        def set_progress(progress: GenerationProgress) -> None:
            nonlocal latest_progress
            latest_progress = progress

        def refresh_progress() -> None:
            cancelling = cancel is not None and cancel.is_set()
            result_card.progress.show(
                describe_progress(latest_progress, time.monotonic() - started, cancelling),
                None if cancelling else progress_fraction(latest_progress),
            )

        progress_timer = ui.timer(0.25, refresh_progress, active=False)

        def cancel_generation() -> None:
            cancel.set()
            generate_btn.disable()
            refresh_progress()

        async def do_generate() -> None:
            nonlocal cancel, latest_progress, started
            try:
                if not video_card.slot.path:
                    raise GenerationError("Please upload a video.")
                problem = duration_problem(video_meta["seconds"])
                if problem:
                    raise GenerationError(problem)
                if not photo.path:
                    raise GenerationError("Please upload a photo of the new character.")
                if not (settings.prompt.value or "").strip():
                    raise GenerationError("Please say in the prompt who to replace in <Video 1>.")
                seed = settings.seed.value
                params = SwapParams(
                    video_path=video_card.slot.path,
                    image_path=photo.path,
                    prompt=settings.prompt.value,
                    resolution=settings.resolution.value,
                    quality=Quality(settings.quality.value),
                    lora_strength=float(settings.lora_strength.value),
                    detailed_reference=bool(settings.detailed_reference.value),
                    soundtrack=Soundtrack(settings.soundtrack.value),
                    seed=None if settings.randomize_seed.value or seed is None else int(seed),
                )
            except GenerationError as e:
                ui.notify(str(e), type="negative")
                return

            cancel = threading.Event()
            generate_btn.set_text("Cancel")
            latest_progress, started = GenerationProgress(ProgressStage.PREPARING), time.monotonic()
            result_card.set_busy(True)
            refresh_progress()
            progress_timer.activate()
            try:
                result = await nicegui_run.io_bound(model.generate, params, set_progress, cancel)
                settings.seed.value = result.actual_seed
                result_card.show(result.video_path, result.actual_seed)
                # The uploads and the result on show must outlive the trim.
                in_use = [params.video_path, params.image_path, result.video_path]
                await nicegui_run.io_bound(trim_work_dir, RECENT_FILES_KEPT, in_use)
            except GenerationCancelled:
                pass  # the user asked for it, so there is nothing to report
            except Exception as e:  # noqa: BLE001 — surface unexpected errors instead of hanging silently
                # Stays until closed, at the top, where it covers no control.
                ui.notify(describe_error(e), type="negative", position="top", multi_line=True, timeout=0, close_button=True)
            finally:
                cancel = None
                progress_timer.deactivate()
                result_card.progress.hide()
                result_card.set_busy(False)
                generate_btn.set_text("Generate")
                setup = model.setup_progress()
                generate_btn.set_enabled(setup.done and not setup.error)

        async def on_generate_click() -> None:
            if cancel is not None:
                cancel_generation()
            else:
                await do_generate()

        generate_btn.on_click(on_generate_click)

        # While the weights download and ComfyUI starts, show how far it is; Generate waits for it.
        def refresh_setup() -> None:
            progress = model.setup_progress()
            text = progress.error or progress.message
            if text:
                setup_status.show(text, progress.fraction, bar=not progress.done, error=bool(progress.error))
            else:
                setup_status.hide()
            if cancel is None:
                generate_btn.set_enabled(progress.done and not progress.error)
            if progress.done:
                setup_timer.deactivate()

        setup_timer = ui.timer(1.0, refresh_setup)  # stops itself once the setup is done
        refresh_setup()

    # Everything under WORK_DIR at /files/<name>, with range requests, which
    # browsers (Safari above all) need to play and seek a video.
    app.add_media_files("/files", str(WORK_DIR))
    app.on_shutdown(model.shutdown)

    # APP_PASSWORD turns the login on; without it the app is open. When
    # REQUIRE_PASSWORD is set but APP_PASSWORD is not, app.py serves the error page instead.
    password = os.environ.get("APP_PASSWORD", "")
    storage_secret = install_password_login(password) if password else None

    # reload=False: the auto-reloader would run the app again and start a second ComfyUI.
    # reconnect_timeout: mobile browsers drop a background tab's connection,
    # and a generation takes minutes; the page's session survives that long.
    ui.run(
        host=HOST,
        port=PORT,
        title=APP_TITLE,
        favicon=LOGO_SVG,
        dark=True,
        reload=False,
        reconnect_timeout=300,
        storage_secret=storage_secret,
    )
