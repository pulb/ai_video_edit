"""
NiceGUI UI. Entry point is run(model), called through ui/__init__.py;
importing this module does nothing by itself.

One page: the model's inputs (FORMS, by the model's name), the result with
its download, and Generate.
"""
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from nicegui import app, ui
from nicegui import run as nicegui_run

from ai_video_edit.comfy_model import ComfyModel
from ai_video_edit.core.errors import GenerationCancelled, GenerationError
from ai_video_edit.core.media import MediaError, to_animated_webp
from ai_video_edit.core.paths import WORK_DIR, to_url, trim_work_dir
from ai_video_edit.core.types import GenerationProgress, ProgressStage
from ai_video_edit.ui.assets import WIDGET_CSS
from ai_video_edit.ui.building_blocks import (
    APP_TITLE, CARD_CLASSES, GROUP_BG, LOGO_SVG, LOGO_URI, StatusLine, apply_dark_theme, section_title,
)
from ai_video_edit.ui.character_swap_form import CharacterSwapForm
from ai_video_edit.ui.helpers import (
    HOST, PORT, PRIMARY_COLOR, RECENT_FILES_KEPT, describe_error, describe_progress, progress_fraction,
)
from ai_video_edit.ui.image_to_video_form import (
    DiffusersImageToVideoForm, ImageToVideoForm, MegaImageToVideoForm, RapidImageToVideoForm,
)
from ai_video_edit.ui.login import install_password_login
from ai_video_edit.version import VERSION

# Each model's inputs. A form builds its cards where it is created and has
# params() (raising GenerationError), uploads(params), seed (SeedFields),
# result_placeholder and download_stem.
FORMS = {"character_swap": CharacterSwapForm, "wan22_i2v": ImageToVideoForm, "wan22_rapid": RapidImageToVideoForm,
         "wan22_mega": MegaImageToVideoForm, "wan22_diffusers": DiffusersImageToVideoForm}


# --- Page sections ---
# Each builder creates one section of the page at the current position and
# returns the widgets other code needs.


def build_header(model: ComfyModel) -> StatusLine:
    with ui.row().classes("w-full items-center justify-center no-wrap gap-2"):
        ui.image(LOGO_URI).props('width=40px height=40px no-spinner alt=""')
        ui.label(APP_TITLE).classes("text-2xl font-bold text-white")
    with ui.column().classes("w-full gap-0 items-center q-mb-md"):
        for text in (f"Version {VERSION}", f"Model: {model.display_name}"):
            ui.label(text).classes("text-sm w-full text-center").style(f"color: {PRIMARY_COLOR}")
        with ui.column().classes("w-full gap-0 aive-page"):
            return StatusLine("mt-3")


# The download formats: (label on the button, entry in its menu, icon).
DOWNLOAD_FORMATS = {
    "webp": ("WebP", "Animated WebP (no sound)", "animation"),
    "mp4": ("MP4", "MP4 (H.264)", "movie"),
}
DEFAULT_DOWNLOAD_FORMAT = "webp"


@dataclass
class ResultCard:
    box: ui.element
    video: ui.video
    placeholder: ui.label
    download_btn: ui.dropdown_button
    progress: StatusLine
    path: Optional[str] = None
    seed: Optional[int] = None
    webp_path: Optional[str] = None  # the result as WebP, made on its first download in that format

    def set_busy(self, busy: bool) -> None:
        """While a generation runs, its progress takes the empty frame's placeholder text's place."""
        self.placeholder.set_visibility(not busy and self.path is None)

    def show(self, path: str, seed: int) -> None:
        self.path, self.seed, self.webp_path = path, seed, None
        self.video.set_source(to_url(path))
        self.video.set_visibility(True)
        self.placeholder.set_visibility(False)
        self.box.classes(add="aive-has-video")
        self.download_btn.set_enabled(True)


def build_result_card(placeholder_text: str, download_stem: str) -> ResultCard:
    with ui.card().classes(CARD_CLASSES):
        section_title("Result")
        with ui.element("div").classes("aive-result-box") as box:
            placeholder = ui.label(placeholder_text).classes("aive-placeholder")
            video = ui.video("").props("playsinline").classes("aive-video")
            video.set_visibility(False)
            progress = StatusLine("aive-progress-overlay")
        with ui.row().classes("w-full items-center no-wrap gap-0"):
            ui.space()
            # Split: the icon downloads in the chosen format, the arrow opens the choice.
            download_btn = (
                ui.dropdown_button("", icon="download", color=GROUP_BG, split=True, auto_close=True)
                # A title, not a tooltip: the dropdown's children make up its menu.
                .props('unelevated dense no-caps size=md text-color=primary aria-label="Download the video" '
                       'toggle-aria-label="Choose the download format" title="Download the video"')
                .classes("text-xs aive-download")
            )
            with download_btn, ui.list().props("dense").style("min-width: 190px"):
                format_items = {}
                for fmt, (_, label, icon) in DOWNLOAD_FORMATS.items():
                    with ui.item(on_click=lambda fmt=fmt: select_format(fmt)) as item:
                        with ui.item_section().props("avatar").style("min-width: 32px"):
                            ui.icon(icon)
                        ui.item_section(label)
                    format_items[fmt] = item
    card = ResultCard(box, video, placeholder, download_btn, progress)
    download_btn.set_enabled(False)
    download_format = DEFAULT_DOWNLOAD_FORMAT

    def select_format(choice: str) -> None:
        nonlocal download_format
        download_format = choice
        download_btn.set_text(DOWNLOAD_FORMATS[choice][0])
        for fmt, item in format_items.items():
            if fmt == choice:
                item.props("active")
            else:
                item.props(remove="active")

    async def download() -> None:
        if not card.path:
            ui.notify("No video to download yet.", type="negative")
            return
        path = card.path
        if download_format == "webp":
            if card.webp_path is None:
                note = ui.notification("Converting to WebP…", spinner=True, timeout=None)
                download_btn.disable()
                try:
                    webp_path = await nicegui_run.io_bound(to_animated_webp, path)
                except MediaError as e:
                    ui.notify(str(e), type="negative")
                    return
                finally:
                    note.dismiss()
                    download_btn.set_enabled(card.path is not None)
                if card.path != path:  # a new result came in meanwhile
                    return
                card.webp_path = webp_path
            path = card.webp_path
        # The file's regular address, not a single-use link: phone browsers
        # may fetch a download twice, and the second fetch of such a link fails.
        ui.download.from_url(to_url(path), filename=f"{download_stem}_{card.seed}{Path(path).suffix}")

    select_format(download_format)
    download_btn.on_click(download)
    return card


def run(model: ComfyModel) -> None:
    @ui.page("/")
    async def main_page() -> None:
        ui.add_head_html(f"<style>{WIDGET_CSS}</style>")
        apply_dark_theme()
        await ui.context.client.connected()

        setup_status = build_header(model)
        with ui.column().classes("w-full gap-3 aive-page"):
            form = FORMS[model.name]()
            result_card = build_result_card(form.result_placeholder, form.download_stem)
            generate_btn = ui.button("Generate").props("color=primary unelevated").classes("w-full")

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
                params = form.params()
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
                form.seed.show(result.actual_seed)
                result_card.show(result.video_path, result.actual_seed)
                # The uploads and the result on show must outlive the trim; its WebP is made later.
                in_use = [*form.uploads(params), result.video_path]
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
