# SPDX-License-Identifier: GPL-3.0-or-later
"""Small UI building blocks: the title, section headings, uploads, video and photo frames, the seed fields, the status line."""
import base64
from pathlib import Path
from typing import Awaitable, Callable, Optional, Tuple

from nicegui import ui
from nicegui import run as nicegui_run
from PIL import UnidentifiedImageError

from ai_video_edit.core.paths import new_work_file, to_url
from ai_video_edit.core.types import DEFAULT_SEED, MIN_IMAGE_SIDE, SEED_MAX
from ai_video_edit.core.uploads import image_size, prepare_upload
from ai_video_edit.ui.helpers import PRIMARY_COLOR

APP_TITLE = "AI Video Edit"

# The logo (a clapperboard with AI sparkles), embedded in the pages and used as
# the favicon, so it needs no route that the login would have to leave open.
LOGO_SVG = (Path(__file__).resolve().parent / "static" / "logo.svg").read_text(encoding="utf-8")
LOGO_SVG = LOGO_SVG[LOGO_SVG.index("<svg"):]  # without the license comment, which NiceGUI's favicon check rejects
LOGO_URI = "data:image/svg+xml;base64," + base64.b64encode(LOGO_SVG.encode()).decode()

VIDEO_SUFFIXES = (".mp4", ".mov", ".m4v", ".webm", ".mkv")
CARD_CLASSES = "w-full q-pa-md gap-2"


class UploadRejected(ValueError):
    """An uploaded file the app cannot use; the message is shown to the user."""


def brand() -> None:
    """The app's logo and name, as on the login and error pages."""
    with ui.column().classes("w-full items-center gap-1"):
        ui.image(LOGO_URI).props('width=96px height=96px no-spinner alt=""')
        ui.label(APP_TITLE).classes("text-2xl font-bold")


def apply_dark_theme() -> None:
    """Dark mode in this app's colours: dark_page is the page background, dark that of cards and other surfaces."""
    ui.dark_mode().enable()
    ui.colors(primary=PRIMARY_COLOR, dark="#111111", dark_page="#000000")


def section_title(text: str) -> None:
    ui.label(text).classes("text-sm text-weight-bold").style(f"color: {PRIMARY_COLOR}")


def hint(text: str) -> None:
    ui.label(text).classes("text-xs text-gray-400")


def info_button(text: str) -> None:
    with ui.button(icon="info").props("flat round dense size=sm").classes("text-gray-400"):
        with ui.menu():
            ui.label(text).classes("text-xs q-pa-sm").style("max-width: 280px")


class SeedFields:
    """The seed and the switch that makes every generation draw a new one."""

    def __init__(self, randomize: bool = False) -> None:
        with ui.row().classes("w-full items-center gap-4"):
            self.seed = ui.number(label="Seed", value=DEFAULT_SEED, min=0, max=SEED_MAX, format="%d").props("outlined dark").classes("flex-1")
            self.randomize = ui.switch("Randomize seed", value=randomize).classes("flex-1")

    def value(self) -> Optional[int]:
        """The seed to generate with; None for a random one."""
        seed = self.seed.value
        return None if self.randomize.value or seed is None else int(seed)

    def show(self, seed: int) -> None:
        """Shows the seed a generation used, so it can be repeated."""
        self.seed.value = seed


async def _save(file, default_suffix: str) -> Path:
    """
    Saves an uploaded file (the on_upload event's .file) under a fresh name in
    WORK_DIR; the upload's own name only gives the stem and extension, so it
    cannot smuggle in a path.
    """
    suffix = Path(file.name).suffix.lower() or default_suffix
    stem = Path(file.name).stem or "upload"
    path = new_work_file(stem, suffix)
    await file.save(path)
    return path


async def save_uploaded_photo(file) -> str:
    """
    Saves an uploaded photo and prepares it (upright, sRGB; see
    prepare_upload()), which may replace it with a PNG: the returned path is
    the one to use. Raises UploadRejected for a photo below MIN_IMAGE_SIDE.
    """
    path = str(await _save(file, ".png"))
    path = await nicegui_run.io_bound(prepare_upload, path)
    width, height = await nicegui_run.io_bound(image_size, path)
    if min(width, height) < MIN_IMAGE_SIDE:
        Path(path).unlink(missing_ok=True)
        raise UploadRejected(f"The photo is {width} × {height}; it must be at least {MIN_IMAGE_SIDE} × {MIN_IMAGE_SIDE} pixels.")
    return path


async def save_uploaded_video(file) -> str:
    """Saves an uploaded video as it is; raises UploadRejected for a file whose extension is not a video's."""
    if Path(file.name).suffix.lower() not in VIDEO_SUFFIXES:
        raise UploadRejected(f"{Path(file.name).name} is not a video this app can use ({', '.join(VIDEO_SUFFIXES)}).")
    return str(await _save(file, ".mp4"))


class StatusLine:
    """
    A small grey status text over a thin progress bar, the same wherever the
    page reports progress. Hidden until show() is called. With the class
    aive-progress-overlay (and created inside the result's frame) it is the
    progress of a generation, on a dark panel centered over the frame.
    """

    def __init__(self, classes: str = "") -> None:
        with ui.column().classes(f"w-full gap-1 items-center {classes}") as self.box:
            self.label = ui.label().classes("text-xs w-full text-center text-gray-400")
            # Two bars, one moving and one filling, rather than one switched
            # between the two: Quasar draws a moving bar's fill at full width,
            # so a switched bar would shrink back from there to its value.
            self.moving_bar = ui.linear_progress(show_value=False, size="4px").props("rounded indeterminate").classes("w-full")
            self.bar = ui.linear_progress(value=0, show_value=False, size="4px").props("rounded").classes("w-full")
        self.box.set_visibility(False)

    def show(self, text: str, fraction: Optional[float] = None, *, bar: bool = True, error: bool = False) -> None:
        """Show text, in red if error, over a bar that is fraction (0 to 1) full, or moving if None."""
        self.box.set_visibility(True)
        self.label.set_text(text)
        self.label.classes(add="text-negative" if error else "text-gray-400", remove="text-gray-400" if error else "text-negative")
        self.moving_bar.set_visibility(bar and fraction is None)
        self.bar.set_visibility(bar and fraction is not None)
        self.bar.set_value(0 if fraction is None else fraction)

    def hide(self) -> None:
        self.box.set_visibility(False)
        self.bar.set_value(0)


GROUP_BG = "#1f1f1f"
"""The background of filled buttons on a card, a little brighter than the card."""


def create_frame(on_clear: Callable) -> Tuple[ui.element, ui.button]:
    """
    A .aive-corner-wrap holding an upload box and its clear badge, a round X
    over the top-right corner, hidden until shown. Returns (box, badge); the
    box's content goes in `with box:`.
    """
    with ui.element("div").classes("aive-corner-wrap"):
        box = ui.element("div").classes("aive-upload-box aive-pick")
        badge = ui.button(icon="close", on_click=on_clear).props("round dense unelevated size=sm").classes("aive-clear")
        badge.set_visibility(False)
    return box, badge


def attach_file_picker(box: ui.element, save: Callable[[object], Awaitable[str]], on_file: Callable[[str], Awaitable[None]]) -> None:
    """
    Covers `box` with an invisible file input (.aive-file-input), so a click
    on the box is a click on the input itself and the browser opens its file
    picker; Safari, and so every browser on iOS, does not open one for a
    hidden input clicked by script. The chosen file goes to a hidden uploader,
    is stored by `save`, and the path it returns is handed to on_file.

    accept="*/*": on Android, a narrower type only offers a gallery picker
    without the file browser, often the only way to reach a downloaded file.
    `save` refuses what it cannot use.
    """
    # Hidden with a CSS class, not set_visibility(False): since NiceGUI 3.18
    # the upload route rejects (403) uploads to elements that are not visible.
    uploader = ui.upload(auto_upload=True, max_files=1).props('accept="*/*"').classes("hidden")

    with box:
        picker = ui.element("input").props('type=file accept="*/*"').classes("aive-file-input")
    # Copied to an array before the input is emptied, which empties its FileList.
    picker.on("change", js_handler=(
        f"(e) => {{ const files = Array.from(e.target.files); e.target.value = '';"
        f" if (files.length) runMethod({uploader.id}, 'addFiles', [files]); }}"
    ))

    async def handle_upload(e) -> None:
        # Reset whatever happens: the uploader holds one file, and one left in
        # it makes it refuse every further pick.
        try:
            await on_file(await save(e.file))
        except UploadRejected as exc:
            ui.notify(str(exc), type="negative")
        except UnidentifiedImageError:
            ui.notify(f"{Path(e.file.name).name} is not an image this app can open.", type="negative")
        except Exception as exc:  # noqa: BLE001 — reported to the user instead of only to the log
            ui.notify(f"The file could not be loaded: {exc}", type="negative")
        finally:
            uploader.reset()

    uploader.on_upload(handle_upload)


class PhotoSlot:
    """
    A click-to-upload photo box. `path` is the chosen file's local path (or
    None); clear() removes the photo. on_change, if given, gets the new path
    (None when removed).
    """

    def __init__(self, placeholder: str = "Click to upload a photo", on_change: Optional[Callable[[Optional[str]], None]] = None) -> None:
        self.path: Optional[str] = None
        self._on_change = on_change
        with ui.column().classes("w-full gap-1 aive-photo"):
            box, self._badge = create_frame(self.clear)
            with box:
                self._placeholder = ui.label(placeholder).classes("aive-placeholder")
                self._preview = ui.image().classes("aive-preview")
                self._preview.set_visibility(False)
            attach_file_picker(box, save_uploaded_photo, self._show_file)

    def clear(self) -> None:
        self.path = None
        self._show(False)
        if self._on_change is not None:
            self._on_change(None)

    async def _show_file(self, path: str) -> None:
        self.path = path
        self._preview.set_source(to_url(path))
        self._show(True)
        if self._on_change is not None:
            self._on_change(path)

    def _show(self, has_image: bool) -> None:
        self._preview.set_visibility(has_image)
        self._placeholder.set_visibility(not has_image)
        self._badge.set_visibility(has_image)


class VideoSlot:
    """
    A click-to-upload video box with a player. Once a video is loaded, a
    click reaches the player's controls, and the X badge removes the video.
    on_metadata gets the video's length in seconds, width and height as the
    browser reads them, or (None, None, None) when the video is removed.
    """

    def __init__(self, on_metadata: Callable[[Optional[float], Optional[int], Optional[int]], None]) -> None:
        self.path: Optional[str] = None
        self._on_metadata = on_metadata
        self._box, self._badge = create_frame(self.clear)
        with self._box:
            self._placeholder = ui.label("Click to upload a video").classes("aive-placeholder")
            self._video = ui.video("").props("playsinline preload=metadata").classes("aive-video")
            self._video.set_visibility(False)
        self._video.on(
            "loadedmetadata", self._metadata,
            js_handler="(e) => emit(e.target.duration, e.target.videoWidth, e.target.videoHeight)",
        )
        attach_file_picker(self._box, save_uploaded_video, self._show_file)

    def clear(self) -> None:
        self.path = None
        self._video.set_source("")
        self._show(False)
        self._on_metadata(None, None, None)

    async def _show_file(self, path: str) -> None:
        self.path = path
        self._video.set_source(to_url(path))
        self._show(True)

    def _metadata(self, e) -> None:
        duration, width, height = (list(e.args) + [None, None, None])[:3]
        if self.path is None or not isinstance(duration, (int, float)) or duration != duration or duration == float("inf"):
            return  # removed meanwhile, or a stream without a known length
        self._on_metadata(float(duration), int(width or 0) or None, int(height or 0) or None)

    def _show(self, has_video: bool) -> None:
        self._video.set_visibility(has_video)
        self._placeholder.set_visibility(not has_video)
        self._badge.set_visibility(has_video)
        if has_video:
            self._box.classes(remove="aive-pick")
        else:
            self._box.classes(add="aive-pick")
