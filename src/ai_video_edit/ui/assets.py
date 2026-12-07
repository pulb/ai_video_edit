# SPDX-License-Identifier: GPL-3.0-or-later
"""
The UI's stylesheet (static/widgets.css, with the accent and frame colours
filled in). It needs no !important against Quasar: NiceGUI puts Quasar's
styles in a CSS @layer, and unlayered rules outrank layered ones.
"""
from pathlib import Path

from ai_video_edit.ui.helpers import FRAME_BORDER, FRAME_BORDER_HOVER, PRIMARY_COLOR

STATIC_DIR = Path(__file__).resolve().parent / "static"

WIDGET_CSS = (
    (STATIC_DIR / "widgets.css").read_text(encoding="utf-8")
    .replace("__PRIMARY_COLOR__", PRIMARY_COLOR)
    .replace("__FRAME_BORDER_HOVER__", FRAME_BORDER_HOVER)
    .replace("__FRAME_BORDER__", FRAME_BORDER)
)
