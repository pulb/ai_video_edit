# SPDX-License-Identifier: GPL-3.0-or-later
"""The models the app can run, by the name MODEL_WORKFLOW (or --workflow) picks them with."""
from typing import Dict, Type

from ai_video_edit.character_swap import CharacterSwapModel
from ai_video_edit.comfy_model import ComfyModel
from ai_video_edit.diffusers_image_to_video import DiffusersImageToVideoModel
from ai_video_edit.image_to_video import ImageToVideoModel
from ai_video_edit.mega_image_to_video import MegaImageToVideoModel
from ai_video_edit.rapid_image_to_video import RapidImageToVideoModel

MODELS: Dict[str, Type[ComfyModel]] = {
    model.name: model
    for model in (
        CharacterSwapModel, ImageToVideoModel, RapidImageToVideoModel, MegaImageToVideoModel, DiffusersImageToVideoModel,
    )
}
DEFAULT_MODEL = CharacterSwapModel.name


def get_model(name: str) -> ComfyModel:
    """A new model of this name; raises ValueError for an unknown one."""
    try:
        return MODELS[name]()
    except KeyError:
        raise ValueError(f"Unknown workflow {name!r}: it must be one of {', '.join(sorted(MODELS))}.") from None
