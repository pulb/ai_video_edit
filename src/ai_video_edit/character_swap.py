# SPDX-License-Identifier: GPL-3.0-or-later
"""
Character swap (MODEL_WORKFLOW=character_swap), run locally in ComfyUI: MiniMax-H3's reference-to-video
(ref2va) model with Akatz Labs' Character Swap LoRA v1.5
(huggingface.co/akatz-ai/MiniMax-H3-Character-Swap-LoRA), as in the
hugging-apps/minimax-h3-character-swap-lora Space and the LoRA author's
native ComfyUI workflow. The clip is <Video 1>, the character's photo
<Picture 1>; the prompt says who to replace.

data/character_swap/workflow.json is the workflow in API format (the setup
is comfy_model.py's). Its nodes: 1 LoadVideo, 2 GetVideoComponents,
3 LoadImage, 10 UNETLoader, 11 MiniMaxH3SigmaShift, 12 the Turbo LoRA, 13 the character
LoRA, 20 the Qwen3-VL text encoder, 21/22 the video/audio VAE, 30
MiniMaxH3ReferenceToVideo, 40-44 the sampler, 50/51 the video/audio decode,
52 CreateVideo, 53 SaveVideo.
"""
import copy
import threading
from typing import Callable, Optional

from ai_video_edit.comfy import client as comfy_client
from ai_video_edit.comfy_model import ComfyModel
from ai_video_edit.core.errors import GenerationCancelled, GenerationError
from ai_video_edit.core.media import MediaError, PreparedClip, prepare_clip
from ai_video_edit.core.types import (
    RESOLUTIONS, GenerationProgress, GenerationResult, ProgressStage, Quality, Soundtrack, SwapParams, canvas_size,
)

SAMPLER_NODE = "44"
MAX_LORA_STRENGTH = 2.0

# (sampler, scheduler, steps). Turbo is the LoRA author's tested recipe (with
# the FL2V Turbo 8-step LoRA at 1.0, CFG 1); Full their native workflow's
# default without Turbo.
RECIPES = {
    Quality.TURBO: ("er_sde", "normal", 8),
    Quality.FULL: ("res_multistep", "simple", 20),
}


def build_workflow(template: dict, clip: PreparedClip, clip_name: str, image_name: str, params: SwapParams, seed: int) -> dict:
    """The API-format workflow for one generation; the names are the files' names in ComfyUI's input folder."""
    wf = copy.deepcopy(template)
    wf["1"]["inputs"]["file"] = clip_name
    wf["3"]["inputs"]["image"] = image_name

    width, height = canvas_size(clip.width, clip.height, params.resolution)
    ref = wf["30"]["inputs"]
    ref.update(prompt=params.prompt.strip(), width=width, height=height, length=clip.frames,
               ref_image_size="max" if params.detailed_reference else "match")
    if not clip.has_audio:
        del ref["ref_video_audios.ref_video_audio_0"]

    wf["13"]["inputs"]["strength_model"] = float(params.lora_strength)
    sampler, scheduler, steps = RECIPES[params.quality]
    if params.quality is Quality.FULL:
        del wf["12"]
        wf["13"]["inputs"]["model"] = ["11", 0]
    wf["42"]["inputs"]["sampler_name"] = sampler
    wf["43"]["inputs"].update(scheduler=scheduler, steps=steps)
    wf["40"]["inputs"]["noise_seed"] = seed

    video = wf["52"]["inputs"]
    if params.soundtrack is Soundtrack.GENERATED:
        video["audio"] = ["51", 0]
    else:
        del wf["51"]
        if not clip.has_audio:
            del video["audio"]
    return wf


class CharacterSwapModel(ComfyModel):
    name = "character_swap"
    display_name = "MiniMax-H3 Character Swap LoRA v1.5"
    required_nodes = ["MiniMaxH3ReferenceToVideo", "MiniMaxH3SigmaShift", "GetVideoComponents", "CreateVideo", "SaveVideo"]
    nodes_hint = "it needs a ComfyUI with MiniMax-H3 support (0.47.0 or newer)."

    def _check(self, params: SwapParams) -> None:
        self._check_ready(params.seed)
        if not params.video_path:
            raise GenerationError("Please upload a video.")
        if not params.image_path:
            raise GenerationError("Please upload a photo of the new character.")
        if not params.prompt.strip():
            raise GenerationError("Please say in the prompt who to replace in <Video 1>.")
        if params.resolution not in RESOLUTIONS:
            raise GenerationError(f"The resolution must be one of {', '.join(RESOLUTIONS)}.")
        if params.quality not in RECIPES:
            raise GenerationError(f"The quality must be one of {', '.join(q.value for q in RECIPES)}.")
        if not 0 <= params.lora_strength <= MAX_LORA_STRENGTH:
            raise GenerationError(f"The LoRA strength must be between 0 and {MAX_LORA_STRENGTH:g}.")

    def generate(
        self,
        params: SwapParams,
        on_progress: Optional[Callable[[GenerationProgress], None]] = None,
        cancel: Optional[threading.Event] = None,
    ) -> GenerationResult:
        """
        Prepares the clip (core/media.py), uploads it and the photo to ComfyUI,
        runs the workflow and fetches the video. on_progress is called on this
        thread; setting cancel stops this request's ComfyUI job (GenerationCancelled).
        """
        self._check(params)
        if on_progress is not None:
            on_progress(GenerationProgress(ProgressStage.PREPARING))
        try:
            clip = prepare_clip(params.video_path)
        except MediaError as exc:
            raise GenerationError(str(exc)) from exc
        if cancel is not None and cancel.is_set():
            raise GenerationCancelled("Generation cancelled.")
        seed = self._seed(params.seed)
        workflow = build_workflow(
            self._template, clip, comfy_client.upload_file(clip.path), comfy_client.upload_file(params.image_path), params, seed
        )
        ref = workflow["30"]["inputs"]
        print(
            f"[character_swap] {ref['width']}x{ref['height']} {clip.frames} frames quality={params.quality.value} "
            f"lora={params.lora_strength:g} ref_image_size={ref['ref_image_size']} sound={params.soundtrack.value} seed={seed}",
            flush=True,
        )
        return self.run_workflow(workflow, seed, [SAMPLER_NODE], RECIPES[params.quality][2], on_progress, cancel)
