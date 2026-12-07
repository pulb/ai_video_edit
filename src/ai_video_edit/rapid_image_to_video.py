# SPDX-License-Identifier: GPL-3.0-or-later
"""
Image to video with Phr00t's Rapid AIO, NSFW version (MODEL_WORKFLOW=wan22_rapid):
one checkpoint with the model, the text encoder and the VAE, a merge of
SkyReels V2 I2V (a Wan 2.1 fine-tune) with Wan 2.2 I2V's low-noise model,
speed-up LoRAs and NSFW LoRAs merged in. It samples in one pass of 4 steps at CFG 1, as its example
workflow does, so it has one quality and ignores the negative prompt. Being a
Wan 2.1 model, it also takes the start (and last) image through CLIP vision.

data/wan22_rapid/workflow.json's nodes: 1/2 the start/last image, 10 the
checkpoint, 14 its ModelSamplingSD3, 17 CLIP vision, 18/19 the start/last
image's CLIP vision encoding, 22/23 the prompt/negative prompt, 30
WanImageToVideo (WanFirstLastFrameToVideo with a last image), 40 the sampler,
50 VAEDecode, 51/52 frame interpolation, 53 CreateVideo, 54 SaveVideo.
"""
import copy
from typing import List, Optional, Tuple

from ai_video_edit.core.types import RAPID_FPS, ImageToVideoParams, Quality, i2v_frames
from ai_video_edit.image_to_video import ImageToVideoModel

STEPS = 4
# The README's sampler for this version (v10).
SAMPLER = ("euler_ancestral", "beta")


def build_workflow(
    template: dict, image_name: str, end_image_name: Optional[str], canvas: Tuple[int, int],
    params: ImageToVideoParams, seed: int,
) -> dict:
    """The API-format workflow for one generation; the names are the images' names in ComfyUI's input folder."""
    wf = copy.deepcopy(template)
    wf["1"]["inputs"]["image"] = image_name
    wf["22"]["inputs"]["text"] = params.prompt.strip()
    wf["23"]["inputs"]["text"] = params.negative_prompt.strip()

    conditioning = wf["30"]["inputs"]
    width, height = canvas
    conditioning.update(width=width, height=height, length=i2v_frames(params.seconds, RAPID_FPS))
    if end_image_name:
        wf["2"]["inputs"]["image"] = end_image_name
        wf["30"]["class_type"] = "WanFirstLastFrameToVideo"
        conditioning["clip_vision_start_image"] = conditioning.pop("clip_vision_output")
        conditioning.update(end_image=["2", 0], clip_vision_end_image=["19", 0])
    else:
        del wf["2"], wf["19"]

    wf["40"]["inputs"].update(seed=seed, steps=STEPS, cfg=1.0, sampler_name=SAMPLER[0], scheduler=SAMPLER[1])

    if params.interpolation > 1:
        wf["52"]["inputs"]["multiplier"] = params.interpolation
    else:
        del wf["51"], wf["52"]
        wf["53"]["inputs"]["images"] = ["50", 0]
    wf["53"]["inputs"]["fps"] = float(RAPID_FPS * params.interpolation)
    return wf


class RapidImageToVideoModel(ImageToVideoModel):
    name = "wan22_rapid"
    display_name = "Wan 2.2 Rapid AIO NSFW (Phr00t)"
    fps = RAPID_FPS
    qualities = (Quality.TURBO,)

    def build(
        self, image_name: str, end_image_name: Optional[str], canvas: Tuple[int, int], params: ImageToVideoParams, seed: int,
    ) -> dict:
        return build_workflow(self._template, image_name, end_image_name, canvas, params, seed)

    def samplers(self, params: ImageToVideoParams) -> Tuple[List[str], int]:
        return ["40"], STEPS
