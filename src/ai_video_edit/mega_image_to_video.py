# SPDX-License-Identifier: GPL-3.0-or-later
"""
Image to video with Phr00t's Rapid AIO Mega, NSFW version
(MODEL_WORKFLOW=wan22_mega): one checkpoint with the model, the text encoder
and the VAE, built on Wan 2.2 Fun VACE's low-noise model with speed-up and NSFW
LoRAs merged in. It samples in one pass of 4 steps at CFG 1, as its example
workflow does, so it has one quality and ignores the negative prompt. Its
speed-up slows the motion down, so a request may ask for 20 or 24 fps instead
of Wan 2.2's 16: the same duration then has more frames, played faster.

The start (and last) image reach the model through VACE: WanVaceToVideo gets a
control video holding them, with grey frames between, and a mask that is 0 on
them and 1 elsewhere. That is what the example workflow's
WanVideoVACEStartToEndFrame (a custom node) makes; built-in nodes make it here.
WanVaceToVideo pads both to the length with grey and 1, so without a last image
the start image and one mask frame are enough.

data/wan22_mega/workflow.json's nodes: 1/2 the start/last image, 10 the
checkpoint, 14 its ModelSamplingSD3, 22/23 the prompt/negative prompt, 31/32
the start/last image at the canvas size, 33 one black frame, 34/35 the white
and black frames between, 36 their blend (grey), 37/38 the control video, 24/25
the mask frames, 26 the mask, 30 WanVaceToVideo, 40 the sampler, 50 VAEDecode,
51/52 frame interpolation, 53 CreateVideo, 54 SaveVideo.
"""
import copy
from typing import List, Optional, Tuple

from ai_video_edit.core.types import I2V_FPS, MEGA_FPS_OPTIONS, ImageToVideoParams, Quality, i2v_frames
from ai_video_edit.image_to_video import ImageToVideoModel

STEPS = 4
# The sampler of the merge's own test workflow, stored in the checkpoint, and of the README for v12.
SAMPLER = ("dpmpp_sde", "beta")


def build_workflow(
    template: dict, image_name: str, end_image_name: Optional[str], canvas: Tuple[int, int],
    params: ImageToVideoParams, seed: int,
) -> dict:
    """The API-format workflow for one generation; the names are the images' names in ComfyUI's input folder."""
    wf = copy.deepcopy(template)
    wf["1"]["inputs"]["image"] = image_name
    wf["22"]["inputs"]["text"] = params.prompt.strip()
    wf["23"]["inputs"]["text"] = params.negative_prompt.strip()

    width, height = canvas
    fps = params.fps or I2V_FPS
    length = i2v_frames(params.seconds, fps)
    wf["30"]["inputs"].update(width=width, height=height, length=length)
    for node in ("31", "32", "33", "34", "35"):
        wf[node]["inputs"].update(width=width, height=height)
    if end_image_name:
        wf["2"]["inputs"]["image"] = end_image_name
        for node in ("34", "35"):
            wf[node]["inputs"]["batch_size"] = length - 2
    else:
        for node in ("2", "32", "34", "35", "36", "37", "38", "24", "25"):
            del wf[node]
        wf["30"]["inputs"]["control_video"] = ["31", 0]
        wf["26"]["inputs"]["image"] = ["33", 0]

    wf["40"]["inputs"].update(seed=seed, steps=STEPS, cfg=1.0, sampler_name=SAMPLER[0], scheduler=SAMPLER[1])

    if params.interpolation > 1:
        wf["52"]["inputs"]["multiplier"] = params.interpolation
    else:
        del wf["51"], wf["52"]
        wf["53"]["inputs"]["images"] = ["50", 0]
    wf["53"]["inputs"]["fps"] = float(fps * params.interpolation)
    return wf


class MegaImageToVideoModel(ImageToVideoModel):
    name = "wan22_mega"
    display_name = "Wan 2.2 Rapid AIO Mega NSFW (Phr00t)"
    fps_options = MEGA_FPS_OPTIONS
    qualities = (Quality.TURBO,)
    required_nodes = ImageToVideoModel.required_nodes + ["WanVaceToVideo", "ImageBatch", "ImageBlend"]

    def build(
        self, image_name: str, end_image_name: Optional[str], canvas: Tuple[int, int], params: ImageToVideoParams, seed: int,
    ) -> dict:
        return build_workflow(self._template, image_name, end_image_name, canvas, params, seed)

    def samplers(self, params: ImageToVideoParams) -> Tuple[List[str], int]:
        return ["40"], STEPS
