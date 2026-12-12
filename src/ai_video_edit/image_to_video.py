# SPDX-License-Identifier: GPL-3.0-or-later
"""
Image to video (MODEL_WORKFLOW=wan22_i2v), run locally in ComfyUI: Wan 2.2
I2V A14B, as in ComfyUI's own Wan 2.2 image-to-video templates, animating a
start image (and, if given, towards a last image) as the prompt describes.
The generated 16 fps frames can be multiplied by RIFE frame interpolation
(ComfyUI's built-in FrameInterpolate) for smoother motion.

Wan 2.2 A14B is two experts: the high-noise model samples the first half of
the steps, the low-noise model the rest. data/wan22_i2v/workflow.json is the
workflow in API format (the setup is comfy_model.py's). Its nodes: 1/2 the
start/last image, 10/11 the high/low-noise model, 12/13 their Turbo LoRAs,
14/15 their ModelSamplingSD3, 16 the plain high-noise model's (Balanced), 20 the UMT5 text encoder, 21 the VAE, 22/23 the
prompt/negative prompt, 30 WanImageToVideo (WanFirstLastFrameToVideo with a
last image), 39 Balanced's first sampler, 40/41 the high/low-noise samplers, 50 VAEDecode, 51/52 frame
interpolation, 53 CreateVideo, 54 SaveVideo.
"""
import copy
import threading
from typing import Callable, List, Optional, Tuple

from ai_video_edit.comfy import client as comfy_client
from ai_video_edit.comfy_model import ComfyModel
from ai_video_edit.core.errors import GenerationError
from ai_video_edit.core.types import (
    I2V_FPS, I2V_RESOLUTIONS, INTERPOLATIONS, MIN_IMAGE_SIDE, GenerationProgress, GenerationResult, ImageToVideoParams,
    ProgressStage, Quality, i2v_canvas_size, i2v_frames,
)
from ai_video_edit.core.uploads import image_size

SAMPLER = ("euler", "simple")

# (steps, stages): each stage is (sampler node, cfg, the step it ends at; None
# for the last), run one after the other. Turbo and Full are ComfyUI's Wan 2.2
# I2V template's: Turbo with lightx2v's 4-step LoRAs at 1.0 (their October
# 2025 version, whose own workflow uses the same steps and sigmas), Full
# without them, the high-noise model taking the first half of the steps in both.
# The LoRAs slow the motion down, which the high-noise model's first steps
# decide; Balanced runs those without the LoRA and with guidance (node 39,
# on the plain high-noise model), then continues as Turbo.
RECIPES = {
    Quality.TURBO: (4, (("40", 1.0, 2), ("41", 1.0, None))),
    Quality.BALANCED: (8, (("39", 3.5, 2), ("40", 1.0, 4), ("41", 1.0, None))),
    Quality.FULL: (20, (("40", 3.5, 10), ("41", 3.5, None))),
}


def build_workflow(
    template: dict, image_name: str, end_image_name: Optional[str], canvas: Tuple[int, int],
    params: ImageToVideoParams, seed: int,
) -> dict:
    """The API-format workflow for one generation; the names are the images' names in ComfyUI's input folder."""
    wf = copy.deepcopy(template)
    wf["1"]["inputs"]["image"] = image_name
    wf["22"]["inputs"]["text"] = params.prompt.strip()
    wf["23"]["inputs"]["text"] = params.negative_prompt.strip()

    conditioning = wf["30"]
    width, height = canvas
    conditioning["inputs"].update(width=width, height=height, length=i2v_frames(params.seconds))
    if end_image_name:
        wf["2"]["inputs"]["image"] = end_image_name
        conditioning["class_type"] = "WanFirstLastFrameToVideo"
        conditioning["inputs"]["end_image"] = ["2", 0]
    else:
        del wf["2"]

    steps, stages = RECIPES[params.quality]
    if params.quality is Quality.FULL:
        del wf["12"], wf["13"]
        wf["14"]["inputs"]["model"] = ["10", 0]
        wf["15"]["inputs"]["model"] = ["11", 0]
    if params.quality is not Quality.BALANCED:
        del wf["16"], wf["39"]
    start, latent = 0, ["30", 2]
    for index, (node, cfg, end) in enumerate(stages):
        wf[node]["inputs"].update(
            noise_seed=seed, steps=steps, cfg=cfg, sampler_name=SAMPLER[0], scheduler=SAMPLER[1],
            start_at_step=start, end_at_step=10000 if end is None else end, latent_image=latent,
            add_noise="enable" if index == 0 else "disable",
            return_with_leftover_noise="disable" if end is None else "enable",
        )
        start, latent = end, [node, 0]

    if params.interpolation > 1:
        wf["52"]["inputs"]["multiplier"] = params.interpolation
    else:
        del wf["51"], wf["52"]
        wf["53"]["inputs"]["images"] = ["50", 0]
    wf["53"]["inputs"]["fps"] = float(I2V_FPS * params.interpolation)
    return wf


class ImageToVideoModel(ComfyModel):
    """Wan 2.2 I2V; a subclass with another workflow overrides fps, qualities, build() and samplers()."""

    name = "wan22_i2v"
    display_name = "Wan 2.2 I2V A14B"
    fps = I2V_FPS
    fps_options: Tuple[int, ...] = ()  # other frame rates a request may ask for
    qualities = tuple(RECIPES)
    required_nodes = [
        "WanImageToVideo", "WanFirstLastFrameToVideo", "FrameInterpolationModelLoader", "FrameInterpolate",
        "CreateVideo", "SaveVideo",
    ]
    nodes_hint = "it needs a ComfyUI with built-in frame interpolation (0.47.0 or newer)."

    def _check(self, params: ImageToVideoParams) -> None:
        self._check_ready(params.seed)
        if not params.image_path:
            raise GenerationError("Please upload a start image.")
        if not params.prompt.strip():
            raise GenerationError("Please describe in the prompt what happens in the video.")
        if params.quality not in self.qualities:
            raise GenerationError(f"The quality must be one of {', '.join(q.value for q in self.qualities)}.")
        if params.resolution not in I2V_RESOLUTIONS:
            raise GenerationError(f"The resolution must be one of {', '.join(I2V_RESOLUTIONS)}.")
        if params.interpolation not in INTERPOLATIONS:
            raise GenerationError(f"The frame interpolation must be one of {', '.join(f'{m}×' for m in INTERPOLATIONS)}.")
        if params.fps not in (None, self.fps, *self.fps_options):
            rates = sorted({self.fps, *self.fps_options})
            raise GenerationError(f"The frame rate must be one of {', '.join(f'{r} fps' for r in rates)}.")

    def build(
        self, image_name: str, end_image_name: Optional[str], canvas: Tuple[int, int], params: ImageToVideoParams, seed: int,
    ) -> dict:
        return build_workflow(self._template, image_name, end_image_name, canvas, params, seed)

    def samplers(self, params: ImageToVideoParams) -> Tuple[List[str], int]:
        """The sampler nodes, in order, and their steps in all: what the progress counts."""
        steps, stages = RECIPES[params.quality]
        return [node for node, _, _ in stages], steps

    def generate(
        self,
        params: ImageToVideoParams,
        on_progress: Optional[Callable[[GenerationProgress], None]] = None,
        cancel: Optional[threading.Event] = None,
    ) -> GenerationResult:
        """
        Uploads the images to ComfyUI, runs the workflow and fetches the video.
        on_progress is called on this thread; setting cancel stops this
        request's ComfyUI job (GenerationCancelled).
        """
        self._check(params)
        if on_progress is not None:
            on_progress(GenerationProgress(ProgressStage.PREPARING))
        try:
            width, height = image_size(params.image_path)
        except OSError as exc:
            raise GenerationError(f"The start image cannot be read: {exc}") from exc
        if min(width, height) < MIN_IMAGE_SIDE:
            raise GenerationError(f"The start image must be at least {MIN_IMAGE_SIDE} × {MIN_IMAGE_SIDE} pixels.")
        canvas = i2v_canvas_size(width, height, params.resolution)
        seed = self._seed(params.seed)
        end_name = comfy_client.upload_file(params.end_image_path) if params.end_image_path else None
        workflow = self.build(comfy_client.upload_file(params.image_path), end_name, canvas, params, seed)
        fps = params.fps or self.fps
        print(
            f"[{self.name}] {canvas[0]}x{canvas[1]} {i2v_frames(params.seconds, fps)} frames at {fps} fps "
            f"last_image={bool(end_name)} quality={params.quality.value} interpolation={params.interpolation}x seed={seed}",
            flush=True,
        )
        nodes, steps = self.samplers(params)
        return self.run_workflow(workflow, seed, nodes, steps, on_progress, cancel)
