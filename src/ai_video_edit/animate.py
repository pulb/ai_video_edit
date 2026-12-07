# SPDX-License-Identifier: GPL-3.0-or-later
"""
Character animation (MODEL_WORKFLOW=wan_animate2), run locally in ComfyUI:
Wan-Animate-2's distilled model (github.com/Wan-Video/Wan-Animate-2), as in
ComfyUI's "Wan Animate 2 Distilled: Motion Transfer" template. The character
in a photo performs the motion of a driving video: body motion, facial
expressions and hand gestures, read straight from the video (no pose
extraction). The photo keeps its look; the video gives the motion and the sound.

The driving video is prepared like the character swap's clip (core/media.py),
on ANIMATE_GRID. data/wan_animate2/workflow.json is the workflow in API format
(the setup is comfy_model.py's). Its nodes: 1 LoadVideo, 2 GetVideoComponents,
3 LoadImage, 4/5 the video and the photo scaled (and cropped) to the canvas,
6 the video's first frame, 10 UNETLoader, 11 ContextWindowsManual (videos
longer than one window), 12 WanAnimate2Cache, 13 ModelSamplingSD3, 20 the
UMT5 text encoder, 21 the VAE, 22 CLIP vision, 23/24/25 the prompt, negative
prompt and motion prompt, 26/27 the photo's and the first frame's CLIP
vision, 30 WanAnimate2ToVideo, 40-42 the sampler (10 steps, no guidance; the
scheduler reads the unshifted model, as in the template), 43
TrimVideoLatent, 50 VAEDecode, 53 CreateVideo, 54 SaveVideo.
"""
import copy
import threading
from typing import Callable, Optional, Tuple

from ai_video_edit.comfy import client as comfy_client
from ai_video_edit.comfy_model import ComfyModel
from ai_video_edit.core.errors import GenerationCancelled, GenerationError
from ai_video_edit.core.media import MediaError, PreparedClip, prepare_clip
from ai_video_edit.core.types import (
    ANIMATE_GRID, ANIMATE_WINDOW_FRAMES, I2V_RESOLUTIONS, MAX_POSE_STRENGTH, AnimateParams, GenerationProgress,
    GenerationResult, ProgressStage, animate_prompt_given, i2v_canvas_size,
)

SAMPLER_NODE = "42"
STEPS = 10


def build_workflow(
    template: dict, clip: PreparedClip, clip_name: str, image_name: str, canvas: Tuple[int, int],
    params: AnimateParams, seed: int,
) -> dict:
    """The API-format workflow for one generation; the names are the files' names in ComfyUI's input folder."""
    wf = copy.deepcopy(template)
    wf["1"]["inputs"]["file"] = clip_name
    wf["3"]["inputs"]["image"] = image_name
    width, height = canvas
    for node in ("4", "5"):
        wf[node]["inputs"].update(width=width, height=height)

    wf["23"]["inputs"]["text"] = params.prompt.strip()
    if params.motion_prompt.strip():
        wf["25"]["inputs"]["text"] = params.motion_prompt.strip()
    else:  # WanAnimate2ToVideo then uses the prompt for the motion too
        del wf["25"]
        del wf["30"]["inputs"]["positive_pose"]
    wf["30"]["inputs"].update(width=width, height=height, length=clip.frames, pose_strength=float(params.pose_strength))

    if clip.frames <= ANIMATE_WINDOW_FRAMES:
        del wf["11"]
        wf["12"]["inputs"]["model"] = ["10", 0]
    else:
        # The pose cache grows with every window; system RAM holds it, VRAM would not.
        wf["12"]["inputs"]["device"] = "cpu"
    wf["42"]["inputs"]["noise_seed"] = seed
    if not clip.has_audio:
        del wf["53"]["inputs"]["audio"]
    return wf


class AnimateModel(ComfyModel):
    name = "wan_animate2"
    display_name = "Wan-Animate-2 (distilled)"
    required_nodes = ["WanAnimate2ToVideo", "WanAnimate2Cache", "ContextWindowsManual", "CreateVideo", "SaveVideo"]
    nodes_hint = "it needs a ComfyUI with Wan-Animate-2 support (0.47.0 or newer)."

    def _check(self, params: AnimateParams) -> None:
        self._check_ready(params.seed)
        if not params.video_path:
            raise GenerationError("Please upload a driving video.")
        if not params.image_path:
            raise GenerationError("Please upload a photo of the character.")
        if not animate_prompt_given(params.prompt):
            raise GenerationError("Please describe the character and the background in the prompt.")
        if params.resolution not in I2V_RESOLUTIONS:
            raise GenerationError(f"The resolution must be one of {', '.join(I2V_RESOLUTIONS)}.")
        if not 0 <= params.pose_strength <= MAX_POSE_STRENGTH:
            raise GenerationError(f"The motion strength must be between 0 and {MAX_POSE_STRENGTH:g}.")

    def generate(
        self,
        params: AnimateParams,
        on_progress: Optional[Callable[[GenerationProgress], None]] = None,
        cancel: Optional[threading.Event] = None,
    ) -> GenerationResult:
        """
        Prepares the driving video (core/media.py), uploads it and the photo to
        ComfyUI, runs the workflow and fetches the video. on_progress is called
        on this thread; setting cancel stops this request's ComfyUI job (GenerationCancelled).
        """
        self._check(params)
        if on_progress is not None:
            on_progress(GenerationProgress(ProgressStage.PREPARING))
        try:
            clip = prepare_clip(params.video_path, ANIMATE_GRID)
        except MediaError as exc:
            raise GenerationError(str(exc)) from exc
        if cancel is not None and cancel.is_set():
            raise GenerationCancelled("Generation cancelled.")
        canvas = i2v_canvas_size(clip.width, clip.height, params.resolution)
        seed = self._seed(params.seed)
        workflow = build_workflow(
            self._template, clip, comfy_client.upload_file(clip.path), comfy_client.upload_file(params.image_path),
            canvas, params, seed,
        )
        print(
            f"[wan_animate2] {canvas[0]}x{canvas[1]} {clip.frames} frames motion_prompt={bool(params.motion_prompt.strip())} "
            f"pose_strength={params.pose_strength:g} seed={seed}",
            flush=True,
        )
        return self.run_workflow(workflow, seed, [SAMPLER_NODE], STEPS, on_progress, cancel)
