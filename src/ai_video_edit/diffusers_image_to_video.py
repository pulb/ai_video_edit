# SPDX-License-Identifier: GPL-3.0-or-later
"""
Image to video with diffusers instead of ComfyUI (MODEL_WORKFLOW=wan22_diffusers),
as r3gm's "wan2-2-fp8da-aoti-preview" Space runs it: WanImageToVideoPipeline on
WAMU v2, a Wan 2.2 I2V A14B checkpoint in diffusers format, at the Space's
defaults (6 steps, CFG 1, the checkpoint's own UniPC scheduler at shift 3).

The pipeline runs in the app's own process. Its weights (data/wan22_diffusers/
files.json, pinned to one commit) are loaded one part at a time and quantized
with torchao as the Space does: the transformers to fp8 (weights and
activations; int8 weights on a GPU older than Ada, which has no fp8), the text
encoder to int8 weights. The Space's ahead-of-time compiled blocks are left
out: they are built for its ZeroGPU hardware.

Frame interpolation is ComfyUI's RIFE 4.26, the other models' own, run in this
process from the ComfyUI checkout the app is started in (the Space runs the
same RIFE version from a zip of Python code).
"""
import os
import sys
import threading
from pathlib import Path
from typing import Callable, Iterator, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

from ai_video_edit.core import media
from ai_video_edit.core.errors import GenerationCancelled, GenerationError
from ai_video_edit.core.paths import new_work_file
from ai_video_edit.core.types import (
    I2V_FPS, MIN_IMAGE_SIDE, GenerationProgress, GenerationResult, ImageToVideoParams, ProgressStage, Quality,
    i2v_canvas_size, i2v_frames,
)
from ai_video_edit.core.uploads import image_size
from ai_video_edit.image_to_video import ImageToVideoModel

PIPELINE_DIR = Path("models/diffusers/wamu_v2_i2v_lightning")
RIFE_MODEL = "rife_v4.26.safetensors"
STEPS = 6
GUIDANCE = 1.0
QUEUE_POLL_SECONDS = 0.5


def fit_image(path: str, canvas: Tuple[int, int]) -> Image.Image:
    """The image upright, in RGB, scaled to cover the canvas and cropped to its centre (as WanImageToVideo does)."""
    with Image.open(path) as image:
        return ImageOps.fit(ImageOps.exif_transpose(image).convert("RGB"), canvas, Image.Resampling.LANCZOS)


def load_pipeline(path: Path, device: str = "cuda"):
    """
    The pipeline, part by part straight onto the device, so neither RAM nor the
    GPU ever holds more than one part unquantized. On a CPU nothing is quantized.
    """
    import torch
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanTransformer3DModel
    from transformers import UMT5EncoderModel

    def quantize(module, config):
        if device == "cuda":
            from torchao.quantization import quantize_

            quantize_(module, config)
        return module

    fp8, int8 = None, None
    if device == "cuda":
        from torchao.quantization import Float8DynamicActivationFloat8WeightConfig, Int8WeightOnlyConfig

        int8 = Int8WeightOnlyConfig()
        fp8 = Float8DynamicActivationFloat8WeightConfig() if torch.cuda.get_device_capability() >= (8, 9) else int8
        print(f"[wan22_diffusers] transformers quantized to {'fp8' if fp8 is not int8 else 'int8 weights (no fp8 on this GPU)'}",
              flush=True)

    dtype = torch.bfloat16
    parts = {}
    for name in ("transformer", "transformer_2"):
        parts[name] = quantize(
            WanTransformer3DModel.from_pretrained(path, subfolder=name, torch_dtype=dtype, device_map=device), fp8,
        )
    parts["text_encoder"] = quantize(
        UMT5EncoderModel.from_pretrained(path, subfolder="text_encoder", dtype=dtype, device_map=device), int8,
    )
    parts["vae"] = AutoencoderKLWan.from_pretrained(path, subfolder="vae", torch_dtype=torch.float32, device_map=device)
    pipe = WanImageToVideoPipeline.from_pretrained(path, torch_dtype=dtype, **parts)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def interpolate(frames: np.ndarray, multiplier: int):
    """
    The (T, H, W, 3) float frames in [0, 1] with multiplier - 1 frames between
    each two, as a tensor: ComfyUI's FrameInterpolate with RIFE 4.26 from its
    models folder.
    """
    import torch

    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())  # the ComfyUI checkout the app runs in
    from comfy_extras.nodes_frame_interpolation import FrameInterpolate, FrameInterpolationModelLoader

    model = FrameInterpolationModelLoader.execute(RIFE_MODEL).result[0]
    return FrameInterpolate.execute(model, torch.from_numpy(frames), multiplier).result[0]


def to_uint8(frames) -> Iterator[np.ndarray]:
    """The float frames in [0, 1] (an array or a tensor) as uint8 RGB, one at a time, so they never all exist twice."""
    for frame in frames:
        frame = frame.float().cpu().numpy() if hasattr(frame, "cpu") else frame
        yield (np.clip(frame, 0, 1) * 255).round().astype(np.uint8)


class DiffusersImageToVideoModel(ImageToVideoModel):
    name = "wan22_diffusers"
    display_name = "Wan 2.2 I2V WAMU v2 (diffusers)"
    qualities = (Quality.TURBO,)

    def __init__(self) -> None:
        super().__init__()
        self._pipe = None
        self._gpu = threading.Lock()  # one generation at a time: the pipeline is not thread-safe

    def _load_template(self) -> dict:
        return {}

    def _launch(self) -> None:
        if not self._stopping.is_set():
            threading.Thread(target=self._load, name="pipeline-load", daemon=True).start()

    def _load(self) -> None:
        try:
            self._pipe = load_pipeline(PIPELINE_DIR)
        except Exception as exc:  # noqa: BLE001 — shown in the page's header; the traceback goes to the log
            import traceback

            traceback.print_exc()
            self._error = f"Loading the model failed ({type(exc).__name__}: {exc}). Check the log, then restart the app."
            return
        print("The pipeline is ready.", flush=True)
        self._ready.set()

    def _start_message(self) -> Optional[str]:
        return None if self._ready.is_set() else "Loading the model"

    def samplers(self, params: ImageToVideoParams) -> Tuple[List[str], int]:
        return [], STEPS

    def generate(
        self,
        params: ImageToVideoParams,
        on_progress: Optional[Callable[[GenerationProgress], None]] = None,
        cancel: Optional[threading.Event] = None,
    ) -> GenerationResult:
        """Runs the pipeline on this thread; on_progress is called here too. Setting cancel stops it at the next step."""
        report = on_progress or (lambda _progress: None)
        cancelled = cancel.is_set if cancel is not None else (lambda: False)
        self._check(params)
        report(GenerationProgress(ProgressStage.PREPARING))
        try:
            width, height = image_size(params.image_path)
        except OSError as exc:
            raise GenerationError(f"The start image cannot be read: {exc}") from exc
        if min(width, height) < MIN_IMAGE_SIDE:
            raise GenerationError(f"The start image must be at least {MIN_IMAGE_SIDE} × {MIN_IMAGE_SIDE} pixels.")
        canvas = i2v_canvas_size(width, height, params.resolution)
        image = fit_image(params.image_path, canvas)
        try:
            last_image = fit_image(params.end_image_path, canvas) if params.end_image_path else None
        except OSError as exc:
            raise GenerationError(f"The last image cannot be read: {exc}") from exc
        seed = self._seed(params.seed)
        frames = i2v_frames(params.seconds)

        if not self._gpu.acquire(blocking=False):
            report(GenerationProgress(ProgressStage.QUEUED))
            while not self._gpu.acquire(timeout=QUEUE_POLL_SECONDS):
                if cancelled():
                    raise GenerationCancelled("The generation was cancelled.")
        try:
            print(f"[{self.name}] {canvas[0]}x{canvas[1]} {frames} frames last_image={last_image is not None} "
                  f"interpolation={params.interpolation}x seed={seed}", flush=True)
            video = self._run(image, last_image, params, canvas, frames, seed, report, cancelled)
            report(GenerationProgress(ProgressStage.FINISHING))
            if params.interpolation > 1:
                video = interpolate(video, params.interpolation)
            path = str(new_work_file(self.name, ".mp4"))
            media.write_video(to_uint8(video), I2V_FPS * params.interpolation, path)
        finally:
            self._gpu.release()
        return GenerationResult(video_path=path, actual_seed=seed)

    def _run(self, image, last_image, params, canvas, frames, seed, report, cancelled) -> np.ndarray:
        """The pipeline's (T, H, W, 3) float frames in [0, 1]."""
        import torch

        if cancelled():
            raise GenerationCancelled("The generation was cancelled.")
        report(GenerationProgress(ProgressStage.LOADING))

        def on_step(_pipe, step, _timestep, _tensors):
            if cancelled():
                raise GenerationCancelled("The generation was cancelled.")
            report(GenerationProgress(ProgressStage.SAMPLING, step + 1, STEPS))
            return {}

        device = "cuda" if torch.cuda.is_available() else "cpu"
        result = self._pipe(
            image=image,
            last_image=last_image,
            prompt=params.prompt.strip(),
            negative_prompt=params.negative_prompt.strip(),
            width=canvas[0],
            height=canvas[1],
            num_frames=frames,
            num_inference_steps=STEPS,
            guidance_scale=GUIDANCE,
            guidance_scale_2=GUIDANCE,
            generator=torch.Generator(device=device).manual_seed(seed),
            output_type="np",
            callback_on_step_end=on_step,
        )
        return result.frames[0]
