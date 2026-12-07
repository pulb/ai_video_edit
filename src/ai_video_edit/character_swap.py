# SPDX-License-Identifier: GPL-3.0-or-later
"""
The model the app runs, locally in ComfyUI: MiniMax-H3's reference-to-video
(ref2va) model with Akatz Labs' Character Swap LoRA v1.5
(huggingface.co/akatz-ai/MiniMax-H3-Character-Swap-LoRA), as in the
hugging-apps/minimax-h3-character-swap-lora Space and the LoRA author's
native ComfyUI workflow. The clip is <Video 1>, the character's photo
<Picture 1>; the prompt says who to replace.

data/character_swap.json is the workflow in API format; data/models.json lists
the weight files, downloaded into ComfyUI's models/ folder at start when they
are missing. Its nodes: 1 LoadVideo, 2 GetVideoComponents, 3 LoadImage,
10 UNETLoader, 11 MiniMaxH3SigmaShift, 12 the Turbo LoRA, 13 the character
LoRA, 20 the Qwen3-VL text encoder, 21/22 the video/audio VAE, 30
MiniMaxH3ReferenceToVideo, 40-44 the sampler, 50/51 the video/audio decode,
52 CreateVideo, 53 SaveVideo.
"""
import copy
import json
import random
import shlex
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Callable, List, Optional

from ai_video_edit.comfy import client as comfy_client
from ai_video_edit.comfy import downloads, gpu
from ai_video_edit.core.errors import GenerationCancelled, GenerationError
from ai_video_edit.core.media import MediaError, PreparedClip, prepare_clip
from ai_video_edit.core.types import (
    RESOLUTIONS, SEED_MAX, GenerationProgress, GenerationResult, ProgressStage, Quality, SetupProgress, Soundtrack,
    SwapParams, canvas_size,
)

DATA_DIR = Path(__file__).resolve().parent / "data"
WORKFLOW_PATH = DATA_DIR / "character_swap.json"
MODELS_PATH = DATA_DIR / "models.json"
DISPLAY_NAME = "MiniMax-H3 Character Swap LoRA v1.5"
SAMPLER_NODE = "44"
REQUIRED_NODES = ["MiniMaxH3ReferenceToVideo", "MiniMaxH3SigmaShift", "GetVideoComponents", "CreateVideo", "SaveVideo"]
COMFY_POLL_SECONDS = 0.5
MAX_LORA_STRENGTH = 2.0

# (sampler, scheduler, steps). Turbo is the LoRA author's tested recipe (with
# the FL2V Turbo 8-step LoRA at 1.0, CFG 1); Full their native workflow's
# default without Turbo.
RECIPES = {
    Quality.TURBO: ("er_sde", "normal", 8),
    Quality.FULL: ("res_multistep", "simple", 20),
}


def load_models() -> dict:
    return json.loads(MODELS_PATH.read_text(encoding="utf-8"))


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


class CharacterSwapModel:
    display_name = DISPLAY_NAME

    def __init__(self) -> None:
        self._template = json.loads(WORKFLOW_PATH.read_text(encoding="utf-8"))
        self._models = load_models()
        self._process: Optional[subprocess.Popen] = None
        self._download_status: Optional[downloads.DownloadStatus] = None
        self._ready = threading.Event()
        self._error: Optional[str] = None
        self._stopping = threading.Event()

    # ------------------------------------------------------------ setup

    def _files(self) -> List[dict]:
        return self._models["files"]

    def pending_downloads(self) -> List[dict]:
        """The weight files not yet in ComfyUI's models/ folder (paths relative to the ComfyUI root)."""
        return [
            {"url": f["url"], "dest": Path(f["folder"]) / f["name"], "sha256": f.get("sha256"), "size": f.get("size")}
            for f in self._files() if not (Path(f["folder"]) / f["name"]).is_file()
        ]

    def download_size(self) -> int:
        return sum(item.get("size") or 0 for item in self.pending_downloads())

    def start(self) -> None:
        """Downloads the missing weight files in the background, then launches ComfyUI."""
        pending = self.pending_downloads()
        if not pending:
            self._launch_comfy()
            return
        status = self._download_status = downloads.DownloadStatus()
        threading.Thread(
            target=downloads.run_downloads, args=(pending, status, self._stopping, self._launch_comfy),
            name="model-downloads", daemon=True,
        ).start()

    def _launch_comfy(self) -> None:
        if self._stopping.is_set():
            return
        weights = sum((Path(f["folder"]) / f["name"]).stat().st_size for f in self._files()
                      if (Path(f["folder"]) / f["name"]).is_file())
        args, reason = gpu.comfy_extra_args(weights, self._models.get("vram_headroom_gb"))
        print(f"ComfyUI arguments: {shlex.join(args) or '(none)'} ({reason})", flush=True)
        self._process = comfy_client.launch_comfy_process(args)
        threading.Thread(target=self._watch_comfy, args=(self._process,), name="comfy-start", daemon=True).start()

    def _watch_comfy(self, process: subprocess.Popen) -> None:
        """Waits for the launched ComfyUI to answer, then checks it has the nodes the workflow needs."""
        while not self._stopping.is_set():
            code = process.poll()
            if code is not None:
                self._error = f"ComfyUI stopped while starting (exit code {code}). Check its log, then restart the app."
                return
            if comfy_client.is_ready():
                break
            time.sleep(COMFY_POLL_SECONDS)
        else:
            return
        try:
            missing = comfy_client.missing_nodes(REQUIRED_NODES)
        except GenerationError as exc:
            self._error = str(exc)
            return
        if missing:
            self._error = f"ComfyUI lacks the node(s) {', '.join(missing)}: it needs a ComfyUI with MiniMax-H3 support (0.47.0 or newer)."
            return
        print("ComfyUI is ready.", flush=True)
        self._ready.set()

    def setup_progress(self) -> SetupProgress:
        status = self._download_status
        if status is not None:
            if status.error:
                return SetupProgress(done=True, error=f"Downloading the model failed: {status.error}. Restart the app to retry.")
            if not status.finished.is_set():
                return SetupProgress(done=False, message=status.message, fraction=status.fraction)
        if self._error:
            return SetupProgress(done=True, error=self._error)
        if self._process is None:
            return SetupProgress(done=False, message="Starting")
        if not self._ready.is_set():
            return SetupProgress(done=False, message="Starting ComfyUI")
        return SetupProgress()

    def shutdown(self) -> None:
        self._stopping.set()
        if self._process is not None:
            self._process.terminate()

    # ------------------------------------------------------------ generation

    def _check(self, params: SwapParams) -> None:
        progress = self.setup_progress()
        if progress.error:
            raise GenerationError(progress.error)
        if not progress.done:
            detail = f" ({progress.message})" if progress.message else ""
            raise GenerationError(f"The model is still being set up{detail}. Please wait a moment and try again.")
        if not params.video_path:
            raise GenerationError("Please upload a video.")
        if not params.image_path:
            raise GenerationError("Please upload a photo of the new character.")
        if not params.prompt.strip():
            raise GenerationError("Please say in the prompt who to replace in <Video 1>.")
        if params.resolution not in RESOLUTIONS:
            raise GenerationError(f"The resolution must be one of {', '.join(RESOLUTIONS)}.")
        if not 0 <= params.lora_strength <= MAX_LORA_STRENGTH:
            raise GenerationError(f"The LoRA strength must be between 0 and {MAX_LORA_STRENGTH:g}.")
        if params.seed is not None and not 0 <= params.seed <= SEED_MAX:
            raise GenerationError(f"The seed must be between 0 and {SEED_MAX}.")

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
        seed = random.randint(0, SEED_MAX) if params.seed is None else params.seed
        workflow = build_workflow(
            self._template, clip, comfy_client.upload_file(clip.path), comfy_client.upload_file(params.image_path), params, seed
        )
        ref = workflow["30"]["inputs"]
        print(
            f"[character_swap] {ref['width']}x{ref['height']} {clip.frames} frames quality={params.quality.value} "
            f"lora={params.lora_strength:g} ref_image_size={ref['ref_image_size']} sound={params.soundtrack.value} seed={seed}",
            flush=True,
        )
        prompt_id = comfy_client.submit_workflow_and_wait(workflow, uuid.uuid4().hex, SAMPLER_NODE, on_progress, cancel)
        return GenerationResult(video_path=comfy_client.fetch_output_video(prompt_id), actual_seed=seed)
