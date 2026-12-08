# SPDX-License-Identifier: GPL-3.0-or-later
"""
What every model the app runs shares: a ComfyUI workflow in API format
(data/<name>/workflow.json) and the weight files it loads (data/<name>/files.json),
downloaded into ComfyUI's models/ folder at start when they are missing, then
ComfyUI itself, started in the background. A model subclasses ComfyModel and
adds generate(), which builds the workflow for one request and runs it with run_workflow().
"""
import json
import random
import shlex
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Callable, List, Optional, Sequence

from ai_video_edit.comfy import client as comfy_client
from ai_video_edit.comfy import downloads, gpu
from ai_video_edit.core.errors import GenerationError
from ai_video_edit.core.types import SEED_MAX, GenerationProgress, GenerationResult, SetupProgress

DATA_DIR = Path(__file__).resolve().parent / "data"
COMFY_POLL_SECONDS = 0.5


def load_data(name: str, kind: str) -> dict:
    """data/<name>/<kind>.json: kind is "workflow" or "files"."""
    return json.loads((DATA_DIR / name / f"{kind}.json").read_text(encoding="utf-8"))


class ComfyModel:
    name = ""  # the folder under data/, and the MODEL_WORKFLOW value that picks the model
    display_name = ""
    required_nodes: List[str] = []  # node classes the workflow needs beyond an old ComfyUI's
    nodes_hint = ""  # what a ComfyUI that lacks one of them needs, for the error

    def __init__(self) -> None:
        self._template = self._load_template()
        self._models = load_data(self.name, "files")
        self._process: Optional[subprocess.Popen] = None
        self._download_status: Optional[downloads.DownloadStatus] = None
        self._ready = threading.Event()
        self._error: Optional[str] = None
        self._stopping = threading.Event()

    # ------------------------------------------------------------ setup

    def _load_template(self) -> dict:
        return load_data(self.name, "workflow")

    def _files(self) -> List[dict]:
        return self._models["files"]

    def pending_downloads(self) -> List[dict]:
        """The weight files not yet in ComfyUI's models/ folder (paths relative to the ComfyUI root)."""
        return [
            {"url": f["url"], "dest": Path(f["folder"]) / f["name"], "sha256": f.get("sha256"), "size": f.get("size"),
             "rename_keys": f.get("rename_keys")}
            for f in self._files() if not (Path(f["folder"]) / f["name"]).is_file()
        ]

    def download_size(self) -> int:
        return sum(item.get("size") or 0 for item in self.pending_downloads())

    def start(self) -> None:
        """Downloads the missing weight files in the background, then launches ComfyUI."""
        pending = self.pending_downloads()
        if not pending:
            self._launch()
            return
        status = self._download_status = downloads.DownloadStatus()
        threading.Thread(
            target=downloads.run_downloads, args=(pending, status, self._stopping, self._launch),
            name="model-downloads", daemon=True,
        ).start()

    def _launch(self) -> None:
        """Runs once the weight files are there: starts what generates (here ComfyUI)."""
        self._launch_comfy()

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
            missing = comfy_client.missing_nodes(self.required_nodes)
        except GenerationError as exc:
            self._error = str(exc)
            return
        if missing:
            self._error = f"ComfyUI lacks the node(s) {', '.join(missing)}: {self.nodes_hint}"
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
        message = self._start_message()
        if message:
            return SetupProgress(done=False, message=message)
        return SetupProgress()

    def _start_message(self) -> Optional[str]:
        """What the start after the downloads is doing, None once it is done."""
        if self._process is None:
            return "Starting"
        if not self._ready.is_set():
            return "Starting ComfyUI"
        return None

    def shutdown(self) -> None:
        self._stopping.set()
        if self._process is not None:
            self._process.terminate()

    # ------------------------------------------------------------ generation

    def _check_ready(self, seed: Optional[int]) -> None:
        """Raises GenerationError while the setup is not done, or for a seed out of range."""
        progress = self.setup_progress()
        if progress.error:
            raise GenerationError(progress.error)
        if not progress.done:
            detail = f" ({progress.message})" if progress.message else ""
            raise GenerationError(f"The model is still being set up{detail}. Please wait a moment and try again.")
        if seed is not None and not 0 <= seed <= SEED_MAX:
            raise GenerationError(f"The seed must be between 0 and {SEED_MAX}.")

    @staticmethod
    def _seed(seed: Optional[int]) -> int:
        return random.randint(0, SEED_MAX) if seed is None else seed

    @staticmethod
    def run_workflow(
        workflow: dict,
        seed: int,
        sampler_nodes: Sequence[str],
        total_steps: int,
        on_progress: Optional[Callable[[GenerationProgress], None]],
        cancel: Optional[threading.Event],
    ) -> GenerationResult:
        """Runs the workflow in ComfyUI and fetches the video it saved."""
        prompt_id = comfy_client.submit_workflow_and_wait(
            workflow, uuid.uuid4().hex, sampler_nodes, on_progress, cancel, total_steps=total_steps
        )
        return GenerationResult(video_path=comfy_client.fetch_output_video(prompt_id), actual_seed=seed)
