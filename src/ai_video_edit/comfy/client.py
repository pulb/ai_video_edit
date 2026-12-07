# SPDX-License-Identifier: GPL-3.0-or-later
"""
ComfyUI wire protocol: launching the server process, uploading files,
submitting a workflow and waiting for it to finish, and fetching the saved
video.
"""
import json
import os
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import requests
import websocket

from ai_video_edit.comfy import gpu
from ai_video_edit.core.errors import GenerationCancelled, GenerationError
from ai_video_edit.core.paths import WORK_DIR
from ai_video_edit.core.types import GenerationProgress, ProgressStage

PORT = 8188
SERVER_ADDRESS = f"127.0.0.1:{PORT}"

# Seconds a single HTTP request to ComfyUI may take; uploads and the result
# download get UPLOAD_TIMEOUT_SECONDS, as videos can be large.
REQUEST_TIMEOUT_SECONDS = 60
UPLOAD_TIMEOUT_SECONDS = 600

# Safety nets for submit_workflow_and_wait's websocket loop.
# Seconds a running job may go without reporting anything (a node starting or
# a sampler step). A single node that reports nothing, such as loading the
# 21 GB diffusion model from a slow network volume, or one sampler step of a
# long clip on a small GPU, must finish within it. COMFY_GENERATION_TIMEOUT,
# applied by read_settings().
DEFAULT_STALL_TIMEOUT_SECONDS = 1200
STALL_TIMEOUT_SECONDS = DEFAULT_STALL_TIMEOUT_SECONDS
# Seconds a job may take in all, from submission, including the wait behind
# other jobs in ComfyUI's queue. COMFY_GENERATION_MAX_TIME.
DEFAULT_MAX_GENERATION_SECONDS = 3600
MAX_GENERATION_SECONDS = DEFAULT_MAX_GENERATION_SECONDS
CANCEL_POLL_SECONDS = 0.5


def _seconds(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    if not raw.isdigit() or int(raw) <= 0:
        raise ValueError(f"{name}={raw!r} is not a number of seconds.")
    return int(raw)


def read_settings() -> None:
    """Applies COMFY_GENERATION_TIMEOUT and COMFY_GENERATION_MAX_TIME; raises ValueError for an invalid value."""
    global STALL_TIMEOUT_SECONDS, MAX_GENERATION_SECONDS
    STALL_TIMEOUT_SECONDS = _seconds("COMFY_GENERATION_TIMEOUT", DEFAULT_STALL_TIMEOUT_SECONDS)
    MAX_GENERATION_SECONDS = _seconds("COMFY_GENERATION_MAX_TIME", DEFAULT_MAX_GENERATION_SECONDS)


def _unreachable(error: Exception) -> GenerationError:
    return GenerationError(
        f"Cannot reach ComfyUI ({error}). ComfyUI may still be starting or has crashed. Please wait a moment and try again."
    )


def launch_comfy_process(extra_args: List[str]) -> subprocess.Popen:
    """
    Starts the ComfyUI server (main.py in the current directory) in the
    background, with gpu.environment(). Its input/output/temp folders live
    under WORK_DIR, so everything the app handles sits in one place.
    """
    print("Starting ComfyUI server in the background...", flush=True)
    comfy_dir = WORK_DIR.resolve() / "comfy"
    args = ["--port", str(PORT), *extra_args]
    for name in ("input", "output", "temp"):
        (comfy_dir / name).mkdir(parents=True, exist_ok=True)
        args += [f"--{name}-directory", str(comfy_dir / name)]
    return subprocess.Popen([sys.executable, "-u", "main.py", *args], env=gpu.environment())


def is_ready() -> bool:
    """True once the ComfyUI server answers requests."""
    try:
        return requests.get(f"http://{SERVER_ADDRESS}/system_stats", timeout=2).ok
    except requests.exceptions.RequestException:
        return False


def missing_nodes(class_names: List[str]) -> List[str]:
    """The node classes among `class_names` that the running ComfyUI does not know."""
    try:
        return [
            name for name in class_names
            if not requests.get(f"http://{SERVER_ADDRESS}/object_info/{name}", timeout=REQUEST_TIMEOUT_SECONDS).json()
        ]
    except (requests.exceptions.RequestException, ValueError) as e:
        raise _unreachable(e)


def upload_file(filepath: str) -> str:
    """
    Uploads a file to ComfyUI's input folder, returning the server-side
    filename. ComfyUI's /upload/image takes videos too: LoadVideo reads the same folder.
    """
    try:
        with open(filepath, "rb") as f:
            res = requests.post(
                f"http://{SERVER_ADDRESS}/upload/image", files={"image": (Path(filepath).name, f)},
                timeout=UPLOAD_TIMEOUT_SECONDS,
            )
            res.raise_for_status()
            return res.json()["name"]
    except requests.exceptions.RequestException as e:
        raise _unreachable(e)


def _queue_prompt(workflow: dict, client_id: str) -> str:
    """Queues the workflow and returns its prompt_id; ComfyUI's own message if it refuses the workflow."""
    try:
        res = requests.post(
            f"http://{SERVER_ADDRESS}/prompt",
            json={"prompt": workflow, "client_id": client_id},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        body = res.json()
    except (requests.exceptions.RequestException, ValueError) as e:
        raise GenerationError(f"Error sending prompt to ComfyUI: {e}")
    if "prompt_id" not in body:
        error = body.get("error")
        message = error.get("message", error) if isinstance(error, dict) else error
        details = [
            f"node {node}: {err.get('message', '')} {err.get('details', '')}".strip()
            for node, info in (body.get("node_errors") or {}).items() for err in info.get("errors", [])
        ]
        raise GenerationError(f"ComfyUI rejected the workflow: {'; '.join([str(message or res.status_code)] + details)}")
    return body["prompt_id"]


def cancel_prompt(prompt_id: str) -> None:
    """
    Stops one prompt: removes it from ComfyUI's queue if it still waits there,
    and interrupts it if it is running (the interrupt names the prompt_id, so
    another prompt is not affected). Best effort: a ComfyUI that does not answer is ignored.
    """
    for path, body in (("queue", {"delete": [prompt_id]}), ("interrupt", {"prompt_id": prompt_id})):
        try:
            requests.post(f"http://{SERVER_ADDRESS}/{path}", json=body, timeout=REQUEST_TIMEOUT_SECONDS)
        except requests.exceptions.RequestException as e:
            print(f"[cancel] POST /{path} failed: {e}", flush=True)


def submit_workflow_and_wait(
    workflow: dict,
    client_id: str,
    sampler_nodes: Sequence[str],
    on_progress: Optional[Callable[[GenerationProgress], None]] = None,
    cancel: Optional[threading.Event] = None,
    total_steps: Optional[int] = None,
) -> str:
    """
    Submits a workflow to ComfyUI and blocks (via websocket) until this
    prompt finishes executing; returns the prompt_id. Raises GenerationError
    if submission fails, ComfyUI reports an error or an interruption, the
    running job reports nothing for STALL_TIMEOUT_SECONDS, or the whole job
    takes longer than MAX_GENERATION_SECONDS.

    on_progress, if given, is called (on this thread) whenever the progress
    changes: QUEUED while other jobs run first, LOADING once this one starts,
    SAMPLING on each step of sampler_nodes, FINISHING after the last of them.
    The samplers run one after the other, each on its share of the steps
    (as KSamplerAdvanced's start_at_step and end_at_step split them), and
    each reports only its own share: their steps are counted on from the
    earlier ones', out of total_steps if given.
    Setting cancel stops the prompt and raises GenerationCancelled.
    """
    last: Optional[GenerationProgress] = None

    def report(stage: ProgressStage, step: Optional[int] = None, total: Optional[int] = None) -> None:
        nonlocal last
        progress = GenerationProgress(stage, step, total)
        if on_progress is not None and progress != last:
            last = progress
            on_progress(progress)

    ws = websocket.WebSocket()
    # Connected before the prompt is queued, so no message of a quick job is missed.
    try:
        ws.connect(f"ws://{SERVER_ADDRESS}/ws?clientId={client_id}", timeout=REQUEST_TIMEOUT_SECONDS)
    except (websocket.WebSocketException, OSError) as e:
        ws.close()
        raise _unreachable(e)
    try:
        prompt_id = _queue_prompt(workflow, client_id)
        give_up_at = time.time() + MAX_GENERATION_SECONDS
        stall_at: Optional[float] = None  # None while the job waits in ComfyUI's queue
        shares: Dict[str, int] = {}  # each sampler's number of steps, once it reported

        while True:
            if cancel is not None and cancel.is_set():
                cancel_prompt(prompt_id)
                raise GenerationCancelled("Generation cancelled.")
            now = time.time()
            if now >= give_up_at:
                raise GenerationError(f"The generation took longer than {MAX_GENERATION_SECONDS}s and was abandoned. Check the ComfyUI log.")
            if stall_at is not None and now >= stall_at:
                raise GenerationError(f"ComfyUI reported no progress for {STALL_TIMEOUT_SECONDS}s; it may be stuck. Check the ComfyUI log.")
            wait = min(give_up_at, stall_at or give_up_at) - now
            ws.settimeout(min(wait, CANCEL_POLL_SECONDS) if cancel is not None else wait)

            try:
                out = ws.recv()
            except websocket.WebSocketTimeoutException:
                continue

            if not isinstance(out, str):
                continue  # binary frames are previews
            message = json.loads(out)
            data = message.get("data")
            if not isinstance(data, dict):
                continue
            if message.get("type") == "status" and stall_at is None:
                remaining = (data.get("status") or {}).get("exec_info", {}).get("queue_remaining")
                if isinstance(remaining, int) and remaining > 1:
                    report(ProgressStage.QUEUED)
                continue
            if data.get("prompt_id") != prompt_id:
                continue
            stall_at = time.time() + STALL_TIMEOUT_SECONDS
            msg_type = message.get("type")

            if msg_type == "execution_start":
                report(ProgressStage.LOADING)
            elif msg_type == "progress":
                node, value, share = str(data.get("node")), data.get("value"), data.get("max")
                if node in sampler_nodes and isinstance(value, int) and isinstance(share, int):
                    shares[node] = share
                    before = sum(shares.get(n, 0) for n in sampler_nodes[:sampler_nodes.index(node)])
                    report(ProgressStage.SAMPLING, before + value, total_steps or before + share)
            elif msg_type == "executing":
                node = data.get("node")
                if node is None:
                    break
                if sampler_nodes[-1] in shares and str(node) not in sampler_nodes:
                    report(ProgressStage.FINISHING)
                elif not shares:
                    report(ProgressStage.LOADING)
            elif msg_type == "execution_error":
                raise GenerationError(f"ComfyUI error: {data.get('exception_message', 'Unknown error')}".strip())
            elif msg_type == "execution_interrupted":
                raise GenerationError("The generation was interrupted in ComfyUI.")
    except (websocket.WebSocketException, OSError) as e:
        # The prompt may still have finished in ComfyUI; the history fetch afterwards has the final word.
        print(f"Websocket error: {e}", flush=True)
    finally:
        ws.close()

    return prompt_id


def saved_files(history_entry: dict) -> List[dict]:
    """The output files the prompt's nodes saved (SaveVideo lists its video under "images")."""
    outputs = history_entry.get("outputs") or {}
    return [f for node in outputs.values() for f in node.get("images", []) if f.get("type") == "output"]


def fetch_output_video(prompt_id: str) -> str:
    """
    Downloads the video a SaveVideo node saved in a finished prompt to WORK_DIR,
    returning its local path. Raises GenerationError if there is none.
    """
    try:
        history = requests.get(f"http://{SERVER_ADDRESS}/history/{prompt_id}", timeout=REQUEST_TIMEOUT_SECONDS).json()
        saved = saved_files(history[prompt_id])
        if not saved:
            raise GenerationError("ComfyUI finished but saved no video.")
        query = urllib.parse.urlencode({k: saved[0][k] for k in ("filename", "subfolder", "type")})
        suffix = Path(saved[0]["filename"]).suffix or ".mp4"
        output_path = WORK_DIR / f"output_{prompt_id}{suffix}"
        partial = output_path.with_name(output_path.name + ".part")
        with requests.get(f"http://{SERVER_ADDRESS}/view?{query}", stream=True, timeout=UPLOAD_TIMEOUT_SECONDS) as res:
            res.raise_for_status()
            with open(partial, "wb") as f:
                for chunk in res.iter_content(1024 * 1024):
                    f.write(chunk)
        partial.replace(output_path)
        return str(output_path)
    except (requests.RequestException, OSError, ValueError, LookupError) as e:
        raise GenerationError(f"Error retrieving the generated video: {e}")
