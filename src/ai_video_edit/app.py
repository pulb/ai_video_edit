# SPDX-License-Identifier: GPL-3.0-or-later
"""
Entry point: builds the model and hands it to the web UI.

    ai-video-edit [--workflow NAME]
    ai-video-edit --list-workflows
    ai-video-edit --version

Started from the root of a ComfyUI checkout. --workflow falls back to
MODEL_WORKFLOW, which is how the container image is configured: the model to
run (models.py; default character_swap). Also configured from the environment:
APP_PASSWORD (a password login for the UI), REQUIRE_PASSWORD (refuse to start
without APP_PASSWORD), HF_TOKEN (optional, for the downloads) and the settings
in deployments/runpod/DEPLOY.md. The model's weights are downloaded in the
background when missing. If the app cannot start, the reason goes to the log
and an error page saying which part failed is served instead (ui.run_error_page).
"""
import argparse
import os
import shlex
import sys
import traceback
from pathlib import Path
from typing import List, NoReturn, Optional

from ai_video_edit import ui
from ai_video_edit.comfy import client, downloads, gpu
from ai_video_edit.comfy_model import ComfyModel
from ai_video_edit.core import paths
from ai_video_edit.core.errors import StartupError
from ai_video_edit.models import DEFAULT_MODEL, MODELS, get_model
from ai_video_edit.version import VERSION


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="ai-video-edit", description="Edit and generate videos with a web UI.")
    parser.add_argument("--workflow", help=f"the model to run (default: MODEL_WORKFLOW, else {DEFAULT_MODEL})")
    parser.add_argument("--list-workflows", action="store_true", help="list the models and exit")
    parser.add_argument("--version", action="version", version=f"%(prog)s {VERSION}")
    return parser.parse_args(argv)


def describe_config(model: ComfyModel) -> str:
    """The settings the app starts with, one per line. Secrets are only reported as set or not set."""
    def flag(name: str) -> str:
        return "set" if os.environ.get(name) else "(not set)"

    pending = model.pending_downloads()
    rows = [
        ("version", VERSION),
        ("workflow", model.name),
        ("model", model.display_name),
        ("downloads", f"{len(pending)} file(s), {model.download_size() / 1e9:.1f} GB" if pending else "none, all files present"),
        ("work directory", f"{paths.WORK_DIR} (cap {paths.format_size(paths.WORK_MAX_BYTES)})"),
        ("ComfyUI directory", Path.cwd()),
        ("generation timeout", f"{client.STALL_TIMEOUT_SECONDS} s without progress, {client.MAX_GENERATION_SECONDS} s in all"),
        ("download connections", downloads.connections()),
        ("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "(not set)")),
        ("CUDA_DEVICE_ORDER", gpu.device_order()),
        ("password login", "on" if os.environ.get("APP_PASSWORD") else "off"),
        ("HF_TOKEN", flag("HF_TOKEN")),
    ]
    return "Configuration:\n" + "\n".join(f"  {name + ':':<22}{value}" for name, value in rows)


def start_model(workflow: Optional[str] = None) -> ComfyModel:
    """Builds and starts the model (workflow, else MODEL_WORKFLOW, else the default); raises StartupError."""
    try:
        client.read_settings()
        paths.read_settings()
        downloads.connections()
        shlex.split(os.environ.get("COMFY_EXTRA_ARGS", ""))  # unparsable: fails here, not in the background
    except ValueError as exc:
        raise StartupError("Configuration", str(exc)) from exc

    if os.environ.get("REQUIRE_PASSWORD") and not os.environ.get("APP_PASSWORD"):
        raise StartupError(
            "Password",
            "REQUIRE_PASSWORD is set but APP_PASSWORD is empty: set APP_PASSWORD to start the app.",
            "This deployment requires a password, but `APP_PASSWORD` is not set.",
        )
    if not Path("main.py").is_file():
        raise StartupError(
            "ComfyUI",
            f"No ComfyUI in {Path.cwd()}: start the app from the root of a ComfyUI checkout.",
            "ComfyUI was not found where the app was started.",
        )

    try:
        model = get_model(workflow or os.environ.get("MODEL_WORKFLOW") or DEFAULT_MODEL)
    except ValueError as exc:
        raise StartupError("Workflow", str(exc), "`MODEL_WORKFLOW` names no model this app has.") from exc
    print(describe_config(model), flush=True)
    try:
        model.start()
    except OSError as exc:
        raise StartupError("Model setup", str(exc)) from exc
    return model


def fail(error: StartupError) -> NoReturn:
    """Logs why the app could not start and serves the error page until the app is stopped."""
    print(f"error: {error}", file=sys.stderr, flush=True)
    print("The app could not start; serving an error page instead.", file=sys.stderr, flush=True)
    ui.run_error_page(error.area, error.detail)
    raise SystemExit(1)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    if args.list_workflows:
        print("\n".join(f"{name}: {MODELS[name].display_name}" for name in sorted(MODELS)))
        return
    try:
        model = start_model(args.workflow)
    except StartupError as exc:
        fail(exc)
    except Exception as exc:  # noqa: BLE001 — unexpected: the traceback goes to the log, the page only says that startup failed
        traceback.print_exc()
        fail(StartupError("Startup", f"Unexpected error: {exc}"))
    ui.run(model)
