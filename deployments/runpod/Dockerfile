# SPDX-License-Identifier: GPL-3.0-or-later
# AI Video Edit for a RunPod GPU Pod: ComfyUI, PyTorch and the app. The image holds
# no model weights: at start the app downloads the missing files of the model
# MODEL_WORKFLOW chooses (character swap, the default, about 42 GB; image to
# video about 37 GB, 25 GB with Rapid AIO, 23 GB with Rapid AIO Mega, 69 GB with diffusers) into /home/user/app/models, which should be the Pod's
# volume, then starts ComfyUI.
#
# The app is installed from GitHub, so the build context can stay empty:
#     docker build -t ai-video-edit deployments/runpod
#
# Base image: plain Python (Debian slim), no bundled CUDA/PyTorch. PyTorch is
# installed below with pip, which pulls its own CUDA runtime libraries from
# the cu130 wheel index; nothing here compiles CUDA code. ComfyUI runs the
# int8 weights' fast kernels only with a CUDA 13 build of PyTorch, which needs
# an NVIDIA driver for CUDA 13.0 or newer on the host.
FROM python:3.11-slim

# git: ComfyUI and the app are installed from their repositories, and
# setuptools-scm reads the app's version from it. Nothing needs system
# graphics libraries: OpenCV is not installed, and ComfyUI's GLSL node brings its own.
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PIP_USER=1 \
    PYTHONUNBUFFERED=1 \
    MKL_THREADING_LAYER=GNU
WORKDIR $HOME/app

# Uploads and results live in RAM under /dev/shm, never on disk. This is the
# soft cap the app enforces by deleting the oldest files first. It cannot
# exceed 90% of the container's /dev/shm, and the app warns at startup if it
# had to lower it.
ENV AI_VIDEO_EDIT_WORK_MAX_SIZE=4g

# RunPod's HTTP proxy is public and has no login of its own, so the app
# refuses to start unless APP_PASSWORD is set.
ENV REQUIRE_PASSWORD=1

# PyTorch (CUDA 13.0 wheels) and torchvision, which ComfyUI requires; not
# torchaudio, which ComfyUI does not use. Before ComfyUI, so that bumping COMFYUI_REF
# leaves these gigabytes as they are. The CUDA libraries come in several
# layers rather than one, so a pull downloads and unpacks them in parallel:
# pip first reports what PyTorch installs (a dry run), the steps below install
# those files group by group, and the last one installs the rest and PyTorch.
ARG TORCH_VERSION=2.11.0
ARG TORCHVISION_VERSION=0.26.0
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu130
RUN pip install --dry-run --ignore-installed --quiet --report /tmp/torch.json \
        torch==${TORCH_VERSION} torchvision==${TORCHVISION_VERSION} \
        --index-url ${TORCH_INDEX} && \
    python -c 'import json, re; \
groups = [("cudnn", "nvidia-cudnn"), ("cublas", "nvidia-cublas"), ("cusparse", "nvidia-cusparse"), \
          ("solvers", "nvidia-(cufft|curand|cusolver|nccl|nvshmem)"), ("cuda", "nvidia-|triton")]; \
items = json.load(open("/tmp/torch.json"))["install"]; \
group = lambda name: next((g for g, pattern in groups if re.match(pattern, name.lower().replace("_", "-"))), "rest"); \
[open(f"/tmp/torch-{g}.txt", "w").write("".join(i["download_info"]["url"] + "\n" for i in items if group(i["metadata"]["name"]) == g)) \
 for g in [*dict(groups), "rest"]]'
RUN if [ -s /tmp/torch-cudnn.txt ]; then pip install --no-cache-dir --no-deps -r /tmp/torch-cudnn.txt; fi
RUN if [ -s /tmp/torch-cublas.txt ]; then pip install --no-cache-dir --no-deps -r /tmp/torch-cublas.txt; fi
RUN if [ -s /tmp/torch-cusparse.txt ]; then pip install --no-cache-dir --no-deps -r /tmp/torch-cusparse.txt; fi
RUN if [ -s /tmp/torch-solvers.txt ]; then pip install --no-cache-dir --no-deps -r /tmp/torch-solvers.txt; fi
RUN if [ -s /tmp/torch-cuda.txt ]; then pip install --no-cache-dir --no-deps -r /tmp/torch-cuda.txt; fi
RUN if [ -s /tmp/torch-rest.txt ]; then pip install --no-cache-dir --no-deps -r /tmp/torch-rest.txt; fi && \
    pip install --no-cache-dir torch==${TORCH_VERSION} torchvision==${TORCHVISION_VERSION} \
        --index-url ${TORCH_INDEX}

# ComfyUI, pinned to 0.47.0, which has the MiniMax-H3 nodes the workflow
# uses; a later ComfyUI change must not silently break it. Bump it
# deliberately and re-test.
ARG COMFYUI_REF=4ff9e8438fef74e5953a852e9ce22b738f0c837a
#
# Its requirements without the workflow templates and the node docs (about
# 700 MB), which only its own editor shows; the app uses ComfyUI's API, and
# the editor's port is not exposed. ComfyUI then logs an error banner at start
# saying comfyui-workflow-templates is not installed, which is expected.
RUN git clone https://github.com/Comfy-Org/ComfyUI.git . && \
    git checkout ${COMFYUI_REF} && \
    grep -vE '^comfyui-(workflow-templates|embedded-docs)' requirements.txt > /tmp/comfy-requirements.txt && \
    pip install --no-cache-dir -r /tmp/comfy-requirements.txt

# Install the app from GitHub: the branch, tag or commit APP_REF of APP_REPO
# (the CI build passes its repository and the commit it was started for). To
# try a change, push it to a branch and build with --build-arg APP_REF=<branch>.
# The repository must be public. The app is started from the ComfyUI root,
# which it relies on (main.py, and models/, the Pod's volume).
ARG APP_REPO=pulb/ai_video_edit
ARG APP_REF=main
RUN pip install --no-cache-dir \
    "ai-video-edit @ git+https://github.com/${APP_REPO}@${APP_REF}"

EXPOSE 7860

# APP_PASSWORD (and HF_TOKEN, if wanted) are read from the environment (Pod
# secrets). COMFY_EXTRA_ARGS is deliberately not set: unset, the app chooses
# ComfyUI's memory arguments from the GPU's memory.
CMD ["ai-video-edit"]
