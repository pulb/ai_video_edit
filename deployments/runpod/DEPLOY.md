# RunPod

AI Video Edit runs in a RunPod GPU Pod from the image built from
`deployments/runpod/Dockerfile`.

## The image

`.github/workflows/docker.yml` (*Build Docker image*) runs the tests, then
builds the image and pushes it to `ghcr.io/<owner>/<repo>`, on pushes to `main`
that touch the app, its tests, the Dockerfile or the workflows, and on `v*`
tags. The image installs the app from GitHub at the commit being built, so the
repository must be public. Make the GHCR package public too (GitHub: the
package's settings → Change visibility), or give the Pod registry credentials.

Every build is tagged `sha-<short commit>`, builds of `main` also `latest`, and
tag builds the tag. To try a branch, run the workflow on it (GitHub: Actions →
Build Docker image → Run workflow) and use the `sha-` tag it pushes.

The model runs in ComfyUI inside the Pod (`wan22_diffusers` with diffusers, in the app's process); `MODEL_WORKFLOW` chooses which
(see *Settings*). The image holds no weights: at start the app downloads the
model's missing files (about 42 GB for `character_swap`, 37 GB for
`wan22_i2v`, 25 GB for `wan22_rapid`, 23 GB for `wan22_mega`, 69 GB for `wan22_diffusers`, listed in `src/ai_video_edit/data/<name>/files.json`) from
Hugging Face, checks their SHA-256 and then starts ComfyUI (or loads the diffusers pipeline). The page's header shows the download and start-up
progress; *Generate* is enabled once ComfyUI is ready.

## Pod setup

1. Create a Pod from the image, exposing HTTP port `7860`. Choose a GPU with
   at least 48 GB of VRAM (80 GB lets the app keep every weight on the GPU)
   and filter the Pod's hosts by CUDA version 13.0 or newer: the image's
   PyTorch is a CUDA 13 build, which ComfyUI needs for MiniMax-H3's int8
   weights' fast kernels. Give the container at least 64 GB of RAM.
2. Set the Pod's volume mount path to `/home/user/app/models`
   (`--volume-mount-path` with `runpodctl`) with at least 50 GB (75 GB for
   `wan22_diffusers`, 200 GB to switch between all five models), so the
   weights are downloaded once. RunPod mounts the volume at `/workspace` by
   default, which leaves the weights on the container disk, and that is wiped
   whenever the Pod stops or restarts. The Pod's own volume disk keeps them
   until the Pod is terminated. A network volume keeps them after that too, but
   it can only be attached when the Pod is created.
3. Set these Pod environment variables (as secrets):

   | Variable | |
   |---|---|
   | `APP_PASSWORD` | Required. The password of the login page. RunPod's HTTP proxy is public and has no login of its own, so the app does not start without it. |
   | `HF_TOKEN` | Optional. A Hugging Face token, sent to Hugging Face only. The repositories are not gated; a token only raises the download rate limits. |
   | `MODEL_WORKFLOW` | Optional. `wan22_i2v` for image to video, `wan22_rapid` or `wan22_mega` for image to video with Phr00t's Rapid AIO or Rapid AIO Mega, `wan22_diffusers` for image to video with WAMU v2 in diffusers; the default is `character_swap`. Not a secret. |

4. Open the Pod's port 7860 and log in.

MiniMax-H3's weights are under the
[MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE);
read it before deploying. Wan 2.2's are Apache-2.0, RIFE's MIT.

## Generation time and memory

Character swap runs the text encoder, then the sampler (8 steps with
*Turbo*, 20 with *Full*), then the video and audio decoders. Its time grows
with the clip's length and the resolution; 3 to 5 seconds at 768p is the
LoRA's tested range.

Image to video runs the text encoder, then the high-noise and the low-noise
model one after the other (2 + 2 steps with *Turbo*; 2 + 2 + 4 with
*Balanced*, whose first 2 steps run the high-noise model without the LoRA;
10 + 10 with *Full*). Steps with guidance (*Full*'s, *Balanced*'s first 2)
take about twice as long as the others. Then come the video decoder and the
frame interpolation. Its time grows with the
duration and the resolution: 720p has 2.3 times the pixels of 480p and takes
considerably longer.

The progress overlay shows the sampling steps.

Unless `COMFY_EXTRA_ARGS` is set, the app starts ComfyUI with
`--highvram --disable-dynamic-vram` when the GPU's free memory holds the
weights plus some headroom (20 GB for character swap, 16 GB for the image to
video models), and with ComfyUI's defaults (moving weights between RAM and GPU as
needed) otherwise. The choice is in the log.

`wan22_diffusers` keeps its quantized weights on the GPU (about 35 GB), so it
needs a 48 GB GPU; on Ada (L40S, RTX 6000 Ada) or newer the experts run in fp8,
on older GPUs (A40, A6000, A100) in int8 weights, which is slower.

## Settings

| Variable | Default | |
|---|---|---|
| `MODEL_WORKFLOW` | `character_swap` | The model: `character_swap` (swap a character in a video), `wan22_i2v` (image to video), `wan22_rapid` (image to video with Phr00t's Rapid AIO), `wan22_mega` (image to video with Phr00t's Rapid AIO Mega) or `wan22_diffusers` (image to video with WAMU v2 in diffusers). |
| `APP_STORAGE_SECRET` | derived from `APP_PASSWORD` | Signs the login cookie. Set it to a random value to log everyone out on restart. |
| `AI_VIDEO_EDIT_WORK_MAX_SIZE` | `4g` | Cap of the working folder (uploads, prepared clips, results, ComfyUI's input and output), in RAM under `/dev/shm`. The oldest files are deleted first. It cannot exceed 90% of `/dev/shm`; the app warns at start if it had to lower it (`df -h /dev/shm` in the Pod shows its size). |
| `AI_VIDEO_EDIT_WORK_DIR` | `/dev/shm/ai_video_edit` | The working folder. |
| `COMFY_GENERATION_TIMEOUT` | `1200` | Seconds a generation may go without any progress report before it is abandoned (loading the weights reports none). |
| `COMFY_GENERATION_MAX_TIME` | `3600` | Seconds a generation may take in all, waiting in the queue included. |
| `COMFY_EXTRA_ARGS` | (chosen by the app) | Extra command line arguments for ComfyUI, e.g. `--lowvram`. If set, even to an empty value, they are used as they are. |
| `DOWNLOAD_CONNECTIONS` | `16` | Parts of a file downloaded at once (at most 32). |
| `CUDA_VISIBLE_DEVICES` | (all) | The GPUs ComfyUI may use; it uses the first. |

## When the app cannot start

The page says which part failed (a missing `APP_PASSWORD`, an invalid
setting or `MODEL_WORKFLOW`, ComfyUI missing); the details are in the Pod's logs. A failed
download or a ComfyUI that does not start is shown in the page's header.

ComfyUI's start in the log has an error banner saying that
`comfyui-workflow-templates` is not installed. That is expected and harmless:
the image leaves out the templates and node docs of ComfyUI's own editor,
which the app does not use.

## Updating

Change the Pod's image to the new tag, e.g.
`runpodctl pod update <pod-id> --image ghcr.io/<owner>/<repo>:latest`. The Pod
restarts on it; weights on its volume are kept.
