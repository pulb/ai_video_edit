# SPDX-License-Identifier: GPL-3.0-or-later
"""
Turns an uploaded clip into what the model is given (prepare_clip()): 24 fps,
the model's frame grid (MiniMax-H3's 17k + 5 by default), at most the size of
MiniMax-H3's 768p canvas, with its sound trimmed to the same length. ComfyUI's
LoadVideo does not resample the frame rate, so a 30 fps clip would otherwise
play 25% slow in the model's eyes. The prepared clip's sound is also the
"original" soundtrack of the result, so it lines up with the generated frames.
"""
from dataclasses import dataclass
from fractions import Fraction
from typing import List, Optional

import av
import numpy as np
from PIL import Image

from ai_video_edit.core.paths import new_work_file
from ai_video_edit.core.types import FPS, SWAP_GRID, FrameGrid, canvas_size

AUDIO_RATE = 48000
CRF = "12"  # visually lossless: the model sees this encode's artifacts


class MediaError(ValueError):
    """A clip the app cannot use; the message is shown to the user."""


@dataclass(frozen=True)
class PreparedClip:
    path: str
    frames: int  # at 24 fps, on the model's frame grid
    width: int
    height: int
    has_audio: bool


def _upright(frame: av.VideoFrame) -> Image.Image:
    """The frame as shown: phone clips store sideways frames and a rotation to apply (counterclockwise degrees)."""
    image = frame.to_image()
    rotation = int(getattr(frame, "rotation", 0) or 0) % 360
    return image.rotate(rotation, expand=True) if rotation else image


def _target_size(width: int, height: int) -> tuple:
    """The 768p reference canvas for this shape, or the clip's own size (to even numbers) if it is smaller."""
    cw, ch = canvas_size(width, height)
    if width * height <= cw * ch:
        return max(2, width // 2 * 2), max(2, height // 2 * 2)
    return cw, ch


def _read_frames(container: av.container.InputContainer, stream: av.video.stream.VideoStream, max_frames: int) -> List[Image.Image]:
    """
    The clip's frames resampled to 24 fps (each output frame shows the source
    frame on screen at its time), resized to the reference canvas, at most max_frames.
    """
    out: List[Image.Image] = []
    size = None
    start = None
    t = 0.0
    pending = None  # the last decoded frame, shown until a later one starts
    frame_seconds = 1 / float(stream.average_rate or FPS)
    for index, frame in enumerate(container.decode(stream)):
        t = frame.time if frame.time is not None else index * frame_seconds
        start = t if start is None else start
        t -= start
        image = _upright(frame)
        size = size or _target_size(*image.size)
        # Every output slot that starts before this frame shows the frame before it.
        while pending is not None and len(out) / FPS < t - 1e-6 and len(out) < max_frames:
            out.append(pending)
        if len(out) >= max_frames:
            return out
        pending = image.resize(size, Image.Resampling.LANCZOS) if image.size != size else image
    # The last frame fills the slots that start while it is on screen.
    end = t + frame_seconds
    while pending is not None and len(out) < max_frames and len(out) / FPS < end - 1e-6:
        out.append(pending)
    return out


def _read_audio(container: av.container.InputContainer, stream: av.audio.stream.AudioStream, seconds: float) -> Optional[np.ndarray]:
    """The first `seconds` of the sound as float32 stereo at 48 kHz, shape (2, samples); None if there is none."""
    resampler = av.AudioResampler(format="fltp", layout="stereo", rate=AUDIO_RATE)
    chunks = []
    wanted = int(round(seconds * AUDIO_RATE))
    have = 0
    for frame in container.decode(stream):
        for out in resampler.resample(frame):
            chunk = out.to_ndarray()
            chunks.append(chunk)
            have += chunk.shape[1]
        if have >= wanted:
            break
    for out in resampler.resample(None):
        chunks.append(out.to_ndarray())
    if not chunks:
        return None
    samples = np.concatenate(chunks, axis=1)[:, :wanted]
    if samples.shape[1] < wanted:  # a soundtrack that ends early is padded with silence
        samples = np.pad(samples, ((0, 0), (0, wanted - samples.shape[1])))
    return samples.astype(np.float32)


def _write(path: str, frames: List[Image.Image], audio: Optional[np.ndarray]) -> None:
    with av.open(path, "w") as out:
        video = out.add_stream("libx264", rate=FPS, options={"crf": CRF, "preset": "fast"})
        video.width, video.height = frames[0].size
        video.pix_fmt = "yuv420p"
        sound = None
        if audio is not None:
            sound = out.add_stream("aac", rate=AUDIO_RATE, layout="stereo")
        for image in frames:
            for packet in video.encode(av.VideoFrame.from_image(image.convert("RGB"))):
                out.mux(packet)
        for packet in video.encode():
            out.mux(packet)
        if sound is not None:
            step = 1024
            for offset in range(0, audio.shape[1], step):
                chunk = np.ascontiguousarray(audio[:, offset:offset + step])
                frame = av.AudioFrame.from_ndarray(chunk, format="fltp", layout="stereo")
                frame.sample_rate = AUDIO_RATE
                frame.pts = offset
                frame.time_base = Fraction(1, AUDIO_RATE)
                for packet in sound.encode(frame):
                    out.mux(packet)
            for packet in sound.encode():
                out.mux(packet)


def prepare_clip(source_path: str, grid: FrameGrid = SWAP_GRID) -> PreparedClip:
    """
    Writes the clip the model is given (see the module's docstring) as a new
    MP4 in WORK_DIR. Clips longer than the model's maximum are cut to their
    start. Raises MediaError for a file that is not a video or is too short.
    """
    try:
        container = av.open(source_path)
    except av.FFmpegError as exc:
        raise MediaError(f"The video could not be read ({exc}).") from exc
    with container:
        if not container.streams.video:
            raise MediaError("The file has no video track.")
        try:
            frames = _read_frames(container, container.streams.video[0], grid.max_frames)
        except av.FFmpegError as exc:
            raise MediaError(f"The video could not be decoded ({exc}).") from exc
    if len(frames) <= 1:
        raise MediaError("The file is not a video.")
    count = grid.snap(len(frames))
    if count is None:
        raise MediaError(f"The video is {len(frames) / FPS:.1f} s long; it must be at least {grid.min_frames / FPS:.1f} s.")
    frames = frames[:count]

    audio = None
    with av.open(source_path) as container:
        if container.streams.audio:
            try:
                audio = _read_audio(container, container.streams.audio[0], count / FPS)
            except av.FFmpegError as exc:
                print(f"[clip] The soundtrack could not be decoded ({exc}); it is left out.", flush=True)

    path = str(new_work_file("clip", ".mp4"))
    _write(path, frames, audio)
    width, height = frames[0].size
    print(f"[clip] {count} frames at {FPS} fps, {width}x{height}, sound: {'yes' if audio is not None else 'no'}", flush=True)
    return PreparedClip(path, count, width, height, audio is not None)
