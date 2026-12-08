"""Media I/O utilities for Vidu-S3 MLX (PyAV + Pillow + NumPy, no CUDA)."""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

import av
import mlx.core as mx
import numpy as np
from PIL import Image, ImageOps

RESOLUTION_PRESETS: dict[str, int] = {
    "384": 384,
    "512": 512,
    "768": 768,
    "360p": 480,
    "480p": 640,
    "540p": 720,
    "720p": 960,
    "1080p": 1440,
}


def editing_resolution(preset: str, width: int, height: int) -> tuple[int, int]:
    side = RESOLUTION_PRESETS[preset]
    scale = math.sqrt(side * side / (width * height))
    return max(1, int(height * scale / 16)) * 16, max(1, int(width * scale / 16)) * 16


def load_image(
    image: str | Path | Image.Image,
    height: int,
    width: int,
    *,
    resample: Image.Resampling = Image.Resampling.BICUBIC,
) -> mx.array:
    """Load an image as [1, 3, 1, H, W] float32 in [-1, 1]."""
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    rgb = image.convert("RGB").resize((width, height), resample)
    arr = np.asarray(rgb, dtype=np.float32) / 127.5 - 1.0
    # [H, W, 3] -> [1, 3, 1, H, W]
    return mx.array(arr.transpose(2, 0, 1)[None, :, None, :, :])


def load_editing_reference(path: str | Path, preset: str) -> mx.array:
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source)
        if image.mode == "RGBA":
            bg = Image.new("RGB", image.size, "white")
            bg.paste(image, mask=image.getchannel("A"))
            image = bg
        height, width = editing_resolution(preset, image.width, image.height)
        return load_image(image, height, width, resample=Image.Resampling.BILINEAR)


def load_editing_video(
    video_path: str | Path,
    preset: str = "512",
    duration: float | None = None,
    fps: int = 24,
) -> tuple[mx.array, int, int, int]:
    """Decode video at 24 fps, resize, normalize to [-1, 1], pad to 1 + 4K (>= 9).

    Returns (pixels [1, 3, inference_frames, H, W], height, width, expected_frames).
    """
    frame_limit = None
    if duration is not None:
        expected = round(duration * fps)
        if expected <= 0 or expected % (fps // 2):
            raise ValueError("duration must be a positive multiple of 0.5 s")
        frame_limit = expected + 1

    decoded_frames: list[np.ndarray] = []
    height = width = 0
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        src_fps = float(stream.average_rate or fps)
        step = src_fps / float(fps)
        next_target = 0.0
        for idx, frame in enumerate(container.decode(stream)):
            if idx + 1e-6 < next_target:
                continue
            while idx + 1e-6 >= next_target:
                img = frame.to_image().convert("RGB")
                if height == 0:
                    height, width = editing_resolution(preset, img.width, img.height)
                img = img.resize((width, height), Image.Resampling.BILINEAR)
                arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
                decoded_frames.append(arr.transpose(2, 0, 1))
                next_target += step
                if frame_limit is not None and len(decoded_frames) >= frame_limit:
                    break
            if frame_limit is not None and len(decoded_frames) >= frame_limit:
                break

    if not decoded_frames:
        raise ValueError(f"No video frames decoded from {video_path}")

    expected_frames = len(decoded_frames)
    inference_frames = max(9, expected_frames)
    inference_frames += (1 - inference_frames) % 4
    while len(decoded_frames) < inference_frames:
        decoded_frames.append(decoded_frames[-1])

    stacked = np.stack(decoded_frames, axis=1)[None, ...]  # [1, 3, T, H, W]
    return mx.array(stacked, dtype=mx.float32), height, width, expected_frames


def frames_from_video(video: mx.array) -> np.ndarray:
    """Convert [T, 3, H, W] or [1, 3, T, H, W] in [-1, 1] -> uint8 [T, H, W, 3]."""
    if video.ndim == 5:
        v = np.asarray(video[0].astype(mx.float32))  # [3, T, H, W]
        v = np.transpose(v, (1, 2, 3, 0))
    else:
        v = np.asarray(video.astype(mx.float32))  # [T, 3, H, W]
        v = np.transpose(v, (0, 2, 3, 1))
    v = np.clip(v, -1.0, 1.0)
    return np.rint((v + 1.0) * 127.5).clip(0, 255).astype(np.uint8)


def _has_audio_stream(video_path: str | Path) -> bool:
    try:
        with av.open(str(video_path)) as container:
            return bool(container.streams.audio)
    except Exception:
        return False


def _encode_pyav_mp4(frames: np.ndarray, target_path: Path, fps: int) -> None:
    _, height, width, _ = frames.shape
    with av.open(str(target_path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18"}
        for frame_arr in frames:
            av_frame = av.VideoFrame.from_ndarray(frame_arr, format="rgb24")
            for pkt in stream.encode(av_frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def save_video(
    frames: np.ndarray,
    output_path: str | Path,
    fps: int = 24,
    source_audio_path: str | Path | None = None,
) -> Path:
    """Encode uint8 [T, H, W, 3] frames to H.264 MP4 via PyAV, preserving source audio if present."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg")
    if (
        source_audio_path is not None
        and ffmpeg_bin is not None
        and _has_audio_stream(source_audio_path)
    ):
        tmp_video = output_path.with_suffix(".video_tmp.mp4")
        _encode_pyav_mp4(frames, tmp_video, fps)
        duration_s = len(frames) / float(fps)
        try:
            subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(tmp_video),
                    "-i",
                    str(source_audio_path),
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-t",
                    f"{duration_s:.6f}",
                    "-shortest",
                    "-movflags",
                    "+faststart",
                    str(output_path),
                ],
                check=True,
            )
        except Exception:
            if tmp_video.exists():
                tmp_video.replace(output_path)
        finally:
            if tmp_video.exists():
                tmp_video.unlink()
        return output_path

    _encode_pyav_mp4(frames, output_path, fps)
    return output_path
