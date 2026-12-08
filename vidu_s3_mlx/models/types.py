"""Shared request and output dataclasses for Vidu-S3 MLX models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import mlx.core as mx

Mode = Literal["prefill", "decode"]


@dataclass
class ViduS3AvatarBackboneRequest:
    prompt: mx.array | None = None
    prompt_mask: mx.array | None = None
    audio_ref: mx.array | None = None
    speech_cond: mx.array | None = None
    resolution: tuple[int, int] = (720, 1280)
    duration: float = 0.0
    seed: int = 0
    cond_video_latent: mx.array | None = None
    references: tuple[mx.array, ...] = ()
    mode: Mode = "decode"
    cache_references: bool = False


@dataclass
class ViduS3EditingBackboneRequest:
    source_latent: mx.array
    prompt: mx.array | None = None
    prompt_mask: mx.array | None = None
    reference_latents: tuple[mx.array, ...] = ()
    seed: int = 0
    video_latent_size: tuple[int, int] | None = None
    mode: Mode = "decode"


@dataclass
class ViduS3BackboneOutput:
    video_latent: mx.array
    audio_latent: mx.array | None = None


@dataclass
class ViduS3AvatarRefinerRequest:
    video_latent: mx.array
    audio_ref: mx.array | None = None
    reference_latent: mx.array | None = None
    latent_start: int = 0
    seed: int = 0


@dataclass
class ViduS3EditingRefinerRequest:
    video_latent: mx.array
    reference_latent: mx.array | None = None
    latent_start: int = 0
    seed: int = 0


@dataclass
class ViduS3RefinerOutput:
    video_latent: mx.array
