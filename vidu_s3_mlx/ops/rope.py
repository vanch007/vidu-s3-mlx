"""MLX RoPE tables and split-half rotations for video, audio, and segment IDs.

Matches upstream `engine/transformer/triton_ops/rope.py` verbatim.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

import mlx.core as mx


class RotaryPhases(NamedTuple):
    cos: mx.array
    sin: mx.array
    widths: tuple[int, ...]


def _compute_frequencies(local_pair: mx.array, inverse_width: mx.array | float, mode: str) -> mx.array:
    index = local_pair.astype(mx.float32)
    if mode == "exp2":
        return mx.power(2.0, (-16.0 * index) * inverse_width)
    if mode == "pow":
        exponent = (2.0 * index) * inverse_width
        return 1.0 / mx.power(256.0, exponent)
    if mode == "exp":
        exponent = (-2.0 * index) * inverse_width
        return mx.exp(exponent * math.log(256.0))
    raise ValueError(f"Unsupported RoPE mode: {mode!r}")


def video_rotary(
    grids: Sequence[tuple[int, int, int]],
    start: int,
    head_dim: int,
    *,
    mode: str,
    pinned: bool = False,
) -> RotaryPhases:
    """Build all T/H/W tables in frame/row/column raster order."""
    if head_dim <= 0 or head_dim % 16:
        raise ValueError("Video RoPE requires a positive head dimension divisible by 16")
    grids = tuple(tuple(int(v) for v in g) for g in grids)
    widths = (head_dim // 4, 3 * head_dim // 8, 3 * head_dim // 8)
    half_width = head_dim // 2
    tokens = sum(f * h * w for f, h, w in grids)
    if tokens == 0:
        empty = mx.zeros((0, half_width), dtype=mx.float32)
        return RotaryPhases(empty, empty, widths)

    t_parts: list[mx.array] = []
    y_parts: list[mx.array] = []
    x_parts: list[mx.array] = []
    frame_start = int(start)
    for frames, height, width in grids:
        n = frames * height * width
        if n == 0:
            frame_start += frames
            continue
        local = mx.arange(n, dtype=mx.int32)
        if pinned:
            t_grid = mx.zeros((n,), dtype=mx.int32)
        else:
            t_grid = local // (height * width) + frame_start
        y_grid = (local // width) % height
        x_grid = local % width
        t_parts.append(t_grid)
        y_parts.append(y_grid)
        x_parts.append(x_grid)
        frame_start += frames

    t_pos = mx.concatenate(t_parts, axis=0) if len(t_parts) > 1 else t_parts[0]
    y_pos = mx.concatenate(y_parts, axis=0) if len(y_parts) > 1 else y_parts[0]
    x_pos = mx.concatenate(x_parts, axis=0) if len(x_parts) > 1 else x_parts[0]

    w0, w1, w2 = widths
    h0, h1 = w0 // 2, w1 // 2
    pair = mx.arange(half_width, dtype=mx.int32)
    first = pair < h0
    second = pair < (h0 + h1)
    local_pair = mx.where(first, pair, mx.where(second, pair - h0, pair - (h0 + h1)))
    inverse_width = mx.where(first, 1.0 / w0, mx.where(second, 1.0 / w1, 1.0 / w2)).astype(mx.float32)

    freq = _compute_frequencies(local_pair, inverse_width, mode)
    position = mx.where(
        first[None, :],
        t_pos[:, None],
        mx.where(second[None, :], y_pos[:, None], x_pos[:, None]),
    ).astype(mx.float32)
    angle = position * freq[None, :]
    return RotaryPhases(mx.cos(angle), mx.sin(angle), widths)


def temporal_rotary(
    start: int,
    length: int,
    dim: int,
    *,
    mode: str,
    interpolation: float = 1.0,
    dtype: mx.Dtype = mx.float32,
) -> RotaryPhases:
    """Build an audio interval or a one-row full-head segment table."""
    if dim <= 0 or dim % 2:
        raise ValueError("Temporal RoPE requires a positive even width")
    half_width = dim // 2
    if length == 0:
        empty = mx.zeros((0, half_width), dtype=dtype)
        return RotaryPhases(empty, empty, (dim,))

    position = (mx.arange(length, dtype=mx.float32) + float(start)) * (1.0 / float(interpolation))
    local_pair = mx.arange(half_width, dtype=mx.float32)
    freq = _compute_frequencies(local_pair, 1.0 / float(dim), mode)
    angle = position[:, None] * freq[None, :]
    cos = mx.cos(angle).astype(dtype)
    sin = mx.sin(angle).astype(dtype)
    return RotaryPhases(cos, sin, (dim,))


def apply_rotary(
    x: mx.array,
    phases: RotaryPhases,
    *,
    low_precision: bool = False,
    output_dtype: mx.Dtype | None = None,
) -> mx.array:
    """Rotate [T, H, D] or [B, H, T, D] using split-half rotary tables."""
    if x.ndim not in (3, 4):
        raise ValueError(f"RoPE requires [T,H,D] or [B,H,T,D], got shape {x.shape}")
    tokens = x.shape[0] if x.ndim == 3 else x.shape[2]
    cosine, sine, widths = phases
    total_width = sum(widths)
    if (
        cosine.ndim != 2
        or cosine.shape != sine.shape
        or cosine.shape[0] not in (1, tokens)
        or cosine.shape[1] != total_width // 2
        or total_width > x.shape[-1]
    ):
        raise ValueError(
            f"RoPE table shape {cosine.shape} with widths {widths} incompatible with x shape {x.shape}"
        )

    in_dtype = x.dtype
    out_dtype = output_dtype or in_dtype
    if x.size == 0:
        return x.astype(out_dtype)

    if x.ndim == 3:
        c_full = cosine[:, None, :]
        s_full = sine[:, None, :]
    else:
        c_full = cosine[None, None, :, :]
        s_full = sine[None, None, :, :]

    rotated_parts: list[mx.array] = []
    ch_start = 0
    tb_start = 0
    for width in widths:
        half = width // 2
        seg = x[..., ch_start : ch_start + width]
        s1 = seg[..., :half].astype(mx.float32)
        s2 = seg[..., half:].astype(mx.float32)
        c = c_full[..., tb_start : tb_start + half].astype(mx.float32)
        s = s_full[..., tb_start : tb_start + half].astype(mx.float32)
        if low_precision and in_dtype != mx.float32:
            o1 = (s1 * c).astype(in_dtype).astype(mx.float32) + (-s2 * s).astype(in_dtype).astype(mx.float32)
            o2 = (s2 * c).astype(in_dtype).astype(mx.float32) + (s1 * s).astype(in_dtype).astype(mx.float32)
            seg_out = mx.concatenate([o1.astype(in_dtype), o2.astype(in_dtype)], axis=-1).astype(out_dtype)
        else:
            o1 = s1 * c - s2 * s
            o2 = s2 * c + s1 * s
            seg_out = mx.concatenate([o1, o2], axis=-1).astype(out_dtype)
        rotated_parts.append(seg_out)
        ch_start += width
        tb_start += half

    if total_width < x.shape[-1]:
        rotated_parts.append(x[..., total_width:].astype(out_dtype))

    return rotated_parts[0] if len(rotated_parts) == 1 else mx.concatenate(rotated_parts, axis=-1)
