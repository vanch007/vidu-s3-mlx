"""Quantization and upstream INT8 / W4A8 weight unpacking utilities."""

from __future__ import annotations

from typing import Callable

import mlx.core as mx
import mlx.nn as nn
import numpy as np


def dequantize_int8_linear(
    weight: np.ndarray | mx.array,
    weight_scale: np.ndarray | mx.array,
    *,
    dtype: mx.Dtype = mx.bfloat16,
) -> mx.array:
    """Dequantize upstream groupwise INT8 weight [N, K] + FP32 scale [N, K//G]."""
    w = mx.array(weight) if not isinstance(weight, mx.array) else weight
    s = mx.array(weight_scale) if not isinstance(weight_scale, mx.array) else weight_scale
    if w.ndim != 2 or s.ndim != 2 or w.shape[0] != s.shape[0]:
        raise ValueError(f"Invalid INT8 weight/scale shapes: {w.shape} vs {s.shape}")
    out_features, in_features = w.shape
    groups = s.shape[1]
    if in_features % groups:
        raise ValueError(f"in_features ({in_features}) not divisible by groups ({groups})")
    group_size = in_features // groups
    w_f = w.reshape(out_features, groups, group_size).astype(mx.float32)
    s_f = s.astype(mx.float32)[..., None]
    return (w_f * s_f).reshape(out_features, in_features).astype(dtype)


def dequantize_w4a8_linear(
    weight: np.ndarray | mx.array,
    group_scale: np.ndarray | mx.array,
    channel_scale: np.ndarray | mx.array,
    inv_smooth: np.ndarray | mx.array,
    in_features: int | None = None,
    *,
    dtype: mx.Dtype = mx.bfloat16,
) -> mx.array:
    """Unpack upstream W4A8 sign-magnitude G16 planar-K128 weights to dense float.

    Supports both 2D `W4A8Linear` ([N, Kp//2]) and 3D `GroupedW4A8Linear` ([E, N, Kp//2]).
    Matches `engine/transformer/triton_ops/w4a8.py` lines 53-69 and 24-26.
    """
    w = mx.array(weight) if not isinstance(weight, mx.array) else weight
    gs = mx.array(group_scale) if not isinstance(group_scale, mx.array) else group_scale
    cs = mx.array(channel_scale) if not isinstance(channel_scale, mx.array) else channel_scale
    inv = mx.array(inv_smooth) if not isinstance(inv_smooth, mx.array) else inv_smooth

    if w.ndim not in (2, 3):
        raise ValueError(f"W4A8 weight must be 2D or 3D, got shape {w.shape}")
    prefix = w.shape[:-2]
    out_features, half_padded_k = w.shape[-2], w.shape[-1]
    padded_k = half_padded_k * 2
    if padded_k % 128:
        raise ValueError(f"W4A8 padded_k ({padded_k}) must be a multiple of 128")
    num_k128 = padded_k // 128

    # K128 planar layout: byte j holds col j (low nibble) and col j+64 (high nibble).
    w_u8 = w.astype(mx.uint16).reshape(*prefix, out_features, num_k128, 64)
    low = w_u8 & 0x0F
    high = (w_u8 >> 4) & 0x0F
    nibbles = mx.concatenate([low, high], axis=-1).reshape(*prefix, out_features, padded_k)

    # Group scale: 1 uint8 per 16 input columns.
    gs_u16 = gs.astype(mx.uint16)[..., None]
    gs_expanded = mx.broadcast_to(gs_u16, (*prefix, out_features, padded_k // 16, 16)).reshape(
        *prefix, out_features, padded_k
    )

    magnitude = (nibbles & 7).astype(mx.int32) * gs_expanded.astype(mx.int32)
    signed = mx.where((nibbles & 8) != 0, -magnitude, magnitude).astype(mx.float32)

    cs_b = cs.astype(mx.float32)[..., None]
    inv_b = inv.astype(mx.float32)[..., None, :]
    dense = signed * cs_b * inv_b
    if in_features is not None and in_features < padded_k:
        dense = dense[..., :in_features]
    return dense.astype(dtype)


def quantize_linear_weight(
    weight: mx.array,
    *,
    bits: int = 4,
    group_size: int = 64,
    mode: str = "affine",
) -> dict[str, mx.array]:
    """Quantize a 2D [out, in] weight matrix into MLX QuantizedLinear tensors."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight, got {weight.shape}")
    if weight.shape[1] % group_size:
        raise ValueError(
            f"Weight in_features ({weight.shape[1]}) must be divisible by group_size ({group_size})"
        )
    wq, scales, biases = mx.quantize(weight, group_size=group_size, bits=bits, mode=mode)
    return {"weight": wq, "scales": scales, "biases": biases}


def maybe_quantize_module(
    model: nn.Module,
    *,
    bits: int | None,
    group_size: int = 64,
    class_predicate: Callable[[str, nn.Module], bool] | None = None,
) -> nn.Module:
    """Apply `nn.quantize` if bits is set (e.g. 4 or 8)."""
    if bits is None:
        return model
    if class_predicate is None:
        def class_predicate(_path: str, m: nn.Module) -> bool:
            return isinstance(m, nn.Linear) and m.weight.shape[-1] % group_size == 0

    nn.quantize(model, group_size=group_size, bits=bits, class_predicate=class_predicate)
    return model
