"""Shared MLX transformer building blocks matching Vidu-S3 PyTorch semantics."""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn


class RMSNorm(nn.Module):
    """FP32-accumulating RMSNorm matching Vidu-S3 Backbone and Refiner."""

    def __init__(self, width: int, *, affine: bool = True, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((width,), dtype=mx.bfloat16) if affine else None

    def __call__(self, x: mx.array) -> mx.array:
        if self.weight is None:
            return mx.fast.rms_norm(x, None, self.eps)
        w = self.weight.astype(mx.float32)
        if x.dtype == mx.float32:
            return mx.fast.rms_norm(x, w, self.eps)
        return mx.fast.rms_norm(x.astype(mx.float32), w, self.eps).astype(x.dtype)


class TimestepEmbedding(nn.Module):
    def __init__(self, hidden_size: int, *, fp32_silu: bool = False):
        super().__init__()
        self.linear1 = nn.Linear(256, hidden_size, bias=True)
        self.linear2 = nn.Linear(hidden_size, hidden_size, bias=True)
        self.fp32_silu = fp32_silu

    def __call__(self, time: mx.array) -> mx.array:
        index = mx.arange(128, dtype=mx.float32)
        frequency = mx.exp(-math.log(10000.0) * index / 128.0)
        phase = (time.astype(mx.float32) * 1000.0)[:, None] * frequency[None, :]
        features = mx.concatenate([mx.cos(phase), mx.sin(phase)], axis=-1).astype(self.linear1.weight.dtype)
        hidden = self.linear1(features)
        if self.fp32_silu:
            hidden = nn.silu(hidden.astype(mx.float32)).astype(hidden.dtype)
        else:
            hidden = nn.silu(hidden)
        return self.linear2(hidden)


class AdaLN(nn.Module):
    def __init__(self, hidden_size: int, *, fp32_silu: bool = False, add_one: bool = True):
        super().__init__()
        self.modulate_proj = nn.Linear(hidden_size, 4 * hidden_size, bias=True)
        self.fp32_silu = fp32_silu
        self.add_one = add_one

    def __call__(self, time: mx.array) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        if self.fp32_silu:
            t = nn.silu(time.astype(mx.float32)).astype(time.dtype)
        else:
            t = nn.silu(time)
        attn_scale, attn_gate, mlp_scale, mlp_gate = mx.split(self.modulate_proj(t), 4, axis=-1)
        if self.add_one:
            attn_scale = 1.0 + attn_scale
            mlp_scale = 1.0 + mlp_scale
        return attn_scale, mx.tanh(attn_gate), mlp_scale, mx.tanh(mlp_gate)


@mx.compile
def _swiglu_fp32(gate: mx.array, up: mx.array) -> mx.array:
    return (nn.silu(gate.astype(mx.float32)) * up.astype(mx.float32)).astype(gate.dtype)


class GatedMLP(nn.Module):
    """Two-layer MLP with FP32 SwiGLU gate matching upstream `GatedMLP`."""

    def __init__(self, hidden_size: int, ffn_hidden_size: int):
        super().__init__()
        self.linear_fc1 = nn.Linear(hidden_size, 2 * ffn_hidden_size, bias=False)
        self.linear_fc2 = nn.Linear(ffn_hidden_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        gate, up = mx.split(self.linear_fc1(x), 2, axis=-1)
        return self.linear_fc2(_swiglu_fp32(gate, up))


class CaptionEmbedding(nn.Module):
    def __init__(self, text_dim: int, hidden_size: int, caption_length: int):
        super().__init__()
        self.y_embedding = mx.zeros((caption_length, text_dim), dtype=mx.bfloat16)
        self.y_proj = nn.Linear(text_dim, hidden_size, bias=True)

    def __call__(self, prompt: mx.array) -> mx.array:
        return self.y_proj(prompt)


def sdpa_thd(q: mx.array, k: mx.array, v: mx.array) -> mx.array:
    """Bidirectional SDPA for [T, H, D] token-major inputs."""
    scale = q.shape[-1] ** -0.5
    q4 = q.transpose(1, 0, 2)[None]
    k4 = k.transpose(1, 0, 2)[None]
    v4 = v.transpose(1, 0, 2)[None]
    out = mx.fast.scaled_dot_product_attention(q4, k4, v4, scale=scale)
    return out[0].transpose(1, 0, 2)


def pixel_shuffle_nhwc(x: mx.array, r: int = 2) -> mx.array:
    """Equivalent to PyTorch `F.pixel_shuffle(x_nchw, r)` on NHWC tensor."""
    n, h, w, c_in = x.shape
    c_out = c_in // (r * r)
    if c_out * r * r != c_in:
        raise ValueError(f"Channel count {c_in} not divisible by r^2={r * r}")
    x = x.reshape(n, h, w, c_out, r, r)
    x = x.transpose(0, 1, 4, 2, 5, 3)
    return x.reshape(n, h * r, w * r, c_out)


def bilinear_upsample_nhwc(x: mx.array, target_hw: tuple[int, int]) -> mx.array:
    """Exact PyTorch `F.interpolate(..., mode='bilinear', align_corners=False)` on NHWC."""
    _, in_h, in_w, _ = x.shape
    out_h, out_w = int(target_hw[0]), int(target_hw[1])
    if (in_h, in_w) == (out_h, out_w):
        return x

    x_f = x.astype(mx.float32)

    def _coords(in_size: int, out_size: int):
        if in_size == 1:
            idx0 = mx.zeros((out_size,), dtype=mx.int32)
            return idx0, idx0, mx.zeros((out_size,), dtype=mx.float32)
        src = (mx.arange(out_size, dtype=mx.float32) + 0.5) * (in_size / float(out_size)) - 0.5
        src = mx.clip(src, 0.0, float(in_size - 1))
        lo = mx.floor(src).astype(mx.int32)
        hi = mx.minimum(lo + 1, in_size - 1)
        w = src - lo.astype(mx.float32)
        return lo, hi, w

    y0, y1, wy = _coords(in_h, out_h)
    x0, x1, wx = _coords(in_w, out_w)

    # Interpolate along H first, then W for clean memory usage.
    wy_b = wy[None, :, None, None]
    top_bot = x_f[:, y0, :, :] * (1.0 - wy_b) + x_f[:, y1, :, :] * wy_b
    wx_b = wx[None, None, :, None]
    out = top_bot[:, :, x0, :] * (1.0 - wx_b) + top_bot[:, :, x1, :] * wx_b
    return out.astype(x.dtype)
