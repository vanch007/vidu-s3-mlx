"""MLX implementation of Wan2.2 VAE Encoder and 75%-pruned LightVAE Streaming Decoder."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

CACHE_T = 2

# Exact 48-channel Wan2.2 latent statistics from upstream wvae/wan2_2.py.
WAN22_MEAN: tuple[float, ...] = (
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
    -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
    -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
    -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
    -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
    0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
)
WAN22_STD: tuple[float, ...] = (
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
    0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
    0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
    0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
    0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
)


def _triple(v: int | tuple[int, int, int]) -> tuple[int, int, int]:
    return (v, v, v) if isinstance(v, int) else tuple(int(x) for x in v)


class CausalConv3d(nn.Module):
    """Causal 3D convolution operating in NDHWC [B, T, H, W, C] layout."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int],
        stride: int | tuple[int, int, int] = 1,
        padding: int | tuple[int, int, int] = 0,
    ):
        super().__init__()
        self.kernel_size = _triple(kernel_size)
        self.stride = _triple(stride)
        pad = _triple(padding)
        self.pad_t_left = 2 * pad[0]
        self.pad_h = pad[1]
        self.pad_w = pad[2]
        self.weight = mx.zeros((out_channels, *self.kernel_size, in_channels), dtype=mx.float32)
        self.bias = mx.zeros((out_channels,), dtype=mx.float32)

    def __call__(self, x: mx.array, cache_x: mx.array | None = None) -> mx.array:
        pad_t = self.pad_t_left
        if cache_x is not None and pad_t > 0:
            x = mx.concatenate([cache_x.astype(x.dtype), x], axis=1)
            pad_t = max(0, pad_t - cache_x.shape[1])
        if pad_t > 0 or self.pad_h > 0 or self.pad_w > 0:
            x = mx.pad(
                x,
                [
                    (0, 0),
                    (pad_t, 0),
                    (self.pad_h, self.pad_h),
                    (self.pad_w, self.pad_w),
                    (0, 0),
                ],
            )
        y = mx.conv3d(x, self.weight.astype(x.dtype), stride=self.stride, padding=(0, 0, 0))
        if self.bias is not None:
            y = y + self.bias.astype(x.dtype)
        return y


class WanRMSNorm(nn.Module):
    """Exact channel-last port of upstream `RMS_norm`: F.normalize * sqrt(dim) * gamma."""

    def __init__(self, dim: int, bias: bool = False):
        super().__init__()
        self.scale = math.sqrt(dim)
        self.gamma = mx.ones((dim,), dtype=mx.float32)
        self.bias = mx.zeros((dim,), dtype=mx.float32) if bias else None

    def __call__(self, x: mx.array) -> mx.array:
        x_f = x.astype(mx.float32)
        norm = mx.maximum(mx.sqrt(mx.sum(x_f * x_f, axis=-1, keepdims=True)), 1e-12)
        out = (x_f / norm) * self.scale * self.gamma.astype(mx.float32)
        if self.bias is not None:
            out = out + self.bias.astype(mx.float32)
        return out.astype(x.dtype)


class _Identity(nn.Module):
    def __call__(self, x: mx.array, *args, **kwargs) -> mx.array:
        return x


class _SiLU(nn.Module):
    def __call__(self, x: mx.array) -> mx.array:
        return nn.silu(x)


class _NearestUpsample2x(nn.Module):
    def __call__(self, x: mx.array) -> mx.array:
        # NHWC nearest-exact 2x upsample.
        x = mx.repeat(x, 2, axis=1)
        return mx.repeat(x, 2, axis=2)


class _ZeroPadRightBottom(nn.Module):
    def __call__(self, x: mx.array) -> mx.array:
        return mx.pad(x, [(0, 0), (0, 1), (0, 1), (0, 0)])


class Resample(nn.Module):
    def __init__(self, dim: int, mode: str):
        super().__init__()
        if mode not in ("none", "upsample2d", "upsample3d", "downsample2d", "downsample3d"):
            raise ValueError(f"Unsupported Resample mode: {mode!r}")
        self.dim = dim
        self.mode = mode
        if mode in ("upsample2d", "upsample3d"):
            self.resample = [_NearestUpsample2x(), nn.Conv2d(dim, dim, 3, padding=1)]
            if mode == "upsample3d":
                self.time_conv = CausalConv3d(dim, dim * 2, (3, 1, 1), padding=(1, 0, 0))
        elif mode in ("downsample2d", "downsample3d"):
            self.resample = [_ZeroPadRightBottom(), nn.Conv2d(dim, dim, 3, stride=2, padding=0)]
            if mode == "downsample3d":
                self.time_conv = CausalConv3d(dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0))
        else:
            self.resample = _Identity()

    def __call__(self, x: mx.array, feat_cache: list[Any] | None = None, feat_idx: list[int] | None = None) -> mx.array:
        b, t, h, w, c = x.shape
        if self.mode == "upsample3d" and feat_cache is not None and feat_idx is not None:
            idx = feat_idx[0]
            if feat_cache[idx] is None:
                feat_cache[idx] = "Rep"
                feat_idx[0] += 1
            else:
                cache_x = x[:, -CACHE_T:, :, :, :]
                if cache_x.shape[1] < 2 and feat_cache[idx] is not None and feat_cache[idx] != "Rep":
                    cache_x = mx.concatenate([feat_cache[idx][:, -1:, :, :, :], cache_x], axis=1)
                if cache_x.shape[1] < 2 and feat_cache[idx] == "Rep":
                    cache_x = mx.concatenate([mx.zeros_like(cache_x), cache_x], axis=1)
                if feat_cache[idx] == "Rep":
                    x = self.time_conv(x)
                else:
                    x = self.time_conv(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
                # Interleave [0:c, c:2c] along temporal axis -> [b, t*2, h, w, c].
                x = x.reshape(b, t, h, w, 2, c).transpose(0, 1, 4, 2, 3, 5).reshape(b, t * 2, h, w, c)

        t = x.shape[1]
        if isinstance(self.resample, list):
            y = x.reshape(b * t, h, w, c)
            for mod in self.resample:
                y = mod(y)
            _, nh, nw, nc = y.shape
            x = y.reshape(b, t, nh, nw, nc)
        else:
            x = self.resample(x)

        if self.mode == "downsample3d" and feat_cache is not None and feat_idx is not None:
            idx = feat_idx[0]
            if feat_cache[idx] is None:
                feat_cache[idx] = x
                feat_idx[0] += 1
            else:
                cache_x = x[:, -1:, :, :, :]
                x = self.time_conv(mx.concatenate([feat_cache[idx][:, -1:, :, :, :], x], axis=1))
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
        return x


class ResidualBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.residual = [
            WanRMSNorm(in_dim),
            _SiLU(),
            CausalConv3d(in_dim, out_dim, 3, padding=1),
            WanRMSNorm(out_dim),
            _SiLU(),
            _Identity(),
            CausalConv3d(out_dim, out_dim, 3, padding=1),
        ]
        self.shortcut = CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else _Identity()

    def __call__(self, x: mx.array, feat_cache: list[Any] | None = None, feat_idx: list[int] | None = None) -> mx.array:
        h = self.shortcut(x)
        for layer in self.residual:
            if isinstance(layer, CausalConv3d) and feat_cache is not None and feat_idx is not None:
                idx = feat_idx[0]
                cache_x = x[:, -CACHE_T:, :, :, :]
                if cache_x.shape[1] < 2 and feat_cache[idx] is not None:
                    cache_x = mx.concatenate([feat_cache[idx][:, -1:, :, :, :], cache_x], axis=1)
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x + h


class AttentionBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.norm = WanRMSNorm(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def __call__(self, x: mx.array) -> mx.array:
        identity = x
        b, t, h, w, c = x.shape
        y = self.norm(x.reshape(b * t, h, w, c))
        qkv = self.to_qkv(y).reshape(b * t, 1, h * w, 3 * c)
        q, k, v = mx.split(qkv, 3, axis=-1)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=c ** -0.5)
        out = out.reshape(b * t, h, w, c)
        out = self.proj(out).reshape(b, t, h, w, c)
        return out + identity


def patchify_ndhwc(x: mx.array, patch_size: int = 2) -> mx.array:
    """Equivalent to `b c f (h q) (w r) -> b (c r q) f h w` in NDHWC layout."""
    if patch_size == 1:
        return x
    b, f, hp, wp, c = x.shape
    h, w = hp // patch_size, wp // patch_size
    x = x.reshape(b, f, h, patch_size, w, patch_size, c)
    x = x.transpose(0, 1, 2, 4, 6, 5, 3)  # [b, f, h, w, c, r, q]
    return x.reshape(b, f, h, w, c * patch_size * patch_size)


def unpatchify_ndhwc(x: mx.array, patch_size: int = 2) -> mx.array:
    """Equivalent to `b (c r q) f h w -> b c f (h q) (w r)` in NDHWC layout."""
    if patch_size == 1:
        return x
    b, f, h, w, crq = x.shape
    c = crq // (patch_size * patch_size)
    x = x.reshape(b, f, h, w, c, patch_size, patch_size)
    x = x.transpose(0, 1, 2, 6, 3, 5, 4)  # [b, f, h, q, w, r, c]
    return x.reshape(b, f, h * patch_size, w * patch_size, c)


class AvgDown3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, factor_t: int, factor_s: int = 1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = factor_t * factor_s * factor_s
        if (in_channels * self.factor) % out_channels:
            raise ValueError("in_channels * factor must be divisible by out_channels")
        self.group_size = (in_channels * self.factor) // out_channels

    def __call__(self, x: mx.array) -> mx.array:
        pad_t = (self.factor_t - x.shape[1] % self.factor_t) % self.factor_t
        if pad_t:
            x = mx.pad(x, [(0, 0), (pad_t, 0), (0, 0), (0, 0), (0, 0)])
        b, t, h, w, c = x.shape
        tg = t // self.factor_t
        hg = h // self.factor_s
        wg = w // self.factor_s
        x = x.reshape(b, tg, self.factor_t, hg, self.factor_s, wg, self.factor_s, c)
        x = x.transpose(0, 1, 3, 5, 7, 2, 4, 6)  # [b, tg, hg, wg, c, ft, fs, fs]
        x = x.reshape(b, tg, hg, wg, self.out_channels, self.group_size)
        return mx.mean(x, axis=-1)


class DupUp3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, factor_t: int, factor_s: int = 1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = factor_t * factor_s * factor_s
        if (out_channels * self.factor) % in_channels:
            raise ValueError("out_channels * factor must be divisible by in_channels")
        self.repeats = (out_channels * self.factor) // in_channels

    def __call__(self, x: mx.array, first_chunk: bool = False) -> mx.array:
        b, t, h, w, _ = x.shape
        x = mx.repeat(x, self.repeats, axis=-1)
        x = x.reshape(b, t, h, w, self.out_channels, self.factor_t, self.factor_s, self.factor_s)
        x = x.transpose(0, 1, 5, 2, 6, 3, 7, 4)  # [b, t, ft, h, fs, w, fs, out_c]
        x = x.reshape(b, t * self.factor_t, h * self.factor_s, w * self.factor_s, self.out_channels)
        if first_chunk and self.factor_t > 1:
            x = x[:, self.factor_t - 1 :, :, :, :]
        return x


class DownResidualBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, mult: int, temperal_downsample: bool = False, down_flag: bool = False):
        super().__init__()
        self.avg_shortcut = AvgDown3D(
            in_dim,
            out_dim,
            factor_t=2 if temperal_downsample else 1,
            factor_s=2 if down_flag else 1,
        )
        layers: list[nn.Module] = []
        cur = in_dim
        for _ in range(mult):
            layers.append(ResidualBlock(cur, out_dim))
            cur = out_dim
        if down_flag:
            mode = "downsample3d" if temperal_downsample else "downsample2d"
            layers.append(Resample(out_dim, mode=mode))
        self.downsamples = layers

    def __call__(self, x: mx.array, feat_cache: list[Any] | None = None, feat_idx: list[int] | None = None) -> mx.array:
        x_copy = x
        for mod in self.downsamples:
            x = mod(x, feat_cache, feat_idx)
        return x + self.avg_shortcut(x_copy)


class UpResidualBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, mult: int, temperal_upsample: bool = False, up_flag: bool = False):
        super().__init__()
        self.avg_shortcut = (
            DupUp3D(in_dim, out_dim, factor_t=2 if temperal_upsample else 1, factor_s=2 if up_flag else 1)
            if up_flag
            else None
        )
        layers: list[nn.Module] = []
        cur = in_dim
        for _ in range(mult):
            layers.append(ResidualBlock(cur, out_dim))
            cur = out_dim
        if up_flag:
            mode = "upsample3d" if temperal_upsample else "upsample2d"
            layers.append(Resample(out_dim, mode=mode))
        self.upsamples = layers

    def __call__(
        self,
        x: mx.array,
        feat_cache: list[Any] | None = None,
        feat_idx: list[int] | None = None,
        first_chunk: bool = False,
    ) -> mx.array:
        x_main = x
        for mod in self.upsamples:
            x_main = mod(x_main, feat_cache, feat_idx)
        if self.avg_shortcut is not None:
            return x_main + self.avg_shortcut(x, first_chunk=first_chunk)
        return x_main


class Encoder3d(nn.Module):
    def __init__(
        self,
        dim: int = 160,
        z_dim: int = 96,
        dim_mult: tuple[int, ...] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        temperal_downsample: tuple[bool, ...] = (False, True, True),
    ):
        super().__init__()
        dims = [dim * u for u in (1, *dim_mult)]
        self.conv1 = CausalConv3d(12, dims[0], 3, padding=1)
        self.downsamples = [
            DownResidualBlock(
                in_dim=in_d,
                out_dim=out_d,
                mult=num_res_blocks,
                temperal_downsample=temperal_downsample[i] if i < len(temperal_downsample) else False,
                down_flag=i != len(dim_mult) - 1,
            )
            for i, (in_d, out_d) in enumerate(zip(dims[:-1], dims[1:]))
        ]
        out_dim = dims[-1]
        self.middle = [
            ResidualBlock(out_dim, out_dim),
            AttentionBlock(out_dim),
            ResidualBlock(out_dim, out_dim),
        ]
        self.head = [
            WanRMSNorm(out_dim),
            _SiLU(),
            CausalConv3d(out_dim, z_dim, 3, padding=1),
        ]

    def _run_conv(self, conv: CausalConv3d, x: mx.array, feat_cache, feat_idx) -> mx.array:
        if feat_cache is None or feat_idx is None:
            return conv(x)
        idx = feat_idx[0]
        cache_x = x[:, -CACHE_T:, :, :, :]
        if cache_x.shape[1] < 2 and feat_cache[idx] is not None:
            cache_x = mx.concatenate([feat_cache[idx][:, -1:, :, :, :], cache_x], axis=1)
        y = conv(x, feat_cache[idx])
        feat_cache[idx] = cache_x
        feat_idx[0] += 1
        return y

    def __call__(self, x: mx.array, feat_cache: list[Any] | None = None, feat_idx: list[int] | None = None) -> mx.array:
        x = self._run_conv(self.conv1, x, feat_cache, feat_idx)
        for layer in self.downsamples:
            x = layer(x, feat_cache, feat_idx)
        for layer in self.middle:
            if isinstance(layer, ResidualBlock) and feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)
        for layer in self.head:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                x = self._run_conv(layer, x, feat_cache, feat_idx)
            else:
                x = layer(x)
        return x


class Decoder3d(nn.Module):
    def __init__(
        self,
        dim: int = 64,
        z_dim: int = 48,
        dim_mult: tuple[int, ...] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        temperal_upsample: tuple[bool, ...] = (True, True, False),
    ):
        super().__init__()
        dims = [dim * u for u in (dim_mult[-1], *dim_mult[::-1])]
        self.conv1 = CausalConv3d(z_dim, dims[0], 3, padding=1)
        self.middle = [
            ResidualBlock(dims[0], dims[0]),
            AttentionBlock(dims[0]),
            ResidualBlock(dims[0], dims[0]),
        ]
        self.upsamples = [
            UpResidualBlock(
                in_dim=in_d,
                out_dim=out_d,
                mult=num_res_blocks + 1,
                temperal_upsample=temperal_upsample[i] if i < len(temperal_upsample) else False,
                up_flag=i != len(dim_mult) - 1,
            )
            for i, (in_d, out_d) in enumerate(zip(dims[:-1], dims[1:]))
        ]
        self.head = [
            WanRMSNorm(dims[-1]),
            _SiLU(),
            CausalConv3d(dims[-1], 12, 3, padding=1),
        ]

    def _run_conv(self, conv: CausalConv3d, x: mx.array, feat_cache, feat_idx) -> mx.array:
        if feat_cache is None or feat_idx is None:
            return conv(x)
        idx = feat_idx[0]
        cache_x = x[:, -CACHE_T:, :, :, :]
        if cache_x.shape[1] < 2 and feat_cache[idx] is not None:
            cache_x = mx.concatenate([feat_cache[idx][:, -1:, :, :, :], cache_x], axis=1)
        y = conv(x, feat_cache[idx])
        feat_cache[idx] = cache_x
        feat_idx[0] += 1
        return y

    def __call__(
        self,
        x: mx.array,
        feat_cache: list[Any] | None = None,
        feat_idx: list[int] | None = None,
        first_chunk: bool = False,
    ) -> mx.array:
        x = self._run_conv(self.conv1, x, feat_cache, feat_idx)
        for layer in self.middle:
            if isinstance(layer, ResidualBlock) and feat_cache is not None:
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)
        for layer in self.upsamples:
            x = layer(x, feat_cache, feat_idx, first_chunk=first_chunk)
        for layer in self.head:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                x = self._run_conv(layer, x, feat_cache, feat_idx)
            else:
                x = layer(x)
        return x


def _count_conv3d(module: nn.Module) -> int:
    return sum(1 for _, m in module.named_modules() if isinstance(m, CausalConv3d))


def convert_torch_vae_state_dict(
    state_dict: dict[str, Any],
    *,
    prefixes: tuple[str, ...],
    strip_ema_prefix: str | None = None,
    target_keys: set[str] | None = None,
) -> dict[str, mx.array]:
    """Convert PyTorch Conv3d/Conv2d/RMS_norm VAE state dict to MLX layout."""
    out: dict[str, mx.array] = {}
    if strip_ema_prefix is not None and target_keys is not None:
        # Handle LightVAE EMA keys: model_ema.<prefix_and_key_without_dots>
        lookup: dict[str, str] = {}
        for k in target_keys:
            full = f"{strip_ema_prefix}.{k}"
            lookup["model_ema." + full.replace(".", "")] = k
        for src_k, val in state_dict.items():
            if src_k in lookup:
                dst_k = lookup[src_k]
                arr = val.detach().cpu().numpy() if hasattr(val, "detach") else np.asarray(val)
                if dst_k.endswith(".gamma") or (dst_k.endswith(".bias") and arr.ndim > 1):
                    arr = arr.reshape(-1)
                elif arr.ndim == 5:
                    arr = np.transpose(arr, (0, 2, 3, 4, 1))
                elif arr.ndim == 4:
                    arr = np.transpose(arr, (0, 2, 3, 1))
                out[dst_k] = mx.array(arr)
        return out

    for k, val in state_dict.items():
        if not any(k.startswith(p) for p in prefixes):
            continue
        arr = val.detach().cpu().numpy() if hasattr(val, "detach") else np.asarray(val)
        if k.endswith(".gamma") or (k.endswith(".bias") and arr.ndim > 1):
            arr = arr.reshape(-1)
        elif arr.ndim == 5:
            arr = np.transpose(arr, (0, 2, 3, 4, 1))
        elif arr.ndim == 4:
            arr = np.transpose(arr, (0, 2, 3, 1))
        out[k] = mx.array(arr)
    return out


class Wan22VAEEncoderMLX(nn.Module):
    """Wan2.2 48-channel causal video/image VAE encoder."""

    def __init__(self, z_dim: int = 48, dim: int = 160, dtype: mx.Dtype = mx.bfloat16):
        super().__init__()
        self.z_dim = z_dim
        self.dtype = dtype
        self.encoder = Encoder3d(dim=dim, z_dim=z_dim * 2, temperal_downsample=(False, True, True))
        self.conv1 = CausalConv3d(z_dim * 2, z_dim * 2, 1)
        self._enc_conv_num = _count_conv3d(self.encoder)
        self._mean = mx.array(WAN22_MEAN, dtype=mx.float32).reshape(1, 1, 1, 1, z_dim)
        self._inv_std = (1.0 / mx.array(WAN22_STD, dtype=mx.float32)).reshape(1, 1, 1, 1, z_dim)

    @classmethod
    def from_pretrained(cls, weights_path: str | Path, dtype: mx.Dtype = mx.bfloat16) -> Wan22VAEEncoderMLX:
        model = cls(dtype=dtype)
        weights = mx.load(str(weights_path))
        casted = {k: v.astype(dtype) for k, v in weights.items()}
        model.load_weights(list(casted.items()), strict=True)
        mx.eval(model.parameters())
        return model

    def _encode_bcthw(self, video_bcthw: mx.array) -> mx.array:
        if video_bcthw.ndim == 4:
            video_bcthw = video_bcthw[:, :, None, :, :]
        x = video_bcthw.transpose(0, 2, 3, 4, 1).astype(self.dtype)  # NDHWC
        x = patchify_ndhwc(x, 2)
        t = x.shape[1]
        iters = 1 + (t - 1) // 4
        feat_cache: list[Any] = [None] * self._enc_conv_num
        outs: list[mx.array] = []
        for i in range(iters):
            feat_idx = [0]
            sl = slice(0, 1) if i == 0 else slice(1 + 4 * (i - 1), 1 + 4 * i)
            out_i = self.encoder(x[:, sl, :, :, :], feat_cache=feat_cache, feat_idx=feat_idx)
            outs.append(out_i)
            mx.eval(out_i)
        out = outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=1)
        mu, _ = mx.split(self.conv1(out), 2, axis=-1)
        mu = (mu.astype(mx.float32) - self._mean) * self._inv_std
        # Return [B, Cz, T_lat, H_lat, W_lat] matching upstream Vidu-S3 conventions.
        return mu.transpose(0, 4, 1, 2, 3)

    def encode_single_image(self, image: mx.array) -> mx.array:
        """Encode [1, 3, H, W] or [1, 3, 1, H, W] -> [1, 48, 1, H//16, W//16]."""
        res = self._encode_bcthw(image)
        mx.eval(res)
        return res

    def encode_video(self, video: mx.array) -> mx.array:
        """Encode [1, 3, T, H, W] -> [1, 48, 1 + (T-1)//4, H//16, W//16]."""
        res = self._encode_bcthw(video)
        mx.eval(res)
        return res


class LightWan22VAEDecoderMLX(nn.Module):
    """75%-pruned LightVAE streaming causal decoder matching LightWan2_2_VAE."""

    def __init__(
        self,
        z_dim: int = 48,
        dec_dim: int = 256,
        pruning_rate: float = 0.75,
        dtype: mx.Dtype = mx.bfloat16,
    ):
        super().__init__()
        self.z_dim = z_dim
        self.dtype = dtype
        self.pruned_dim = max(1, int(round(dec_dim * (1.0 - pruning_rate))))
        self.conv2 = CausalConv3d(z_dim, z_dim, 1)
        self.decoder = Decoder3d(
            dim=self.pruned_dim,
            z_dim=z_dim,
            temperal_upsample=(True, True, False),
        )
        self._dec_conv_num = _count_conv3d(self.decoder)
        self._feat_map: list[Any] = [None] * self._dec_conv_num
        self._stream_first_frame = True
        self._mean = mx.array(WAN22_MEAN, dtype=mx.float32).reshape(1, 1, 1, 1, z_dim)
        self._std = mx.array(WAN22_STD, dtype=mx.float32).reshape(1, 1, 1, 1, z_dim)

    @classmethod
    def from_pretrained(
        cls,
        weights_path: str | Path,
        *,
        pruning_rate: float = 0.75,
        dec_dim: int = 256,
        dtype: mx.Dtype = mx.bfloat16,
    ) -> LightWan22VAEDecoderMLX:
        model = cls(dec_dim=dec_dim, pruning_rate=pruning_rate, dtype=dtype)
        weights = mx.load(str(weights_path))
        casted = {k: v.astype(dtype) for k, v in weights.items()}
        model.load_weights(list(casted.items()), strict=True)
        mx.eval(model.parameters())
        return model

    def streaming_decode_init(self) -> None:
        self._feat_map = [None] * self._dec_conv_num
        self._stream_first_frame = True

    def streaming_decode_chunk(
        self,
        z_chunk: mx.array,
        repeat_first_frame: bool = False,
    ) -> mx.array:
        """Decode [Cz, Tz, Hz, Wz] or [1, Cz, Tz, Hz, Wz] -> [T_out, 3, H, W] in [-1, 1]."""
        if z_chunk.ndim == 5:
            if z_chunk.shape[0] != 1:
                raise ValueError(f"Expected batch size 1, got {z_chunk.shape}")
            z_chunk = z_chunk[0]
        if z_chunk.ndim != 4:
            raise ValueError(f"Expected 4D [Cz, Tz, Hz, Wz] latent chunk, got {z_chunk.shape}")
        if z_chunk.shape[0] != self.z_dim and z_chunk.shape[1] == self.z_dim:
            z_chunk = z_chunk.transpose(1, 0, 2, 3)

        # [Cz, Tz, Hz, Wz] -> [1, Tz, Hz, Wz, Cz]
        z = z_chunk[None].transpose(0, 2, 3, 4, 1).astype(mx.float32)
        z = (z * self._std + self._mean).astype(self.dtype)
        x = self.conv2(z)

        chunk_outs: list[mx.array] = []
        for i in range(x.shape[1]):
            feat_idx = [0]
            first = self._stream_first_frame and i == 0
            out_i = self.decoder(
                x[:, i : i + 1, :, :, :],
                feat_cache=self._feat_map,
                feat_idx=feat_idx,
                first_chunk=first,
            )
            if first:
                self._stream_first_frame = False
                if repeat_first_frame:
                    out_i = mx.repeat(out_i, 4, axis=1)
            chunk_outs.append(out_i)

        cat = chunk_outs[0] if len(chunk_outs) == 1 else mx.concatenate(chunk_outs, axis=1)
        pixels = unpatchify_ndhwc(cat, 2).astype(mx.float32)
        pixels = mx.clip(pixels, -1.0, 1.0)[0]  # [T_out, H, W, 3]
        mx.eval(pixels)
        return pixels.transpose(0, 3, 1, 2)  # [T_out, 3, H, W]

    def streaming_decode_finish(self) -> None:
        self._feat_map = [None] * self._dec_conv_num
        self._stream_first_frame = True
