"""MLX implementation of Vidu S3 Dense Refiner and LatentUpscaler."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from ..ops.layers import AdaLN, GatedMLP, RMSNorm, TimestepEmbedding, bilinear_upsample_nhwc, pixel_shuffle_nhwc
from ..ops.rope import RotaryPhases, apply_rotary, temporal_rotary, video_rotary
from .types import ViduS3AvatarRefinerRequest, ViduS3EditingRefinerRequest, ViduS3RefinerOutput


@mx.compile
def _refiner_affine_1d(x: mx.array, mod: mx.array) -> mx.array:
    normed = mx.fast.rms_norm(x.astype(mx.float32), None, 1e-6)
    return (normed * mod.astype(mx.float32)).astype(x.dtype)


@mx.compile
def _refiner_affine_1d_res(x: mx.array, mod: mx.array, residual: mx.array) -> mx.array:
    normed = mx.fast.rms_norm(x.astype(mx.float32), None, 1e-6)
    delta = (normed * mod.astype(mx.float32)).astype(x.dtype)
    return (residual.astype(mx.float32) + delta.astype(mx.float32)).astype(x.dtype)


@mx.compile
def _refiner_affine_frames(x_bfhwc: mx.array, mod_fh: mx.array) -> mx.array:
    normed = mx.fast.rms_norm(x_bfhwc.astype(mx.float32), None, 1e-6)
    return (normed * mod_fh.astype(mx.float32)).astype(x_bfhwc.dtype)


@mx.compile
def _refiner_affine_frames_res(x_bfhwc: mx.array, mod_fh: mx.array, res_bfhwc: mx.array) -> mx.array:
    normed = mx.fast.rms_norm(x_bfhwc.astype(mx.float32), None, 1e-6)
    delta = (normed * mod_fh.astype(mx.float32)).astype(x_bfhwc.dtype)
    return (res_bfhwc.astype(mx.float32) + delta.astype(mx.float32)).astype(x_bfhwc.dtype)


def refiner_affine(
    x: mx.array,
    modulation: mx.array,
    residual: mx.array | None = None,
    *,
    selector: mx.array | int | None = None,
) -> mx.array:
    """Modulate BF16 [B, T, H] rows with FP32 RMSNorm and FP32 modulation."""
    if x.shape[1] == 0 or x.shape[2] == 0:
        return x
    if selector is None:
        return (
            _refiner_affine_1d(x, modulation)
            if residual is None
            else _refiner_affine_1d_res(x, modulation, residual)
        )
    if isinstance(selector, mx.array) and selector.ndim == 1 and selector.shape[0] != x.shape[1]:
        b, t, h = x.shape
        f = selector.shape[0]
        if t % f != 0:
            raise ValueError(f"Frame selector len {f} incompatible with sequence len {t}")
        mod_fh = modulation[selector][None, :, None, :]
        x_f = x.reshape(b, f, t // f, h)
        out = (
            _refiner_affine_frames(x_f, mod_fh)
            if residual is None
            else _refiner_affine_frames_res(x_f, mod_fh, residual.reshape(b, f, t // f, h))
        )
        return out.reshape(b, t, h)
    mod = modulation[selector]
    if mod.ndim == 2:
        mod = mod[None, :, :]
    return _refiner_affine_1d(x, mod) if residual is None else _refiner_affine_1d_res(x, mod, residual)


class RefinerAttention(nn.Module):
    def __init__(self, hidden: int, heads: int, *, avatar: bool):
        super().__init__()
        self.heads = heads
        self.head_dim = hidden // heads
        self.avatar = avatar
        self.x_qkv = nn.Linear(hidden, 3 * hidden, bias=False)
        self.x_proj = nn.Linear(hidden, hidden, bias=False)
        self.q_layernorm = RMSNorm(self.head_dim)
        self.k_layernorm = RMSNorm(self.head_dim)
        if avatar:
            self.a_qkv = nn.Linear(hidden, 3 * hidden, bias=False)
            self.a_proj = nn.Linear(hidden, hidden, bias=False)
            self.a_q_layernorm = RMSNorm(self.head_dim)
            self.a_k_layernorm = RMSNorm(self.head_dim)

    def _project_qkv(self, value: mx.array, proj: nn.Module) -> tuple[mx.array, mx.array, mx.array]:
        # value: [B, T, hidden] -> q,k,v: [B, heads, T, head_dim]
        b, t, _ = value.shape
        qkv = proj(value).reshape(b, t, self.heads, 3, self.head_dim).transpose(0, 2, 1, 3, 4)
        return qkv[:, :, :, 0, :], qkv[:, :, :, 1, :], qkv[:, :, :, 2, :]

    def __call__(
        self,
        video: mx.array,
        audio: mx.array | None,
        video_rope: RotaryPhases,
        audio_rope: RotaryPhases | None,
    ) -> tuple[mx.array, mx.array | None]:
        b, t_v, _ = video.shape
        q, k, v = self._project_qkv(video, self.x_qkv)
        # Refiner keeps Q/K normalization and rotation in FP32 until casting to activation dtype.
        q = apply_rotary(self.q_layernorm(q.astype(mx.float32)), video_rope, output_dtype=q.dtype)
        k = apply_rotary(self.k_layernorm(k.astype(mx.float32)), video_rope, output_dtype=k.dtype)

        if audio is not None and audio_rope is not None:
            aq, ak, av = self._project_qkv(audio, self.a_qkv)
            aq = apply_rotary(self.a_q_layernorm(aq.astype(mx.float32)), audio_rope, output_dtype=aq.dtype)
            ak = apply_rotary(self.a_k_layernorm(ak.astype(mx.float32)), audio_rope, output_dtype=ak.dtype)
            q = mx.concatenate([q, aq], axis=2)
            k = mx.concatenate([k, ak], axis=2)
            v = mx.concatenate([v, av], axis=2)

        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.head_dim ** -0.5)
        # [B, heads, T, head_dim] -> [B, T, hidden]
        out = out.transpose(0, 2, 1, 3).reshape(b, out.shape[2], -1)
        if audio is None:
            return self.x_proj(out), None
        x_out, a_out = out[:, :t_v, :], out[:, t_v:, :]
        return self.x_proj(x_out), self.a_proj(a_out)


class RefinerBlock(nn.Module):
    def __init__(self, hidden: int, heads: int, ffn: int, *, avatar: bool):
        super().__init__()
        self.avatar = avatar
        self.self_attention = RefinerAttention(hidden, heads, avatar=avatar)
        self.x_mlp = GatedMLP(hidden, ffn)
        self.x_adamod = AdaLN(hidden, fp32_silu=False, add_one=False)
        self.a_adamod = AdaLN(hidden, fp32_silu=False, add_one=False) if avatar else None
        if avatar:
            self.a_mlp = GatedMLP(hidden, ffn)
        self.x_modulation: mx.array | None = None
        self.a_modulation: mx.array | None = None

    def precompute_adaln(self, embeddings: tuple[mx.array, ...]) -> None:
        rows = []
        for t in embeddings:
            val = mx.concatenate(self.x_adamod(t), axis=0).astype(mx.float32)
            # val shape [4, hidden]; add 1 to attn_scale (idx 0) and mlp_scale (idx 2).
            add = mx.array([[1.0], [0.0], [1.0], [0.0]], dtype=mx.float32)
            rows.append(val + add)
        self.x_modulation = mx.stack(rows, axis=0)
        if self.a_adamod is not None:
            val_a = mx.concatenate(self.a_adamod(embeddings[0]), axis=0).astype(mx.float32)
            val_a = val_a + mx.array([[1.0], [0.0], [1.0], [0.0]], dtype=mx.float32)
            self.a_modulation = val_a
        self.x_adamod = None
        self.a_adamod = None

    def __call__(
        self,
        video: mx.array,
        audio: mx.array | None,
        selector: mx.array | int,
        video_rope: RotaryPhases,
        audio_rope: RotaryPhases | None,
    ) -> tuple[mx.array, mx.array | None]:
        xs = self.x_modulation[:, 0, :]
        xg = self.x_modulation[:, 1, :]
        xms = self.x_modulation[:, 2, :]
        xmg = self.x_modulation[:, 3, :]
        if isinstance(selector, int):
            xs, xg, xms, xmg = xs[selector], xg[selector], xms[selector], xmg[selector]
            sel: mx.array | int | None = None
        else:
            sel = selector

        video_input = refiner_affine(video, xs, selector=sel)
        audio_input = None
        if audio is not None and self.a_modulation is not None:
            aas, ag, ams, amg = (
                self.a_modulation[0],
                self.a_modulation[1],
                self.a_modulation[2],
                self.a_modulation[3],
            )
            audio_input = refiner_affine(audio, aas)

        vx, ax = self.self_attention(video_input, audio_input, video_rope, audio_rope)
        video = refiner_affine(vx, xg, video, selector=sel)
        video_input = refiner_affine(video, xms, selector=sel)
        video_update = self.x_mlp(video_input)
        video = refiner_affine(video_update, xmg, video, selector=sel)

        if audio is not None and ax is not None:
            audio = refiner_affine(ax, ag, audio)
            audio_input = refiner_affine(audio, ams)
            audio_update = self.a_mlp(audio_input)
            audio = refiner_affine(audio_update, amg, audio)
        return video, audio


class _SiLUModule(nn.Module):
    def __call__(self, x: mx.array) -> mx.array:
        return nn.silu(x)


class RefinerFinalLayer(nn.Module):
    def __init__(self, hidden: int, video_channels: int):
        super().__init__()
        self.linear = nn.Linear(hidden, video_channels, bias=True)
        self.adaln_modulation = [_SiLUModule(), nn.Linear(hidden, hidden, bias=True)]
        self.norm = RMSNorm(hidden, affine=False)
        self.scale: mx.array | None = None

    def precompute_adaln(self, embeddings: tuple[mx.array, ...]) -> None:
        scales: list[mx.array] = []
        for t in embeddings:
            h = t
            for mod in self.adaln_modulation:
                h = mod(h)
            scales.append(1.0 + h.astype(mx.float32))
        self.scale = mx.concatenate(scales, axis=0)
        self.adaln_modulation = None

    def __call__(self, video: mx.array, selector: mx.array | int) -> mx.array:
        b, t, h = video.shape
        if isinstance(selector, int):
            s = self.scale[selector]
            normed = mx.fast.rms_norm(video.astype(mx.float32), None, 1e-6)
            return self.linear((normed * s).astype(video.dtype))
        if selector.ndim == 1 and selector.shape[0] != t and t % selector.shape[0] == 0:
            f = selector.shape[0]
            s = self.scale[selector][None, :, None, :]
            normed = mx.fast.rms_norm(video.reshape(b, f, t // f, h).astype(mx.float32), None, 1e-6)
            return self.linear((normed * s).reshape(b, t, h).astype(video.dtype))
        s = self.scale[selector]
        if s.ndim == 2:
            s = s[None, :, :]
        normed = mx.fast.rms_norm(video.astype(mx.float32), None, 1e-6)
        return self.linear((normed * s).astype(video.dtype))


class UpscaleBlock(nn.Module):
    """3D residual conv block operating in NDHWC layout."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(32, channels, pytorch_compatible=True)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(32, channels, pytorch_compatible=True)

    def __call__(self, x: mx.array) -> mx.array:
        hidden = nn.silu(self.norm1(self.conv1(x)))
        return nn.silu(x + self.norm2(self.conv2(hidden)))


class SpatialUpsampler(nn.Module):
    """2x spatial PixelShuffle operating in NHWC layout."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, 4 * channels, 3, padding=1)

    def __call__(self, x: mx.array) -> mx.array:
        return pixel_shuffle_nhwc(self.conv(x), 2)


class LatentUpscaler(nn.Module):
    """Learned 2x latent upscaler accepting [B, C, T, H, W] NCDHW input."""

    def __init__(self, in_channels: int, channels: int, blocks: int):
        super().__init__()
        self.initial_conv = nn.Conv3d(in_channels, channels, 3, padding=1)
        self.initial_norm = nn.GroupNorm(32, channels, pytorch_compatible=True)
        self.res_blocks = [UpscaleBlock(channels) for _ in range(blocks)]
        self.upsampler = SpatialUpsampler(channels)
        self.post_upsample_res_blocks = [UpscaleBlock(channels) for _ in range(blocks)]
        self.final_conv = nn.Conv3d(channels, in_channels, 3, padding=1)

    def __call__(self, x_ncthw: mx.array) -> mx.array:
        x = x_ncthw.transpose(0, 2, 3, 4, 1).astype(mx.float32)  # NDHWC
        b, t, h, w, c_in = x.shape
        hidden = nn.silu(self.initial_norm(self.initial_conv(x)))
        for block in self.res_blocks:
            hidden = block(hidden)
        hidden_2d = self.upsampler(hidden.reshape(b * t, h, w, -1))
        _, out_h, out_w, c_mid = hidden_2d.shape
        hidden = hidden_2d.reshape(b, t, out_h, out_w, c_mid)
        for block in self.post_upsample_res_blocks:
            hidden = block(hidden)
        skip = bilinear_upsample_nhwc(x.reshape(b * t, h, w, c_in), (out_h, out_w)).reshape(
            b, t, out_h, out_w, c_in
        )
        out = self.final_conv(hidden) + skip
        return out.transpose(0, 4, 1, 2, 3)


def _sha256_frame_noise(seed: int, frame_idx: int, shape: tuple[int, ...]) -> mx.array:
    key_bytes = f"astra-windowed-refiner-v1:{seed}:{frame_idx}".encode("ascii")
    noise_seed = int.from_bytes(hashlib.sha256(key_bytes).digest()[:8], "little") % (2 ** 63)
    rng = mx.random.key(noise_seed)
    return mx.random.normal(shape, dtype=mx.float32, key=rng)


class ViduS3DenseRefinerMLX(nn.Module):
    """Learned 2x latent upscaler followed by single-step t=0.5 diffusion refinement."""

    def __init__(
        self,
        config: dict[str, Any],
        *,
        task: str = "editing",
        dtype: mx.Dtype = mx.bfloat16,
    ):
        super().__init__()
        if task not in ("avatar", "editing"):
            raise ValueError(f"Unknown task: {task!r}")
        avatar = task == "avatar"
        self.task = task
        self.dtype = dtype
        hidden = int(config["hidden_size"])
        heads = int(config["num_attention_heads"])
        depth = int(config["num_layers"])
        ffn = int(config["ffn_hidden_size"])
        channels = int(config["video_channels"])
        self.num_heads = heads
        self.head_dim = hidden // heads
        self.channels = channels
        self.dac_channels = int(config["dac_channels"]) if avatar else 0
        self.rope_interpolate_factor = float(config["rope_interpolate_factor"]) if avatar else 1.0

        self.patch_embed = [nn.Linear(channels, hidden, bias=True), RMSNorm(hidden)]
        self.a_embed = [nn.Linear(self.dac_channels, hidden, bias=True), RMSNorm(hidden)] if avatar else None
        self.timestep_embed = TimestepEmbedding(hidden, fp32_silu=False)
        self.vidu_blocks = [RefinerBlock(hidden, heads, ffn, avatar=avatar) for _ in range(depth)]
        self.final_layer = RefinerFinalLayer(hidden, channels)
        self.upscaler = LatentUpscaler(
            channels, int(config["upscaler_channels"]), int(config["upscaler_blocks"])
        )
        self._pos_cache: dict[tuple[int, int, int, int], tuple[mx.array | int, RotaryPhases, RotaryPhases | None]] = {}
        self.reset()

    def precompute_adaln(self) -> None:
        if self.timestep_embed is None:
            return
        embeddings = tuple(self.timestep_embed(mx.array([t], dtype=self.dtype)) for t in (0.0, 0.5))
        for block in self.vidu_blocks:
            block.precompute_adaln(embeddings)
        self.final_layer.precompute_adaln(embeddings)
        mx.eval(*[b.x_modulation for b in self.vidu_blocks], self.final_layer.scale)
        self.timestep_embed = None

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        *,
        task: str = "editing",
        dtype: mx.Dtype = mx.bfloat16,
        dequantize_on_load: bool = True,
    ) -> ViduS3DenseRefinerMLX:
        model_dir = Path(model_dir)
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        mlx_meta_path = model_dir / "mlx_config.json"
        mlx_meta = json.loads(mlx_meta_path.read_text(encoding="utf-8")) if mlx_meta_path.exists() else {}

        model = cls(config, task=task, dtype=dtype)
        index_path = model_dir / "model.safetensors.index.json"
        weights: dict[str, mx.array] = {}
        if index_path.exists():
            wm = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
            for shard in sorted(set(wm.values())):
                weights.update(mx.load(str(model_dir / shard)))
        else:
            weights = mx.load(str(model_dir / "model.safetensors"))

        bits = mlx_meta.get("bits")
        group_size = int(mlx_meta.get("group_size", 64))
        if bits is not None and dequantize_on_load:
            bits_i = int(bits)
            eval_buf: list[mx.array] = []
            prefixes = [k[:-7] for k in list(weights.keys()) if k.endswith(".scales")]
            for p in prefixes:
                w = weights.pop(f"{p}.weight")
                s = weights.pop(f"{p}.scales")
                b = weights.pop(f"{p}.biases")
                dq = mx.dequantize(w, s, b, group_size=group_size, bits=bits_i).astype(dtype)
                weights[f"{p}.weight"] = dq
                eval_buf.append(dq)
                if len(eval_buf) >= 8:
                    mx.eval(*eval_buf)
                    eval_buf.clear()
            if eval_buf:
                mx.eval(*eval_buf)
                eval_buf.clear()

        if bits is not None:
            weight_keys = set(weights.keys())
            if any(k.endswith(".scales") for k in weight_keys):
                nn.quantize(
                    model,
                    group_size=group_size,
                    bits=int(bits),
                    class_predicate=lambda p, m: isinstance(m, nn.Linear) and f"{p}.scales" in weight_keys,
                )

        precomputed = bool(mlx_meta.get("precomputed_adaln", False))
        if precomputed:
            hidden = int(config["hidden_size"])
            model.timestep_embed = None
            for b in model.vidu_blocks:
                b.x_adamod = None
                b.x_modulation = mx.zeros((2, 4, hidden), dtype=mx.float32)
            model.final_layer.adaln_modulation = None
            model.final_layer.scale = mx.zeros((2, hidden), dtype=mx.float32)

        casted = {}
        for k, v in weights.items():
            if k.startswith("upscaler.") or k.endswith(".x_modulation") or k == "final_layer.scale":
                casted[k] = v.astype(mx.float32) if v.dtype in (mx.float16, mx.bfloat16, mx.float32) else v
            elif v.dtype in (mx.float32, mx.float16, mx.bfloat16) and not k.endswith(".scales") and not k.endswith(".biases"):
                casted[k] = v.astype(dtype)
            else:
                casted[k] = v

        model.load_weights(list(casted.items()), strict=True)
        if not precomputed:
            model.precompute_adaln()
        mx.eval(model.parameters())
        return model

    def reset(self) -> None:
        self.previous_lr: mx.array | None = None
        self.dac_tail: mx.array | None = None
        self.next_start = 0

    def _run_patch_embed(self, x: mx.array) -> mx.array:
        for mod in self.patch_embed:
            x = mod(x)
        return x

    def _run_audio_embed(self, x: mx.array) -> mx.array:
        assert self.a_embed is not None
        for mod in self.a_embed:
            x = mod(x)
        return x

    def prepare_positions(
        self, state: mx.array, audio_ref: mx.array | None
    ) -> tuple[mx.array | int, RotaryPhases, RotaryPhases | None]:
        _, _, frames, height, width = state.shape
        avatar = self.task == "avatar"
        audio_len = int(audio_ref.shape[-1]) if (avatar and audio_ref is not None) else -1
        cache_key = (frames, height, width, audio_len)
        cached = self._pos_cache.get(cache_key)
        if cached is not None:
            return cached

        video_rope = video_rotary(((frames, height, width),), 0, self.head_dim, mode="exp")
        if not avatar and frames == 1:
            selector: mx.array | int = 1
        else:
            selector = (mx.arange(frames, dtype=mx.int32) >= (1 if avatar else frames - 1)).astype(mx.int32)
        audio_rope = None
        if avatar and audio_ref is not None:
            audio_rope = temporal_rotary(
                0,
                audio_ref.shape[-1],
                self.head_dim // 4,
                mode="exp",
                interpolation=self.rope_interpolate_factor,
            )
        to_eval = [video_rope.cos, video_rope.sin]
        if isinstance(selector, mx.array):
            to_eval.append(selector)
        if audio_rope is not None:
            to_eval.extend([audio_rope.cos, audio_rope.sin])
        mx.eval(*to_eval)
        res = (selector, video_rope, audio_rope)
        self._pos_cache[cache_key] = res
        return res

    def forward_with_positions(
        self,
        state: mx.array,
        audio_ref: mx.array | None,
        positions: tuple[mx.array | int, RotaryPhases, RotaryPhases | None],
    ) -> mx.array:
        batch, _, frames, height, width = state.shape
        selector, video_rope, audio_rope = positions
        # [B, C, T, H, W] -> [B, T*H*W, C]
        video = state.transpose(0, 2, 3, 4, 1).reshape(batch, frames * height * width, -1).astype(self.dtype)
        video = self._run_patch_embed(video)
        audio = None
        if self.task == "avatar" and audio_ref is not None:
            audio = audio_ref.transpose(0, 2, 1).astype(self.dtype)
            audio = self._run_audio_embed(audio)
        for block in self.vidu_blocks:
            video, audio = block(video, audio, selector, video_rope, audio_rope)
        velocity = self.final_layer(video, selector)  # [B, T*H*W, C]
        return velocity.reshape(batch, frames, height, width, -1).transpose(0, 4, 1, 2, 3).astype(mx.float32)

    def infer(
        self,
        request: ViduS3EditingRefinerRequest | ViduS3AvatarRefinerRequest,
        *,
        noise_fn: Callable[[int, tuple[int, ...]], mx.array] | None = None,
    ) -> ViduS3RefinerOutput:
        avatar = self.task == "avatar"
        video = request.video_latent
        if video.ndim != 5 or video.shape[:2] != (1, self.channels):
            raise ValueError(f"video_latent must have shape [1,{self.channels},T,h,w], got {video.shape}")
        frames, height, width = video.shape[2:]
        previous = self.previous_lr
        first = previous is None
        start, seed = request.latent_start, request.seed
        if start != self.next_start:
            raise ValueError(f"Expected latent_start={self.next_start}, got {start!r}")
        if avatar:
            body = frames - int(first)
            if not 1 <= body <= 3:
                raise ValueError("Avatar needs LR head + 1-3 body frames on first call")
        elif frames != 1:
            raise ValueError("Editing requires one LR frame per call")

        reference = request.reference_latent
        prefix = int(avatar or not first)
        if prefix:
            expected_shape = (1, self.channels, 1, 2 * height, 2 * width)
            if reference is None or reference.shape != expected_shape:
                raise ValueError(f"{self.task} refiner requires HR reference_latent shaped {expected_shape}")
        elif reference is not None:
            raise ValueError("First Editing chunk must have reference_latent=None")

        audio = None
        dac = None
        if avatar:
            assert isinstance(request, ViduS3AvatarRefinerRequest)
            dac = request.audio_ref
            if dac is None:
                raise ValueError("Avatar requires audio_ref")
            dac = dac.astype(self.dtype)
            audio = dac if self.dac_tail is None else mx.concatenate([self.dac_tail, dac], axis=-1)

        video_f = video.astype(mx.float32)
        window = video_f if first else mx.concatenate([previous, video_f], axis=2)
        first_new = start + int(avatar and first)

        state = self.upscaler(window)
        if reference is not None:
            ref_f = reference.astype(mx.float32)
            state = mx.concatenate([ref_f, state[:, :, 1:, :, :]], axis=2)

        new_frames = []
        for offset in range(state.shape[2] - prefix):
            frame_idx = first_new + offset
            frame = state[0, :, prefix + offset]
            if noise_fn is not None:
                noise = noise_fn(frame_idx, frame.shape).astype(mx.float32)
            else:
                noise = _sha256_frame_noise(seed, frame_idx, frame.shape)
            new_frames.append((0.5 * frame + 0.5 * noise)[None, :, None, :, :])

        new_noisy = new_frames[0] if len(new_frames) == 1 else mx.concatenate(new_frames, axis=2)
        if prefix > 0:
            state = mx.concatenate([state[:, :, :prefix, :, :], new_noisy], axis=2)
        else:
            state = new_noisy

        positions = self.prepare_positions(state, audio)
        velocity = self.forward_with_positions(state, audio, positions)
        refined_new = new_noisy - 0.5 * velocity[:, :, prefix:, :, :]

        out = mx.concatenate([state[:, :, :prefix, :, :], refined_new], axis=2) if (avatar and first) else refined_new
        mx.eval(out)
        self.previous_lr = video_f[:, :, -1:, :, :]
        self.dac_tail = None if dac is None else dac[:, :, -2:]
        self.next_start = start + frames
        return ViduS3RefinerOutput(out)
