"""MLX implementation of Vidu S3 Dense Backbone (Editing Mini + Avatar Mini core)."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import mlx.core as mx
import mlx.nn as nn

from ..ops.layers import AdaLN, CaptionEmbedding, GatedMLP, RMSNorm, TimestepEmbedding, sdpa_thd
from ..ops.rope import RotaryPhases, apply_rotary, temporal_rotary, video_rotary
from .types import ViduS3AvatarBackboneRequest, ViduS3BackboneOutput, ViduS3EditingBackboneRequest

HEAD_AUDIO, BODY_AUDIO, BODY_FRAMES = 8, 25, 3


class KV(NamedTuple):
    key: mx.array
    value: mx.array


class ChunkKV(NamedTuple):
    video: list[KV]
    audio: list[KV]


class Conditions(NamedTuple):
    reference: KV | None
    audio: KV
    caption: KV


class EditingConditions(NamedTuple):
    reference: KV
    caption: KV


class EditingPositions(NamedTuple):
    video: RotaryPhases
    window_video: RotaryPhases
    source_segment: RotaryPhases
    sink_chunks: int


class EditingStepLayerCache(NamedTuple):
    prefix_k: mx.array
    prefix_v: mx.array
    source_kv: KV


def _history_parts_editing(history: list[KV], pos: EditingPositions) -> tuple[list[mx.array], list[mx.array]]:
    keys = [kv.key for kv in history[: pos.sink_chunks]]
    values = [kv.value for kv in history[: pos.sink_chunks]]
    window = history[pos.sink_chunks :]
    if window:
        keys.append(apply_rotary(mx.concatenate([kv.key for kv in window], axis=0), pos.window_video))
        values.append(mx.concatenate([kv.value for kv in window], axis=0))
    return keys, values


class DenseAttention(nn.Module):
    def __init__(
        self,
        hidden: int,
        heads: int,
        *,
        avatar: bool,
        last: bool,
        reference_embeddings: int = 0,
    ):
        super().__init__()
        self.heads = heads
        self.head_dim = hidden // heads
        self.avatar = avatar
        self.x_qkv = nn.Linear(hidden, 3 * hidden, bias=False)
        if avatar:
            self.a_qkv = nn.Linear(hidden, 3 * hidden, bias=False)
        self.c_qkv = nn.Linear(hidden, 3 * hidden, bias=False)
        self.q_layernorm = RMSNorm(self.head_dim)
        self.k_layernorm = RMSNorm(self.head_dim)
        if avatar:
            self.a_q_layernorm = RMSNorm(self.head_dim)
            self.a_k_layernorm = RMSNorm(self.head_dim)
        self.c_q_layernorm = RMSNorm(self.head_dim)
        self.c_k_layernorm = RMSNorm(self.head_dim)
        self.x_proj = nn.Linear(hidden, hidden, bias=False)
        if avatar:
            self.a_proj = nn.Linear(hidden, hidden, bias=False)
        self.c_proj = None if last else nn.Linear(hidden, hidden, bias=False)
        self.r_embed = nn.Embedding(reference_embeddings, self.head_dim) if reference_embeddings else None

    def _split_qkv(self, projected: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        t = projected.shape[0]
        qkv = projected.reshape(t, self.heads, 3, self.head_dim)
        return qkv[:, :, 0, :], qkv[:, :, 1, :], qkv[:, :, 2, :]

    def prepare_conditions(
        self,
        caption: mx.array,
        audio: mx.array,
        reference: mx.array | None,
        history: list[KV],
        audio_rope: RotaryPhases,
        history_rope: RotaryPhases,
        ref_rope: RotaryPhases | None,
        reference_ids: mx.array,
    ) -> tuple[mx.array | None, mx.array, mx.array | None, Conditions, KV]:
        cq, ck, cv = self._split_qkv(self.c_qkv(caption))
        cq, ck = self.c_q_layernorm(cq), self.c_k_layernorm(ck)
        caption_out = None
        if self.c_proj is not None:
            out = sdpa_thd(cq, ck, cv)
            caption_out = self.c_proj(out.reshape(out.shape[0], -1))

        aq, ak, av = self._split_qkv(self.a_qkv(audio))
        aq, ak = self.a_q_layernorm(aq), self.a_k_layernorm(ak)
        raw_audio = KV(ak, av)
        aq = apply_rotary(aq, audio_rope)
        ak = apply_rotary(ak, audio_rope)
        audio_kv = KV(ak, av)

        keys: list[mx.array] = []
        values: list[mx.array] = []
        if history:
            hk = mx.concatenate([kv.key for kv in history], axis=0)
            hv = mx.concatenate([kv.value for kv in history], axis=0)
            keys.append(apply_rotary(hk, history_rope))
            values.append(hv)
        keys.extend([ak, ck])
        values.extend([av, cv])
        out = sdpa_thd(aq, mx.concatenate(keys, axis=0), mx.concatenate(values, axis=0))
        audio_out = self.a_proj(out.reshape(out.shape[0], -1))

        reference_out = None
        ref_kv = None
        if reference is not None and ref_rope is not None:
            rq, rk, rv = self._split_qkv(self.x_qkv(reference))
            rq = apply_rotary(self.q_layernorm(rq), ref_rope)
            rk = apply_rotary(self.k_layernorm(rk), ref_rope)
            if self.r_embed is not None:
                identity = self.r_embed(reference_ids)[:, None, :]
                rq = rq + identity
                rk = rk + identity
            ref_kv = KV(rk, rv)
            out = sdpa_thd(rq, rk, rv)
            reference_out = self.x_proj(out.reshape(out.shape[0], -1))

        return caption_out, audio_out, reference_out, Conditions(ref_kv, audio_kv, KV(ck, cv)), raw_audio

    def forward_avatar(
        self,
        video: mx.array,
        conditions: Conditions,
        history: list[KV],
        video_rope: RotaryPhases,
        history_rope: RotaryPhases,
    ) -> tuple[mx.array, KV]:
        q, k, v = self._split_qkv(self.x_qkv(video))
        q, k = self.q_layernorm(q), self.k_layernorm(k)
        current = KV(k, v)
        q = apply_rotary(q, video_rope)
        k = apply_rotary(k, video_rope)
        identity = None if self.r_embed is None else self.r_embed.weight[0]
        if identity is not None:
            q = q + identity
            k = k + identity

        keys: list[mx.array] = []
        values: list[mx.array] = []
        if conditions.reference is not None:
            keys.append(conditions.reference.key)
            values.append(conditions.reference.value)
        if history:
            hk = apply_rotary(mx.concatenate([kv.key for kv in history], axis=0), history_rope)
            hv = mx.concatenate([kv.value for kv in history], axis=0)
            if identity is not None:
                hk = hk + identity
            keys.append(hk)
            values.append(hv)
        keys.extend([k, conditions.audio.key, conditions.caption.key])
        values.extend([v, conditions.audio.value, conditions.caption.value])
        out = sdpa_thd(q, mx.concatenate(keys, axis=0), mx.concatenate(values, axis=0))
        return self.x_proj(out.reshape(out.shape[0], -1)), current

    def prefill_editing(
        self,
        reference: mx.array,
        caption: mx.array,
        reference_rope: RotaryPhases,
        reference_segment: RotaryPhases,
    ) -> tuple[mx.array, mx.array | None, EditingConditions]:
        rq, rk, rv = self._split_qkv(self.x_qkv(reference))
        rq = apply_rotary(self.q_layernorm(rq), reference_rope)
        rk = apply_rotary(self.k_layernorm(rk), reference_rope)
        rq = apply_rotary(rq, reference_segment, low_precision=True)
        rk = apply_rotary(rk, reference_segment, low_precision=True)

        cq, ck, cv = self._split_qkv(self.c_qkv(caption))
        cq, ck = self.c_q_layernorm(cq), self.c_k_layernorm(ck)

        out = sdpa_thd(rq, mx.concatenate([rk, ck], axis=0), mx.concatenate([rv, cv], axis=0))
        reference_out = self.x_proj(out.reshape(out.shape[0], -1))
        caption_out = None
        if self.c_proj is not None:
            out_c = sdpa_thd(cq, ck, cv)
            caption_out = self.c_proj(out_c.reshape(out_c.shape[0], -1))

        return reference_out, caption_out, EditingConditions(KV(rk, rv), KV(ck, cv))

    def forward_editing(
        self,
        target: mx.array,
        source: mx.array,
        conditions: EditingConditions,
        history: list[KV],
        pos: EditingPositions,
        *,
        cache_sink: bool,
    ) -> tuple[mx.array, mx.array, KV]:
        xq, xk, xv = self._split_qkv(self.x_qkv(target))
        xq, xk = self.q_layernorm(xq), self.k_layernorm(xk)
        raw_video = KV(xk, xv)
        xq = apply_rotary(xq, pos.video)
        xk = apply_rotary(xk, pos.video)

        nq, nk, nv = self._split_qkv(self.x_qkv(source))
        nq = apply_rotary(self.q_layernorm(nq), pos.video)
        nk = apply_rotary(self.k_layernorm(nk), pos.video)
        nq = apply_rotary(nq, pos.source_segment, low_precision=True)
        nk = apply_rotary(nk, pos.source_segment, low_precision=True)

        keys, values = _history_parts_editing(history, pos)
        keys.extend([conditions.reference.key, conditions.caption.key, xk, nk])
        values.extend([conditions.reference.value, conditions.caption.value, xv, nv])
        out = sdpa_thd(xq, mx.concatenate(keys, axis=0), mx.concatenate(values, axis=0))
        target_out = self.x_proj(out.reshape(out.shape[0], -1))

        out_src = sdpa_thd(nq, nk, nv)
        source_out = self.x_proj(out_src.reshape(out_src.shape[0], -1))

        current_video = KV(xk, xv) if cache_sink else raw_video
        return target_out, source_out, current_video

    def forward_editing_cached(
        self,
        target: mx.array,
        source: mx.array | None,
        conditions: EditingConditions,
        history: list[KV],
        pos: EditingPositions,
        *,
        cache_sink: bool,
        step_cache: EditingStepLayerCache | None = None,
        need_source_out: bool = True,
    ) -> tuple[mx.array, mx.array | None, KV, EditingStepLayerCache]:
        if step_cache is None:
            assert source is not None
            n_t = target.shape[0]
            qkv_both = self.x_qkv(mx.concatenate([target, source], axis=0))
            bq, bk, bv = self._split_qkv(qkv_both)
            xq, nq = bq[:n_t], bq[n_t:]
            xk, nk = bk[:n_t], bk[n_t:]
            xv, nv = bv[:n_t], bv[n_t:]

            xq, xk = self.q_layernorm(xq), self.k_layernorm(xk)
            raw_video = KV(xk, xv)
            xq = apply_rotary(xq, pos.video)
            xk = apply_rotary(xk, pos.video)

            nq = apply_rotary(self.q_layernorm(nq), pos.video)
            nk = apply_rotary(self.k_layernorm(nk), pos.video)
            nq = apply_rotary(nq, pos.source_segment, low_precision=True)
            nk = apply_rotary(nk, pos.source_segment, low_precision=True)

            keys, values = _history_parts_editing(history, pos)
            keys.extend([conditions.reference.key, conditions.caption.key])
            values.extend([conditions.reference.value, conditions.caption.value])
            prefix_k = mx.concatenate(keys, axis=0)
            prefix_v = mx.concatenate(values, axis=0)
            layer_cache = EditingStepLayerCache(prefix_k, prefix_v, KV(nk, nv))

            out = sdpa_thd(
                xq,
                mx.concatenate([prefix_k, xk, nk], axis=0),
                mx.concatenate([prefix_v, xv, nv], axis=0),
            )
            target_out = self.x_proj(out.reshape(out.shape[0], -1))

            source_out: mx.array | None = None
            if need_source_out:
                out_src = sdpa_thd(nq, nk, nv)
                source_out = self.x_proj(out_src.reshape(out_src.shape[0], -1))

            current_video = KV(xk, xv) if cache_sink else raw_video
            return target_out, source_out, current_video, layer_cache

        xq, xk, xv = self._split_qkv(self.x_qkv(target))
        xq, xk = self.q_layernorm(xq), self.k_layernorm(xk)
        raw_video = KV(xk, xv)
        xq = apply_rotary(xq, pos.video)
        xk = apply_rotary(xk, pos.video)

        out = sdpa_thd(
            xq,
            mx.concatenate([step_cache.prefix_k, xk, step_cache.source_kv.key], axis=0),
            mx.concatenate([step_cache.prefix_v, xv, step_cache.source_kv.value], axis=0),
        )
        target_out = self.x_proj(out.reshape(out.shape[0], -1))
        current_video = KV(xk, xv) if cache_sink else raw_video
        return target_out, None, current_video, step_cache


class DenseBlock(nn.Module):
    def __init__(
        self,
        hidden: int,
        heads: int,
        ffn: int,
        *,
        avatar: bool,
        last: bool,
        reference_embeddings: int = 0,
    ):
        super().__init__()
        self.avatar = avatar
        self.last = last
        self.self_attention = DenseAttention(
            hidden, heads, avatar=avatar, last=last, reference_embeddings=reference_embeddings
        )
        self.x_adamod = AdaLN(hidden, fp32_silu=avatar)
        if avatar:
            self.a_adamod = AdaLN(hidden, fp32_silu=avatar)
        self.c_adamod = AdaLN(hidden, fp32_silu=avatar)
        self.x_mlp = GatedMLP(hidden, ffn)
        if avatar:
            self.a_mlp = GatedMLP(hidden, ffn)
        self.c_mlp = None if last else GatedMLP(hidden, ffn)
        self.norm = RMSNorm(hidden, affine=False)
        self.x_modulation: mx.array | None = None
        self.a_modulation: mx.array | None = None
        self.c_modulation: mx.array | None = None

    def precompute_adaln(self, embeddings: tuple[mx.array, ...]) -> None:
        self.x_modulation = mx.stack([mx.concatenate(self.x_adamod(t), axis=0) for t in embeddings], axis=0)
        if self.avatar:
            self.a_modulation = mx.concatenate(self.a_adamod(embeddings[0]), axis=0)
            self.a_adamod = None
        self.c_modulation = mx.concatenate(self.c_adamod(embeddings[0]), axis=0)
        self.x_adamod = None
        self.c_adamod = None

    def prepare_conditions(
        self,
        caption: mx.array,
        audio: mx.array,
        reference: mx.array | None,
        history: list[KV],
        audio_rope: RotaryPhases,
        history_rope: RotaryPhases,
        ref_rope: RotaryPhases | None,
        reference_ids: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array | None, Conditions, KV]:
        cs, cg, cms, cmg = self.c_modulation[0], self.c_modulation[1], self.c_modulation[2], self.c_modulation[3]
        aas, ag, ams, amg = self.a_modulation[0], self.a_modulation[1], self.a_modulation[2], self.a_modulation[3]
        reference_input = None
        if reference is not None:
            rs, rg, rms, rmg = self.x_modulation[0][0], self.x_modulation[0][1], self.x_modulation[0][2], self.x_modulation[0][3]
            reference_input = self.norm(reference) * rs

        cx, ax, rx, conditions, raw_audio = self.self_attention.prepare_conditions(
            self.norm(caption) * cs,
            self.norm(audio) * aas,
            reference_input,
            history,
            audio_rope,
            history_rope,
            ref_rope,
            reference_ids,
        )
        if self.c_mlp is not None and cx is not None:
            caption = caption + self.norm(cx) * cg
            caption = caption + self.norm(self.c_mlp(self.norm(caption) * cms)) * cmg
        audio = audio + self.norm(ax) * ag
        audio = audio + self.norm(self.a_mlp(self.norm(audio) * ams)) * amg
        if reference is not None and rx is not None:
            reference = reference + self.norm(rx) * rg
            reference = reference + self.norm(self.x_mlp(self.norm(reference) * rms)) * rmg
        return caption, audio, reference, conditions, raw_audio

    def forward_avatar(
        self,
        video: mx.array,
        step: int,
        conditions: Conditions,
        history: list[KV],
        video_rope: RotaryPhases,
        history_rope: RotaryPhases,
    ) -> tuple[mx.array, KV]:
        mod = self.x_modulation[step]
        scale, gate, mlp_scale, mlp_gate = mod[0], mod[1], mod[2], mod[3]
        attended, kv = self.self_attention.forward_avatar(
            self.norm(video) * scale, conditions, history, video_rope, history_rope
        )
        video = video + self.norm(attended) * gate
        video = video + self.norm(self.x_mlp(self.norm(video) * mlp_scale)) * mlp_gate
        return video, kv

    def prefill_editing(
        self,
        reference: mx.array,
        caption: mx.array,
        reference_rope: RotaryPhases,
        reference_segment: RotaryPhases,
    ) -> tuple[mx.array, mx.array, EditingConditions]:
        xm = self.x_modulation[0]
        cm = self.c_modulation
        rs, rg, rms, rmg = xm[0], xm[1], xm[2], xm[3]
        cs, cg, cms, cmg = cm[0], cm[1], cm[2], cm[3]
        rx, cx, conditions = self.self_attention.prefill_editing(
            self.norm(reference) * rs,
            self.norm(caption) * cs,
            reference_rope,
            reference_segment,
        )
        reference = reference + self.norm(rx) * rg
        reference = reference + self.norm(self.x_mlp(self.norm(reference) * rms)) * rmg
        if self.c_mlp is not None and cx is not None:
            caption = caption + self.norm(cx) * cg
            caption = caption + self.norm(self.c_mlp(self.norm(caption) * cms)) * cmg
        return reference, caption, conditions

    def forward_editing(
        self,
        target: mx.array,
        source: mx.array,
        step: int,
        conditions: EditingConditions,
        history: list[KV],
        pos: EditingPositions,
        *,
        cache_sink: bool,
    ) -> tuple[mx.array, mx.array, KV]:
        xm = self.x_modulation[step]
        nm = self.x_modulation[0]
        xs, xg, xms, xmg = xm[0], xm[1], xm[2], xm[3]
        ns, ng, nms, nmg = nm[0], nm[1], nm[2], nm[3]
        vx, nx, video_kv = self.self_attention.forward_editing(
            self.norm(target) * xs,
            self.norm(source) * ns,
            conditions,
            history,
            pos,
            cache_sink=cache_sink,
        )
        target = target + self.norm(vx) * xg
        source = source + self.norm(nx) * ng
        target_in = self.norm(target) * xms
        source_in = self.norm(source) * nms
        n_target = target_in.shape[0]
        mlp_out = self.x_mlp(mx.concatenate([target_in, source_in], axis=0))
        target_out, source_out = mlp_out[:n_target], mlp_out[n_target:]
        target = target + self.norm(target_out) * xmg
        source = source + self.norm(source_out) * nmg
        return target, source, video_kv

    def forward_editing_cached(
        self,
        target: mx.array,
        source: mx.array | None,
        step: int,
        conditions: EditingConditions,
        history: list[KV],
        pos: EditingPositions,
        *,
        cache_sink: bool,
        step_cache: EditingStepLayerCache | None = None,
    ) -> tuple[mx.array, mx.array | None, KV, EditingStepLayerCache]:
        xm = self.x_modulation[step]
        nm = self.x_modulation[0]
        xs, xg, xms, xmg = xm[0], xm[1], xm[2], xm[3]
        target_in = self.norm(target) * xs
        need_source = step_cache is None and not self.last
        source_in = None if step_cache is not None or source is None else self.norm(source) * nm[0]

        vx, nx, video_kv, new_cache = self.self_attention.forward_editing_cached(
            target_in,
            source_in,
            conditions,
            history,
            pos,
            cache_sink=cache_sink,
            step_cache=step_cache,
            need_source_out=need_source,
        )
        target = target + self.norm(vx) * xg
        target_mlp_in = self.norm(target) * xms
        if need_source and source is not None and nx is not None:
            ng, nms, nmg = nm[1], nm[2], nm[3]
            source = source + self.norm(nx) * ng
            source_mlp_in = self.norm(source) * nms
            n_target = target_mlp_in.shape[0]
            mlp_out = self.x_mlp(mx.concatenate([target_mlp_in, source_mlp_in], axis=0))
            target_out, source_out = mlp_out[:n_target], mlp_out[n_target:]
            target = target + self.norm(target_out) * xmg
            source = source + self.norm(source_out) * nmg
        else:
            target = target + self.norm(self.x_mlp(target_mlp_in)) * xmg
            source = None
        return target, source, video_kv, new_cache


class FinalLayer(nn.Module):
    def __init__(self, hidden: int, video_channels: int):
        super().__init__()
        self.adaln_modulation = [_SiLUModule(), nn.Linear(hidden, hidden, bias=True)]
        self.linear = nn.Linear(hidden, video_channels, bias=True)
        self.norm = RMSNorm(hidden, affine=False)
        self.scale: mx.array | None = None

    def precompute_adaln(self, embeddings: tuple[mx.array, ...]) -> None:
        scales: list[mx.array] = []
        for t in embeddings:
            h = t
            for layer in self.adaln_modulation:
                h = layer(h)
            scales.append(1.0 + h)
        self.scale = mx.concatenate(scales, axis=0)
        self.adaln_modulation = None

    def __call__(self, video: mx.array, step: int) -> mx.array:
        return self.linear(self.norm(video) * self.scale[step])


class _SiLUModule(nn.Module):
    def __call__(self, x: mx.array) -> mx.array:
        return nn.silu(x)


class ViduS3DenseBackboneMLX(nn.Module):
    """Vidu S3 Mini Dense Backbone (Editing & Avatar) on Apple Silicon MLX."""

    def __init__(
        self,
        config: dict[str, Any],
        *,
        task: str = "editing",
        dtype: mx.Dtype = mx.bfloat16,
        timesteps: Sequence[float] | None = None,
        sink_frame_num: int | None = None,
        kv_cache_max_frames: int | None = None,
        i0_renoise_t: float = 0.0,
        sink_clean: bool | None = None,
    ):
        super().__init__()
        if task not in ("avatar", "editing"):
            raise ValueError(f"Unknown task: {task!r}")
        avatar = task == "avatar"
        self.task = task
        self.dtype = dtype
        self.i0_renoise_t = float(i0_renoise_t) if avatar else 0.0
        self.sink_clean = avatar if sink_clean is None else bool(sink_clean)

        if timesteps is None:
            timesteps = (0.0, 0.75, 0.953125, 1.0) if avatar else (0.0, 0.75, 1.0)
        self.timesteps = tuple(float(t) for t in timesteps)

        sink_frame_num = (4 if avatar else 1) if sink_frame_num is None else sink_frame_num
        kv_cache_max_frames = (19 if avatar else 7) if kv_cache_max_frames is None else kv_cache_max_frames
        chunk_frames = BODY_FRAMES if avatar else 1
        self.sink_chunks = 1 + (sink_frame_num - 1) // chunk_frames
        self.window_chunks = (kv_cache_max_frames - sink_frame_num) // chunk_frames

        hidden = int(config["hidden_size"])
        heads = int(config["num_attention_heads"])
        depth = int(config["num_layers"])
        ffn = int(config["ffn_hidden_size"])
        channels = int(config["video_channels"])
        self.hidden_size = hidden
        self.num_heads = heads
        self.head_dim = hidden // heads
        self.channels = channels
        self.depth = depth

        reference_embeddings = 0
        if avatar:
            self.dac_channels = int(config["dac_channels"])
            self.speech_channels = int(config["speech_channels"])
            reference_embeddings = int(config.get("reference_embeddings", 0))
            self.rope_interpolate_factor = float(config["rope_interpolate_factor"])
        else:
            self.dac_channels = 0
            self.speech_channels = 0
            self.rope_interpolate_factor = 1.0

        self.patch_embed = [nn.Linear(channels, hidden, bias=True), RMSNorm(hidden)]
        if avatar:
            self.a_embed = [
                nn.Linear(self.dac_channels + self.speech_channels, hidden, bias=True),
                RMSNorm(hidden),
            ]
        self.c_embed = CaptionEmbedding(int(config["text_dim"]), hidden, int(config["caption_length"]))
        self.timestep_embed = TimestepEmbedding(hidden, fp32_silu=avatar)
        self.vidu_blocks = [
            DenseBlock(
                hidden,
                heads,
                ffn,
                avatar=avatar,
                last=(i == depth - 1),
                reference_embeddings=reference_embeddings,
            )
            for i in range(depth)
        ]
        self.final_layer = FinalLayer(hidden, channels)
        self.reset()

    def precompute_adaln(self) -> None:
        if self.timestep_embed is None:
            return
        schedule = (*self.timesteps, self.i0_renoise_t) if self.i0_renoise_t else self.timesteps
        embeddings = tuple(self.timestep_embed(mx.array([t], dtype=self.dtype)) for t in schedule)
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
        sink_frame_num: int | None = None,
        kv_cache_max_frames: int | None = None,
        dequantize_on_load: bool = True,
    ) -> ViduS3DenseBackboneMLX:
        model_dir = Path(model_dir)
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        mlx_meta_path = model_dir / "mlx_config.json"
        mlx_meta = json.loads(mlx_meta_path.read_text(encoding="utf-8")) if mlx_meta_path.exists() else {}

        model = cls(
            config,
            task=task,
            dtype=dtype,
            sink_frame_num=sink_frame_num,
            kv_cache_max_frames=kv_cache_max_frames,
        )

        index_path = model_dir / "model.safetensors.index.json"
        weights: dict[str, mx.array] = {}
        if index_path.exists():
            wm = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
            for shard in sorted(set(wm.values())):
                weights.update(mx.load(str(model_dir / shard)))
        else:
            weights = mx.load(str(model_dir / "model.safetensors"))

        # Drop dormant audio keys if loading an Editing model.
        if task == "editing":
            weights = {
                k: v
                for k, v in weights.items()
                if not k.startswith("a_embed.")
                and ".a_adamod." not in k
                and ".a_mlp." not in k
                and ".a_qkv." not in k
                and ".a_proj." not in k
                and ".a_q_layernorm." not in k
                and ".a_k_layernorm." not in k
            }

        bits = mlx_meta.get("bits")
        group_size = int(mlx_meta.get("group_size", 64))
        if bits is not None and dequantize_on_load:
            bits_i = int(bits)
            eval_buf: list[mx.array] = []
            prefixes = [k[:-7] for k in list(weights.keys()) if k.endswith(".scales")]
            for p in prefixes:
                # For editing, keep caption-only layers quantized to save ~7 GiB RAM with zero runtime cost.
                if task == "editing" and not (p.endswith((".x_qkv", ".x_proj")) or ".x_mlp." in p):
                    continue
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
            model.timestep_embed = None
            for b in model.vidu_blocks:
                b.x_adamod = None
                b.c_adamod = None
                b.x_modulation = mx.zeros((len(model.timesteps), 4, model.hidden_size), dtype=dtype)
                b.c_modulation = mx.zeros((4, model.hidden_size), dtype=dtype)
            model.final_layer.adaln_modulation = None
            model.final_layer.scale = mx.zeros((len(model.timesteps), model.hidden_size), dtype=dtype)

        casted = {}
        for k, v in weights.items():
            if v.dtype in (mx.float32, mx.float16, mx.bfloat16) and not k.endswith(".scales") and not k.endswith(".biases"):
                casted[k] = v.astype(dtype)
            else:
                casted[k] = v

        model.load_weights(list(casted.items()), strict=True)
        if not precomputed:
            model.precompute_adaln()
        mx.eval(model.parameters())
        return model

    def reset(self) -> None:
        self.cache: tuple[ChunkKV, ...] = ()
        self.editing_cache: tuple[list[KV], ...] = ()
        self.static_conditions: tuple[EditingConditions, ...] = ()
        self.chunk_index = 0
        self.grid: tuple[int, int] | None = None
        self.prompt: mx.array | None = None
        self.rng_key: mx.array | None = None

    def _run_patch_embed(self, x: mx.array) -> mx.array:
        for mod in self.patch_embed:
            x = mod(x)
        return x

    def _prepare_caption(self, request: ViduS3EditingBackboneRequest | ViduS3AvatarBackboneRequest, prefill: bool) -> mx.array:
        prompt, mask = request.prompt, request.prompt_mask
        if prompt is None:
            if not prefill and mask is None and self.prompt is not None:
                return self.prompt
            raise ValueError("Prompt required on prefill")
        if prompt.ndim == 3 and prompt.shape[0] == 1:
            prompt = prompt[0]
        if mask is not None:
            if mask.ndim == 2 and mask.shape[0] == 1:
                mask = mask[0]
            # Filter valid tokens on CPU index so dynamic length slicing works cleanly.
            import numpy as np
            keep_idx = np.flatnonzero(np.asarray(mask.astype(mx.bool_)))
            prompt = prompt[mx.array(keep_idx, dtype=mx.int32)]
        return prompt.astype(self.dtype)

    def _next_noise(
        self,
        shape: tuple[int, ...],
        noise_fn: Callable[[tuple[int, ...]], mx.array] | None = None,
    ) -> mx.array:
        if noise_fn is not None:
            return noise_fn(shape).astype(mx.float32)
        assert self.rng_key is not None
        self.rng_key, subkey = mx.random.split(self.rng_key)
        return mx.random.normal(shape, dtype=mx.float32, key=subkey)

    def editing_step(
        self,
        video: mx.array,
        source: mx.array | None,
        step: int,
        pos: EditingPositions,
        cache: tuple[list[KV], ...],
        *,
        cache_sink: bool,
        write: bool,
        step_caches: list[EditingStepLayerCache] | None = None,
    ) -> tuple[mx.array, list[KV], list[EditingStepLayerCache]]:
        video_h = self._run_patch_embed(video)
        source_h = self._run_patch_embed(source) if (step_caches is None and source is not None) else None
        saved: list[KV] = []
        new_caches: list[EditingStepLayerCache] = []
        for i, block in enumerate(self.vidu_blocks):
            layer_sc = None if step_caches is None else step_caches[i]
            video_h, source_h, video_kv, new_sc = block.forward_editing_cached(
                video_h,
                source_h,
                step,
                self.static_conditions[i],
                [part[i] for part in cache],
                pos,
                cache_sink=cache_sink,
                step_cache=layer_sc,
            )
            if write:
                saved.append(video_kv)
            if step_caches is None:
                new_caches.append(new_sc)
        return (
            self.final_layer(video_h, step).astype(mx.float32),
            saved,
            new_caches if step_caches is None else step_caches,
        )

    def infer_editing(
        self,
        request: ViduS3EditingBackboneRequest,
        *,
        noise_fn: Callable[[tuple[int, ...]], mx.array] | None = None,
    ) -> ViduS3BackboneOutput:
        prefill = request.mode == "prefill"
        chunk = 0 if prefill else self.chunk_index
        if not prefill and self.grid is None:
            raise RuntimeError("Mini Editing requires prefill before decode")

        source_lat = request.source_latent
        if source_lat.ndim != 5 or source_lat.shape[:2] != (1, self.channels):
            raise ValueError(f"source_latent must have shape [1,{self.channels},T,h,w], got {source_lat.shape}")
        source_frames, height, width = source_lat.shape[2:]
        grid = (height, width)
        if not prefill and grid != self.grid:
            raise ValueError("source_latent spatial size cannot change without reset")
        index = 0 if source_frames == 1 else chunk
        # [1, C, T, H, W] -> slice frame -> [C, H*W] -> [H*W, C]
        source = source_lat[0, :, index].reshape(self.channels, height * width).T.astype(self.dtype)

        if prefill:
            references = request.reference_latents
            if not 1 <= len(references) <= 2:
                raise ValueError("Mini Editing requires one or two reference latents on prefill")
            ref_grids = []
            ref_tokens_list = []
            for ref in references:
                if ref.ndim != 5 or ref.shape[:3] != (1, self.channels, 1):
                    raise ValueError(f"Reference must have shape [1,{self.channels},1,h,w], got {ref.shape}")
                ref_grids.append(tuple(int(d) for d in ref.shape[2:]))
                ref_tokens_list.append(ref[0, :, 0].reshape(self.channels, -1).T.astype(self.dtype))
            caption = self._prepare_caption(request, prefill=True)
            reference_rope = video_rotary(ref_grids, 0, self.head_dim, mode="pow", pinned=len(references) > 1)
            reference_segment = temporal_rotary(2, 1, self.head_dim, mode="pow", dtype=self.dtype)
            self.reset()
            self.rng_key = mx.random.key(int(request.seed))

            ref_cat = ref_tokens_list[0] if len(ref_tokens_list) == 1 else mx.concatenate(ref_tokens_list, axis=0)
            ref_h = self._run_patch_embed(ref_cat)
            cap_h = self.c_embed(caption)
            conditions: list[EditingConditions] = []
            for block in self.vidu_blocks:
                ref_h, cap_h, cond = block.prefill_editing(ref_h, cap_h, reference_rope, reference_segment)
                conditions.append(cond)
            mx.eval(*[t for c in conditions for t in (c.reference.key, c.reference.value, c.caption.key, c.caption.value)])
            self.static_conditions = tuple(conditions)

        cache = self.editing_cache
        sink_count = min(self.sink_chunks, len(cache))
        source_segment = temporal_rotary(1, 1, self.head_dim, mode="pow", dtype=self.dtype)
        pos = EditingPositions(
            video_rotary([(1, height, width)], len(cache), self.head_dim, mode="pow"),
            video_rotary([(len(cache) - sink_count, height, width)], sink_count, self.head_dim, mode="pow"),
            source_segment,
            sink_count,
        )

        video = self._next_noise((height * width, self.channels), noise_fn=noise_fn)
        current: list[KV] = []
        step_caches: list[EditingStepLayerCache] | None = None
        for step in range(len(self.timesteps) - 1, 0, -1):
            s, t = self.timesteps[step - 1], self.timesteps[step]
            velocity, current, step_caches = self.editing_step(
                video.astype(self.dtype),
                source if step_caches is None else None,
                step,
                pos,
                cache,
                cache_sink=(chunk < self.sink_chunks),
                write=(step == 1),
                step_caches=step_caches,
            )
            video = video + velocity * (s - t)
            if step > 1:
                mx.eval(
                    video,
                    *[
                        tensor
                        for sc in step_caches
                        for tensor in (sc.prefix_k, sc.prefix_v, sc.source_kv.key, sc.source_kv.value)
                    ],
                )

        step_caches = None
        mx.eval(video, *[t for kv in current for t in kv])
        cache = (*cache, current)
        if len(cache) > self.sink_chunks + self.window_chunks:
            cache = cache[: self.sink_chunks] + cache[-self.window_chunks :]
        self.editing_cache = cache
        self.chunk_index = chunk + 1
        self.grid = grid
        out = video.T.reshape(1, self.channels, 1, height, width)
        return ViduS3BackboneOutput(out)

    def infer(
        self,
        request: ViduS3EditingBackboneRequest | ViduS3AvatarBackboneRequest,
        *,
        noise_fn: Callable[[tuple[int, ...]], mx.array] | None = None,
    ) -> ViduS3BackboneOutput:
        if self.task == "editing":
            assert isinstance(request, ViduS3EditingBackboneRequest)
            return self.infer_editing(request, noise_fn=noise_fn)
        raise NotImplementedError("Avatar Mini Backbone infer() will be enabled in Phase 2")
