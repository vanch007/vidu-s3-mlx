"""MLX implementation of T5Gemma Encoder (encoder-only half of google/t5gemma-9b-9b-prefixlm-it)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from transformers import AutoTokenizer

from ..ops.quantize import maybe_quantize_module


@dataclass
class T5GemmaEncoderConfig:
    vocab_size: int = 256000
    hidden_size: int = 3584
    intermediate_size: int = 14336
    num_hidden_layers: int = 42
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 256
    query_pre_attn_scalar: int = 256
    attn_logit_softcapping: float | None = 50.0
    sliding_window: int = 4096
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    attention_bias: bool = False
    layer_types: tuple[str, ...] | None = None
    max_position_embeddings: int = 8192

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> T5GemmaEncoderConfig:
        enc = data.get("encoder", data)
        layer_types = enc.get("layer_types")
        return cls(
            vocab_size=int(enc.get("vocab_size", 256000)),
            hidden_size=int(enc.get("hidden_size", 3584)),
            intermediate_size=int(enc.get("intermediate_size", 14336)),
            num_hidden_layers=int(enc.get("num_hidden_layers", 42)),
            num_attention_heads=int(enc.get("num_attention_heads", 16)),
            num_key_value_heads=int(enc.get("num_key_value_heads", 8)),
            head_dim=int(enc.get("head_dim", 256)),
            query_pre_attn_scalar=int(enc.get("query_pre_attn_scalar", 256)),
            attn_logit_softcapping=enc.get("attn_logit_softcapping", 50.0),
            sliding_window=int(enc.get("sliding_window", 4096)),
            rms_norm_eps=float(enc.get("rms_norm_eps", 1e-6)),
            rope_theta=float(enc.get("rope_theta", 10000.0)),
            attention_bias=bool(enc.get("attention_bias", False)),
            layer_types=tuple(layer_types) if layer_types is not None else None,
            max_position_embeddings=int(enc.get("max_position_embeddings", 8192)),
        )


class T5GemmaRMSNorm(nn.Module):
    """Gemma-style RMSNorm: x_norm * (1.0 + weight)."""

    def __init__(self, dims: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = mx.zeros((dims,), dtype=mx.bfloat16)

    def __call__(self, x: mx.array) -> mx.array:
        x_f = x.astype(mx.float32)
        normed = x_f * mx.rsqrt(mx.mean(x_f * x_f, axis=-1, keepdims=True) + self.eps)
        out = normed * (1.0 + self.weight.astype(mx.float32))
        return out.astype(x.dtype)


def _compute_rope_tables(
    seq_len: int,
    head_dim: int,
    rope_theta: float,
    dtype: mx.Dtype,
) -> tuple[mx.array, mx.array]:
    half = head_dim // 2
    idx = mx.arange(0, head_dim, 2, dtype=mx.float32)
    inv_freq = 1.0 / (mx.power(rope_theta, idx / float(head_dim)))
    pos = mx.arange(seq_len, dtype=mx.float32)
    freqs = pos[:, None] * inv_freq[None, :]
    emb = mx.concatenate([freqs, freqs], axis=-1)  # [T, D]
    cos = mx.cos(emb).astype(dtype)[None, None, :, :]  # [1, 1, T, D]
    sin = mx.sin(emb).astype(dtype)[None, None, :, :]
    return cos, sin


def _rotate_half(x: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return mx.concatenate([-x2, x1], axis=-1)


def _apply_rope(q: mx.array, k: mx.array, cos: mx.array, sin: mx.array) -> tuple[mx.array, mx.array]:
    return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin


class T5GemmaSelfAttention(nn.Module):
    def __init__(self, config: T5GemmaEncoderConfig, layer_idx: int):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.head_dim = config.head_dim
        self.scaling = float(config.query_pre_attn_scalar) ** -0.5
        self.softcap = config.attn_logit_softcapping

        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=config.attention_bias)

    def __call__(
        self,
        x: mx.array,
        cos: mx.array,
        sin: mx.array,
        mask: mx.array | None,
    ) -> mx.array:
        b, t, _ = x.shape
        q = self.q_proj(x).reshape(b, t, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(b, t, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, t, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        q, k = _apply_rope(q, k, cos, sin)

        if self.num_kv_groups > 1:
            k = mx.repeat(k, self.num_kv_groups, axis=1)
            v = mx.repeat(v, self.num_kv_groups, axis=1)

        if self.softcap is not None:
            scores = mx.matmul(q, k.transpose(0, 1, 3, 2)) * self.scaling
            scores = mx.tanh(scores / float(self.softcap)) * float(self.softcap)
            if mask is not None:
                scores = scores + mask
            weights = mx.softmax(scores.astype(mx.float32), axis=-1).astype(q.dtype)
            out = mx.matmul(weights, v)
        else:
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scaling, mask=mask)

        out = out.transpose(0, 2, 1, 3).reshape(b, t, self.num_heads * self.head_dim)
        return self.o_proj(out)


class T5GemmaMLP(nn.Module):
    def __init__(self, config: T5GemmaEncoderConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.gelu_approx(self.gate_proj(x)) * self.up_proj(x))


class T5GemmaEncoderLayer(nn.Module):
    def __init__(self, config: T5GemmaEncoderConfig, layer_idx: int):
        super().__init__()
        layer_types = config.layer_types
        if layer_types is not None and layer_idx < len(layer_types):
            self.attention_type = layer_types[layer_idx]
        else:
            self.attention_type = "sliding_attention" if layer_idx % 2 == 0 else "full_attention"
        self.self_attn = T5GemmaSelfAttention(config, layer_idx)
        self.pre_self_attn_layernorm = T5GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_self_attn_layernorm = T5GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = T5GemmaMLP(config)
        self.pre_feedforward_layernorm = T5GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_feedforward_layernorm = T5GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def __call__(
        self,
        x: mx.array,
        cos: mx.array,
        sin: mx.array,
        mask: mx.array | None,
    ) -> mx.array:
        residual = x
        h = self.pre_self_attn_layernorm(x)
        h = self.self_attn(h, cos, sin, mask)
        h = self.post_self_attn_layernorm(h)
        x = residual + h

        residual = x
        h = self.pre_feedforward_layernorm(x)
        h = self.mlp(h)
        h = self.post_feedforward_layernorm(h)
        return residual + h


def _build_bidirectional_masks(
    attention_mask: mx.array | None,
    seq_len: int,
    sliding_window: int,
    dtype: mx.Dtype,
) -> dict[str, mx.array | None]:
    neg_inf = mx.array(-1e9 if dtype == mx.float32 else -1e4, dtype=dtype)
    if attention_mask is None:
        base_pad = mx.zeros((1, 1, 1, seq_len), dtype=dtype)
    else:
        valid = attention_mask[:, None, None, :].astype(mx.bool_)
        base_pad = mx.where(valid, mx.array(0.0, dtype=dtype), neg_inf)

    full_mask = base_pad if attention_mask is not None else None
    if seq_len <= sliding_window:
        sliding_mask = full_mask
    else:
        pos = mx.arange(seq_len, dtype=mx.int32)
        in_win = mx.abs(pos[:, None] - pos[None, :]) < sliding_window
        win_mask = mx.where(in_win[None, None, :, :], mx.array(0.0, dtype=dtype), neg_inf)
        sliding_mask = win_mask if attention_mask is None else (win_mask + base_pad)
    return {"full_attention": full_mask, "sliding_attention": sliding_mask}


class T5GemmaEncoderMLX(nn.Module):
    def __init__(self, config: T5GemmaEncoderConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = [T5GemmaEncoderLayer(config, i) for i in range(config.num_hidden_layers)]
        self.norm = T5GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def __call__(
        self,
        input_ids: mx.array,
        attention_mask: mx.array | None = None,
    ) -> mx.array:
        hidden = self.embed_tokens(input_ids)
        dtype = hidden.dtype
        seq_len = input_ids.shape[1]
        cos, sin = _compute_rope_tables(seq_len, self.config.head_dim, self.config.rope_theta, dtype)
        masks = _build_bidirectional_masks(attention_mask, seq_len, self.config.sliding_window, dtype)
        normalizer = mx.array(math.sqrt(self.config.hidden_size), dtype=dtype)
        hidden = hidden * normalizer
        for layer in self.layers:
            hidden = layer(hidden, cos, sin, masks[layer.attention_type])
        return self.norm(hidden)


class T5GemmaTextEncoderMLX:
    """High-level wrapper loading quantized/BF16 MLX T5Gemma encoder + HF tokenizer."""

    def __init__(self, model_dir: str | Path, max_length: int = 4096):
        self.model_dir = Path(model_dir)
        self.max_length = max_length
        cfg_data = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        mlx_meta_path = self.model_dir / "mlx_config.json"
        mlx_meta = json.loads(mlx_meta_path.read_text(encoding="utf-8")) if mlx_meta_path.exists() else {}

        self.config = T5GemmaEncoderConfig.from_dict(cfg_data)
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        self.tokenizer.padding_side = "right"

        self.encoder = T5GemmaEncoderMLX(self.config)
        self._load_weights(mlx_meta)
        mx.eval(self.encoder.parameters())

    def _load_weights(self, mlx_meta: dict[str, Any]) -> None:
        index_path = self.model_dir / "model.safetensors.index.json"
        weights: dict[str, mx.array] = {}
        if index_path.exists():
            wm = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
            for shard in sorted(set(wm.values())):
                weights.update(mx.load(str(self.model_dir / shard)))
        else:
            weights = mx.load(str(self.model_dir / "model.safetensors"))

        cleaned: dict[str, mx.array] = {}
        for k, v in weights.items():
            name = k
            if name.startswith("model.encoder."):
                name = name[len("model.encoder.") :]
            elif name.startswith("encoder."):
                name = name[len("encoder.") :]
            cleaned[name] = v

        bits = mlx_meta.get("bits")
        group_size = int(mlx_meta.get("group_size", 64))
        if bits is not None:
            weight_keys = set(cleaned.keys())
            maybe_quantize_module(
                self.encoder,
                bits=int(bits),
                group_size=group_size,
                class_predicate=lambda p, m: isinstance(m, nn.Linear) and f"{p}.scales" in weight_keys,
            )
        self.encoder.load_weights(list(cleaned.items()), strict=True)

    def encode(
        self,
        text: str | list[str],
        max_length: int | None = None,
        return_attention_mask: bool = True,
    ) -> mx.array | tuple[mx.array, mx.array]:
        single = isinstance(text, str)
        batch = self.tokenizer(
            [text] if single else list(text),
            truncation=True,
            max_length=max_length or self.max_length,
            padding=not single,
            return_tensors="np",
        )
        input_ids = mx.array(batch["input_ids"], dtype=mx.int32)
        attn_mask = mx.array(batch["attention_mask"], dtype=mx.int32)
        hidden = self.encoder(input_ids=input_ids, attention_mask=attn_mask)
        mx.eval(hidden)
        if return_attention_mask:
            return hidden, attn_mask
        return hidden
