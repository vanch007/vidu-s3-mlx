"""Comprehensive PyTorch-vs-MLX parity and converter tests for vidu-s3-mlx."""

from __future__ import annotations

import importlib
import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
import torch.nn as tnn
import torch.nn.functional as TF
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import save_file as pt_save_file

from vidu_s3_mlx.convert import convert_lightvae, convert_sharded_component, format_dry_run_report, plan_component
from vidu_s3_mlx.models.dense_backbone import ViduS3DenseBackboneMLX
from vidu_s3_mlx.models.dense_refiner import ViduS3DenseRefinerMLX
from vidu_s3_mlx.models.t5gemma_encoder import T5GemmaEncoderConfig, T5GemmaEncoderMLX
from vidu_s3_mlx.models.types import ViduS3EditingBackboneRequest, ViduS3EditingRefinerRequest
from vidu_s3_mlx.models.wan22_vae import (
    LightWan22VAEDecoderMLX,
    Wan22VAEEncoderMLX,
    convert_torch_vae_state_dict,
)
from vidu_s3_mlx.ops.quantize import dequantize_int8_linear, dequantize_w4a8_linear
from vidu_s3_mlx.ops.rope import apply_rotary, temporal_rotary, video_rotary

UPSTREAM_ROOT = Path(__file__).resolve().parents[1] / "upstream_vidu_s3"


def _load_upstream_wan22():
    parent = str(UPSTREAM_ROOT / "engine" / "video_vae")
    if parent not in sys.path:
        sys.path.insert(0, parent)
    return importlib.import_module("wvae.wan2_2")


# ---------------------------------------------------------------------------
# CPU PyTorch Reference Helpers (matching upstream Triton/CUDA kernels)
# ---------------------------------------------------------------------------

def _pt_video_rotary(grids, start: int, head_dim: int, *, mode: str, pinned: bool = False):
    widths = (head_dim // 4, 3 * head_dim // 8, 3 * head_dim // 8)
    half_width = head_dim // 2
    t_list, y_list, x_list = [], [], []
    frame_start = start
    for f, h, w in grids:
        n = f * h * w
        local = torch.arange(n, dtype=torch.int64)
        t_g = torch.zeros_like(local) if pinned else (local // (h * w) + frame_start)
        y_g = (local // w) % h
        x_g = local % w
        t_list.append(t_g)
        y_list.append(y_g)
        x_list.append(x_g)
        frame_start += f
    t_pos = torch.cat(t_list)
    y_pos = torch.cat(y_list)
    x_pos = torch.cat(x_list)
    pair = torch.arange(half_width, dtype=torch.int64)
    w0, w1, w2 = widths
    h0, h1 = w0 // 2, w1 // 2
    first = pair < h0
    second = pair < (h0 + h1)
    local_pair = torch.where(first, pair, torch.where(second, pair - h0, pair - (h0 + h1))).float()
    inv_w = torch.where(first, 1.0 / w0, torch.where(second, 1.0 / w1, 1.0 / w2)).float()
    if mode == "exp2":
        freq = torch.exp2((-16.0 * local_pair) * inv_w)
    elif mode == "pow":
        freq = 1.0 / torch.pow(256.0, (2.0 * local_pair) * inv_w)
    else:
        freq = torch.exp((-2.0 * local_pair * inv_w) * math.log(256.0))
    pos = torch.where(first[None, :], t_pos[:, None], torch.where(second[None, :], y_pos[:, None], x_pos[:, None])).float()
    ang = pos * freq[None, :]
    return torch.cos(ang), torch.sin(ang), widths


def _pt_temporal_rotary(start: int, length: int, dim: int, *, mode: str, interpolation: float = 1.0, dtype=torch.float32):
    pos = (torch.arange(length, dtype=torch.float32) + start) * (1.0 / interpolation)
    pair = torch.arange(dim // 2, dtype=torch.float32)
    inv_w = 1.0 / dim
    if mode == "exp2":
        freq = torch.exp2((-16.0 * pair) * inv_w)
    elif mode == "pow":
        freq = 1.0 / torch.pow(256.0, (2.0 * pair) * inv_w)
    else:
        freq = torch.exp((-2.0 * pair * inv_w) * math.log(256.0))
    ang = pos[:, None] * freq[None, :]
    return torch.cos(ang).to(dtype), torch.sin(ang).to(dtype), (dim,)


def _pt_apply_rotary(x: torch.Tensor, phases, *, low_precision: bool = False, output_dtype=None):
    cos, sin, widths = phases
    in_dtype = x.dtype
    out_dtype = output_dtype or in_dtype
    if x.ndim == 3:
        c_full, s_full = cos[:, None, :], sin[:, None, :]
    else:
        c_full, s_full = cos[None, None, :, :], sin[None, None, :, :]
    parts = []
    cs, ts = 0, 0
    for w in widths:
        h = w // 2
        seg = x[..., cs : cs + w]
        s1, s2 = seg[..., :h].float(), seg[..., h:].float()
        c, s = c_full[..., ts : ts + h].float(), s_full[..., ts : ts + h].float()
        if low_precision and in_dtype != torch.float32:
            o1 = (s1 * c).to(in_dtype).float() + (-s2 * s).to(in_dtype).float()
            o2 = (s2 * c).to(in_dtype).float() + (s1 * s).to(in_dtype).float()
            parts.append(torch.cat([o1.to(in_dtype), o2.to(in_dtype)], dim=-1).to(out_dtype))
        else:
            parts.append(torch.cat([s1 * c - s2 * s, s2 * c + s1 * s], dim=-1).to(out_dtype))
        cs += w
        ts += h
    if sum(widths) < x.shape[-1]:
        parts.append(x[..., sum(widths) :].to(out_dtype))
    return torch.cat(parts, dim=-1)


def _pt_to_mx(t: torch.Tensor) -> mx.array:
    if t.dtype == torch.bfloat16:
        return mx.array(t.detach().view(torch.uint16).cpu().numpy()).view(mx.bfloat16)
    return mx.array(t.detach().cpu().numpy())


def _mx_to_np(a: mx.array) -> np.ndarray:
    return np.asarray(a.astype(mx.float32))


# ---------------------------------------------------------------------------
# Pure-CPU Reference for ViduS3 Editing Backbone & Refiner
# ---------------------------------------------------------------------------

class _RefRMSNorm(tnn.Module):
    def __init__(self, width: int, *, affine: bool = True):
        super().__init__()
        self.weight = tnn.Parameter(torch.ones(width)) if affine else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.float() if self.weight is not None else None
        return TF.rms_norm(x.float(), (x.shape[-1],), w, eps=1e-6).to(x.dtype)


def _pt_sdpa_thd(q, k, v):
    out = TF.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None])
    return out[0].transpose(0, 1)


class _RefDenseAttention(tnn.Module):
    def __init__(self, hidden, heads, last):
        super().__init__()
        self.heads, self.head_dim = heads, hidden // heads
        self.x_qkv = tnn.Linear(hidden, 3 * hidden, bias=False)
        self.c_qkv = tnn.Linear(hidden, 3 * hidden, bias=False)
        self.q_layernorm, self.k_layernorm = _RefRMSNorm(self.head_dim), _RefRMSNorm(self.head_dim)
        self.c_q_layernorm, self.c_k_layernorm = _RefRMSNorm(self.head_dim), _RefRMSNorm(self.head_dim)
        self.x_proj = tnn.Linear(hidden, hidden, bias=False)
        self.c_proj = None if last else tnn.Linear(hidden, hidden, bias=False)

    def prefill_editing(self, reference, caption, ref_rope, ref_seg):
        shape = (self.heads, 3, self.head_dim)
        rq, rk, rv = self.x_qkv(reference).unflatten(-1, shape).unbind(-2)
        rq = _pt_apply_rotary(_pt_apply_rotary(self.q_layernorm(rq), ref_rope), ref_seg, low_precision=True)
        rk = _pt_apply_rotary(_pt_apply_rotary(self.k_layernorm(rk), ref_rope), ref_seg, low_precision=True)
        cq, ck, cv = self.c_qkv(caption).unflatten(-1, shape).unbind(-2)
        cq, ck = self.c_q_layernorm(cq), self.c_k_layernorm(ck)
        ref_out = self.x_proj(_pt_sdpa_thd(rq, torch.cat((rk, ck)), torch.cat((rv, cv))).flatten(1))
        cap_out = self.c_proj(_pt_sdpa_thd(cq, ck, cv).flatten(1)) if self.c_proj is not None else None
        return ref_out, cap_out, ((rk, rv), (ck, cv))

    def forward_editing(self, target, source, cond, history, pos_v, pos_win, src_seg, sink_chunks, cache_sink):
        shape = (self.heads, 3, self.head_dim)
        xq, xk, xv = self.x_qkv(target).unflatten(-1, shape).unbind(-2)
        xq, xk = self.q_layernorm(xq), self.k_layernorm(xk)
        raw_v = (xk, xv)
        xq, xk = _pt_apply_rotary(xq, pos_v), _pt_apply_rotary(xk, pos_v)

        nq, nk, nv = self.x_qkv(source).unflatten(-1, shape).unbind(-2)
        nq = _pt_apply_rotary(_pt_apply_rotary(self.q_layernorm(nq), pos_v), src_seg, low_precision=True)
        nk = _pt_apply_rotary(_pt_apply_rotary(self.k_layernorm(nk), pos_v), src_seg, low_precision=True)

        keys = [kv[0] for kv in history[:sink_chunks]]
        vals = [kv[1] for kv in history[:sink_chunks]]
        if history[sink_chunks:]:
            keys.append(_pt_apply_rotary(torch.cat([kv[0] for kv in history[sink_chunks:]]), pos_win))
            vals.append(torch.cat([kv[1] for kv in history[sink_chunks:]]))
        keys.extend((cond[0][0], cond[1][0], xk, nk))
        vals.extend((cond[0][1], cond[1][1], xv, nv))
        t_out = self.x_proj(_pt_sdpa_thd(xq, torch.cat(keys), torch.cat(vals)).flatten(1))
        s_out = self.x_proj(_pt_sdpa_thd(nq, nk, nv).flatten(1))
        return t_out, s_out, ((xk, xv) if cache_sink else raw_v)


class _RefDenseBlock(tnn.Module):
    def __init__(self, hidden, heads, ffn, last):
        super().__init__()
        self.self_attention = _RefDenseAttention(hidden, heads, last)
        self.x_mod_proj = tnn.Linear(hidden, 4 * hidden)
        self.c_mod_proj = tnn.Linear(hidden, 4 * hidden)
        self.fc1 = tnn.Linear(hidden, 2 * ffn, bias=False)
        self.fc2 = tnn.Linear(ffn, hidden, bias=False)
        self.c_fc1 = None if last else tnn.Linear(hidden, 2 * ffn, bias=False)
        self.c_fc2 = None if last else tnn.Linear(ffn, hidden, bias=False)
        self.norm = _RefRMSNorm(hidden, affine=False)

    def _mlp(self, x, fc1, fc2):
        g, u = fc1(x).chunk(2, dim=-1)
        return fc2((TF.silu(g.float()) * u.float()).to(x.dtype))

    def _ada(self, t, proj):
        a, b, c, d = proj(TF.silu(t)).chunk(4, dim=-1)
        return 1 + a, b.tanh(), 1 + c, d.tanh()

    def precompute(self, embs):
        self.x_mod = torch.stack([torch.cat(self._ada(t, self.x_mod_proj)) for t in embs])
        self.c_mod = torch.cat(self._ada(embs[0], self.c_mod_proj))

    def prefill_editing(self, ref, cap, ref_rope, ref_seg):
        rs, rg, rms, rmg = self.x_mod[0].unbind(0)
        cs, cg, cms, cmg = self.c_mod.unbind(0)
        rx, cx, cond = self.self_attention.prefill_editing(self.norm(ref) * rs, self.norm(cap) * cs, ref_rope, ref_seg)
        ref = ref + self.norm(rx) * rg
        ref = ref + self.norm(self._mlp(self.norm(ref) * rms, self.fc1, self.fc2)) * rmg
        if self.c_fc1 is not None:
            cap = cap + self.norm(cx) * cg
            cap = cap + self.norm(self._mlp(self.norm(cap) * cms, self.c_fc1, self.c_fc2)) * cmg
        return ref, cap, cond

    def forward_editing(self, target, source, step, cond, history, pos_v, pos_win, src_seg, sink_chunks, cache_sink):
        xs, xg, xms, xmg = self.x_mod[step].unbind(0)
        ns, ng, nms, nmg = self.x_mod[0].unbind(0)
        vx, nx, kv = self.self_attention.forward_editing(
            self.norm(target) * xs, self.norm(source) * ns, cond, history, pos_v, pos_win, src_seg, sink_chunks, cache_sink
        )
        target = target + self.norm(vx) * xg
        source = source + self.norm(nx) * ng
        ti, si = self.norm(target) * xms, self.norm(source) * nms
        to, so = self._mlp(torch.cat((ti, si)), self.fc1, self.fc2).split((len(target), len(source)))
        return target + self.norm(to) * xmg, source + self.norm(so) * nmg, kv


class TestViduS3Parity(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1234)
        np.random.seed(1234)

    def test_rope_parity(self):
        grids = [(2, 4, 5), (1, 3, 3)]
        head_dim = 64
        for mode in ("exp2", "pow", "exp"):
            for pinned in (False, True):
                pt_cos, pt_sin, pt_w = _pt_video_rotary(grids, 3, head_dim, mode=mode, pinned=pinned)
                mx_phases = video_rotary(grids, 3, head_dim, mode=mode, pinned=pinned)
                self.assertEqual(mx_phases.widths, pt_w)
                self.assertLess(np.max(np.abs(pt_cos.numpy() - _mx_to_np(mx_phases.cos))), 1e-5)
                self.assertLess(np.max(np.abs(pt_sin.numpy() - _mx_to_np(mx_phases.sin))), 1e-5)

                t_tok = pt_cos.shape[0]
                x3_pt = torch.randn(t_tok, 4, head_dim)
                x4_pt = torch.randn(2, 4, t_tok, head_dim)
                y3_pt = _pt_apply_rotary(x3_pt, (pt_cos, pt_sin, pt_w))
                y4_pt = _pt_apply_rotary(x4_pt, (pt_cos, pt_sin, pt_w))
                y3_mx = apply_rotary(_pt_to_mx(x3_pt), mx_phases)
                y4_mx = apply_rotary(_pt_to_mx(x4_pt), mx_phases)
                self.assertLess(np.max(np.abs(y3_pt.numpy() - _mx_to_np(y3_mx))), 1e-5)
                self.assertLess(np.max(np.abs(y4_pt.numpy() - _mx_to_np(y4_mx))), 1e-5)

        # Temporal rotary + broadcast + low_precision + unrotated tail channels
        pt_t = _pt_temporal_rotary(2, 1, 32, mode="pow", dtype=torch.bfloat16)
        mx_t = temporal_rotary(2, 1, 32, mode="pow", dtype=mx.bfloat16)
        x_tail = torch.randn(5, 4, 64, dtype=torch.bfloat16)
        y_tail_pt = _pt_apply_rotary(x_tail, pt_t, low_precision=True)
        y_tail_mx = apply_rotary(_pt_to_mx(x_tail), mx_t, low_precision=True)
        diff = np.max(np.abs(y_tail_pt.float().numpy() - _mx_to_np(y_tail_mx)))
        self.assertLess(diff, 1e-2)

    def test_quantize_unpack_parity(self):
        # 1) INT8 G64 & G128
        for gs in (64, 128):
            out_f, in_f = 96, 256
            w_i8 = torch.randint(-127, 128, (out_f, in_f), dtype=torch.int8)
            w_sc = torch.rand(out_f, in_f // gs, dtype=torch.float32) * 0.1
            pt_deq = w_i8.float() * w_sc.repeat_interleave(gs, dim=1)
            mx_deq = dequantize_int8_linear(w_i8.numpy(), w_sc.numpy(), dtype=mx.float32)
            self.assertLess(np.max(np.abs(pt_deq.numpy() - _mx_to_np(mx_deq))), 1e-6)

        # 2) W4A8 2D & 3D MoE with in_features NOT divisible by 128 (300 -> padded 384)
        in_f = 300
        padded_k = 384
        for prefix in ((), (3,)):
            out_f = 48
            w_packed = torch.randint(0, 256, (*prefix, out_f, padded_k // 2), dtype=torch.uint8)
            g_scale = torch.randint(1, 32, (*prefix, out_f, padded_k // 16), dtype=torch.uint8)
            c_scale = torch.rand(*prefix, out_f, dtype=torch.float32) * 0.05
            inv_s = torch.rand(*prefix, padded_k, dtype=torch.float32) + 0.5

            # Reference unpack column-by-column matching w4a8.py lines 53-65
            k_idx = torch.arange(padded_k)
            byte_off = (k_idx // 128) * 64 + (k_idx % 64)
            shift = ((k_idx % 128) // 64) * 4
            packed_cols = w_packed[..., byte_off].to(torch.int32)
            nibbles = (packed_cols >> shift) & 15
            gs_cols = g_scale[..., k_idx // 16].to(torch.int32)
            mag = (nibbles & 7) * gs_cols
            signed = torch.where((nibbles & 8) != 0, -mag, mag).float()
            pt_w = (signed * c_scale.unsqueeze(-1) * inv_s.unsqueeze(-2))[..., :in_f]

            mx_w = dequantize_w4a8_linear(
                w_packed.numpy(), g_scale.numpy(), c_scale.numpy(), inv_s.numpy(), in_f, dtype=mx.float32
            )
            self.assertLess(np.max(np.abs(pt_w.numpy() - _mx_to_np(mx_w))), 1e-6)

    def test_t5gemma_encoder_parity(self):
        from transformers.models.t5gemma.configuration_t5gemma import T5GemmaConfig
        from transformers.models.t5gemma.modeling_t5gemma import T5GemmaEncoderModel

        enc_cfg_dict = {
            "vocab_size": 256,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "query_pre_attn_scalar": 32,
            "attn_logit_softcapping": 50.0,
            "sliding_window": 4,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "attention_bias": False,
            "hidden_activation": "gelu_pytorch_tanh",
            "layer_types": ["sliding_attention", "full_attention"],
            "max_position_embeddings": 64,
        }
        pt_cfg = T5GemmaConfig(encoder=enc_cfg_dict, decoder=enc_cfg_dict, is_encoder_decoder=False, vocab_size=256)
        pt_cfg.encoder.vocab_size = 256
        pt_cfg.decoder.vocab_size = 256
        pt_model = T5GemmaEncoderModel(pt_cfg).eval()
        # Re-init zeroed RMSNorm weights randomly to test non-zero weights thoroughly
        with torch.no_grad():
            for name, p in pt_model.named_parameters():
                if "norm" in name:
                    p.normal_(0, 0.2)

        mx_cfg = T5GemmaEncoderConfig.from_dict(enc_cfg_dict)
        mx_model = T5GemmaEncoderMLX(mx_cfg)
        sd = {
            k[len("encoder.") :]: _pt_to_mx(v)
            for k, v in pt_model.state_dict().items()
            if k.startswith("encoder.")
        }
        mx_model.load_weights(list(sd.items()), strict=True)
        mx.eval(mx_model.parameters())

        input_ids = torch.tensor([[5, 17, 42, 99, 12, 0, 0]], dtype=torch.long)
        attn_mask = torch.tensor([[1, 1, 1, 1, 1, 0, 0]], dtype=torch.long)
        with torch.no_grad():
            pt_out = pt_model(input_ids=input_ids, attention_mask=attn_mask).last_hidden_state
        mx_out = mx_model(_pt_to_mx(input_ids.to(torch.int32)), _pt_to_mx(attn_mask.to(torch.int32)))
        mx.eval(mx_out)

        valid_diff = np.max(np.abs(pt_out[:, :5].numpy() - _mx_to_np(mx_out)[:, :5]))
        self.assertLess(valid_diff, 1e-4)

    def test_wan22_vae_and_lightvae_parity(self):
        wmod = _load_upstream_wan22()
        pt_vae = wmod.WanVAE_(
            dim=16,
            dec_dim=16,
            z_dim=48,
            dim_mult=[1, 2, 4, 4],
            num_res_blocks=2,
            temperal_downsample=[False, True, True],
            encoder_only=False,
        ).eval()

        scale = [torch.zeros(48), torch.ones(48)]
        # Copy matching WAN22_MEAN/STD into pt_vae scale for full normalization check
        from vidu_s3_mlx.models.wan22_vae import WAN22_MEAN, WAN22_STD
        scale = [torch.tensor(WAN22_MEAN, dtype=torch.float32), 1.0 / torch.tensor(WAN22_STD, dtype=torch.float32)]

        sd = pt_vae.state_dict()
        mx_enc = Wan22VAEEncoderMLX(z_dim=48, dim=16, dtype=mx.float32)
        enc_w = convert_torch_vae_state_dict(sd, prefixes=("encoder.", "conv1."))
        mx_enc.load_weights(list(enc_w.items()), strict=True)
        mx.eval(mx_enc.parameters())

        mx_dec = LightWan22VAEDecoderMLX(z_dim=48, dec_dim=16, pruning_rate=0.0, dtype=mx.float32)
        dec_w = convert_torch_vae_state_dict(sd, prefixes=("decoder.", "conv2."))
        mx_dec.load_weights(list(dec_w.items()), strict=True)
        mx.eval(mx_dec.parameters())

        # Single image encode + multi-frame video encode
        img = torch.randn(1, 3, 1, 32, 32)
        vid = torch.randn(1, 3, 9, 32, 32)
        with torch.no_grad():
            pt_img_z = pt_vae.encode(img, scale)
            pt_vid_z = pt_vae.encode(vid, scale)
        mx_img_z = mx_enc.encode_single_image(_pt_to_mx(img))
        mx_vid_z = mx_enc.encode_video(_pt_to_mx(vid))
        self.assertLess(np.max(np.abs(pt_img_z.numpy() - _mx_to_np(mx_img_z))), 1e-4)
        self.assertLess(np.max(np.abs(pt_vid_z.numpy() - _mx_to_np(mx_vid_z))), 1e-4)

        # 3 consecutive streaming decode chunks (tests causal temporal cache!)
        pt_vae.decode_streaming_init(scale)
        mx_dec.streaming_decode_init()
        for chunk_idx in range(3):
            z_chunk = torch.randn(1, 48, 1, 2, 2) * 0.5
            with torch.no_grad():
                pt_out = pt_vae.decode_streaming_chunk(z_chunk).clamp(-1, 1)[0].permute(1, 0, 2, 3)
            mx_out = mx_dec.streaming_decode_chunk(_pt_to_mx(z_chunk[0]))
            diff = np.max(np.abs(pt_out.numpy() - _mx_to_np(mx_out)))
            self.assertLess(diff, 1e-4, msg=f"Streaming decode chunk {chunk_idx} diff={diff}")

    def test_real_lightvae_weights_parity(self):
        free_gb = shutil.disk_usage(Path.home()).free / (1024 ** 3)
        self.assertGreaterEqual(free_gb, 10.0, "Disk space below 10 GiB safety threshold")

        wmod = _load_upstream_wan22()
        from vidu_s3_mlx.models.wan22_vae import WAN22_MEAN, WAN22_STD

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ckpt_file = Path(
                hf_hub_download(
                    repo_id="GensPI/Vidu-S3",
                    filename="lightvae/decoder.safetensors",
                    local_dir=str(tmp_dir / "raw"),
                )
            )
            mlx_out_file = convert_lightvae(tmp_dir / "mlx_out", ckpt_path=ckpt_file, dtype=mx.float32)
            mx_dec = LightWan22VAEDecoderMLX.from_pretrained(mlx_out_file, dtype=mx.float32)

            # Build upstream CPU Decoder3d + conv2 and load exact EMA keys
            pt_vae = wmod.WanVAE_(
                dim=16,
                dec_dim=64,
                z_dim=48,
                dim_mult=[1, 2, 4, 4],
                num_res_blocks=2,
                temperal_downsample=[False, True, True],
                encoder_only=False,
            ).eval()
            raw_sd = {}
            with safe_open(str(ckpt_file), framework="pt", device="cpu") as f:
                for k in f.keys():
                    raw_sd[k] = f.get_tensor(k)
            for mod, prefix in ((pt_vae.decoder, "decoder"), (pt_vae.conv2, "conv2")):
                tgt = mod.state_dict()
                new_sd = {}
                for key in tgt:
                    src = "model_ema." + f"ae.student.{prefix}.{key}".replace(".", "")
                    new_sd[key] = raw_sd[src].float()
                mod.load_state_dict(new_sd, strict=True)

            scale = [torch.tensor(WAN22_MEAN, dtype=torch.float32), 1.0 / torch.tensor(WAN22_STD, dtype=torch.float32)]
            pt_vae.decode_streaming_init(scale)
            mx_dec.streaming_decode_init()
            for idx in range(2):
                z_chunk = torch.randn(1, 48, 1, 8, 8) * 0.25
                with torch.no_grad():
                    pt_out = pt_vae.decode_streaming_chunk(z_chunk).clamp(-1, 1)[0].permute(1, 0, 2, 3)
                mx_out = mx_dec.streaming_decode_chunk(_pt_to_mx(z_chunk[0]))
                diff = np.max(np.abs(pt_out.numpy() - _mx_to_np(mx_out)))
                self.assertLess(diff, 1e-3, msg=f"Real LightVAE chunk {idx} diff={diff}")

    def test_dense_backbone_editing_parity(self):
        hidden, heads, ffn, channels, text_dim, cap_len = 128, 4, 256, 48, 64, 16
        cfg = {
            "hidden_size": hidden,
            "num_attention_heads": heads,
            "num_layers": 2,
            "ffn_hidden_size": ffn,
            "video_channels": channels,
            "text_dim": text_dim,
            "caption_length": cap_len,
        }
        mx_bb = ViduS3DenseBackboneMLX(
            cfg, task="editing", dtype=mx.float32, sink_frame_num=1, kv_cache_max_frames=3
        )

        # Build PyTorch CPU reference with identical weights
        pt_patch0 = tnn.Linear(channels, hidden)
        pt_patch1 = _RefRMSNorm(hidden)
        pt_yproj = tnn.Linear(text_dim, hidden)
        pt_t1 = tnn.Linear(256, hidden)
        pt_t2 = tnn.Linear(hidden, hidden)
        pt_blocks = tnn.ModuleList([_RefDenseBlock(hidden, heads, ffn, last=(i == 1)) for i in range(2)])
        pt_f_ada = tnn.Linear(hidden, hidden)
        pt_f_lin = tnn.Linear(hidden, channels)
        pt_f_norm = _RefRMSNorm(hidden, affine=False)

        weights = {}
        weights["patch_embed.0.weight"] = _pt_to_mx(pt_patch0.weight)
        weights["patch_embed.0.bias"] = _pt_to_mx(pt_patch0.bias)
        weights["patch_embed.1.weight"] = _pt_to_mx(pt_patch1.weight)
        weights["c_embed.y_embedding"] = mx.zeros((cap_len, text_dim), dtype=mx.float32)
        weights["c_embed.y_proj.weight"] = _pt_to_mx(pt_yproj.weight)
        weights["c_embed.y_proj.bias"] = _pt_to_mx(pt_yproj.bias)
        weights["timestep_embed.linear1.weight"] = _pt_to_mx(pt_t1.weight)
        weights["timestep_embed.linear1.bias"] = _pt_to_mx(pt_t1.bias)
        weights["timestep_embed.linear2.weight"] = _pt_to_mx(pt_t2.weight)
        weights["timestep_embed.linear2.bias"] = _pt_to_mx(pt_t2.bias)
        weights["final_layer.adaln_modulation.1.weight"] = _pt_to_mx(pt_f_ada.weight)
        weights["final_layer.adaln_modulation.1.bias"] = _pt_to_mx(pt_f_ada.bias)
        weights["final_layer.linear.weight"] = _pt_to_mx(pt_f_lin.weight)
        weights["final_layer.linear.bias"] = _pt_to_mx(pt_f_lin.bias)
        for i, b in enumerate(pt_blocks):
            p = f"vidu_blocks.{i}."
            weights[p + "self_attention.x_qkv.weight"] = _pt_to_mx(b.self_attention.x_qkv.weight)
            weights[p + "self_attention.c_qkv.weight"] = _pt_to_mx(b.self_attention.c_qkv.weight)
            weights[p + "self_attention.x_proj.weight"] = _pt_to_mx(b.self_attention.x_proj.weight)
            weights[p + "self_attention.q_layernorm.weight"] = _pt_to_mx(b.self_attention.q_layernorm.weight)
            weights[p + "self_attention.k_layernorm.weight"] = _pt_to_mx(b.self_attention.k_layernorm.weight)
            weights[p + "self_attention.c_q_layernorm.weight"] = _pt_to_mx(b.self_attention.c_q_layernorm.weight)
            weights[p + "self_attention.c_k_layernorm.weight"] = _pt_to_mx(b.self_attention.c_k_layernorm.weight)
            weights[p + "x_adamod.modulate_proj.weight"] = _pt_to_mx(b.x_mod_proj.weight)
            weights[p + "x_adamod.modulate_proj.bias"] = _pt_to_mx(b.x_mod_proj.bias)
            weights[p + "c_adamod.modulate_proj.weight"] = _pt_to_mx(b.c_mod_proj.weight)
            weights[p + "c_adamod.modulate_proj.bias"] = _pt_to_mx(b.c_mod_proj.bias)
            weights[p + "x_mlp.linear_fc1.weight"] = _pt_to_mx(b.fc1.weight)
            weights[p + "x_mlp.linear_fc2.weight"] = _pt_to_mx(b.fc2.weight)
            if not (i == 1):
                weights[p + "self_attention.c_proj.weight"] = _pt_to_mx(b.self_attention.c_proj.weight)
                weights[p + "c_mlp.linear_fc1.weight"] = _pt_to_mx(b.c_fc1.weight)
                weights[p + "c_mlp.linear_fc2.weight"] = _pt_to_mx(b.c_fc2.weight)

        mx_bb.load_weights(list(weights.items()), strict=True)
        mx_bb.precompute_adaln()
        mx.eval(mx_bb.parameters())

        def pt_t_emb(t_val):
            idx = torch.arange(128, dtype=torch.float32)
            freq = torch.exp(-math.log(10000) * idx / 128)
            ph = (torch.tensor([t_val]) * 1000)[:, None] * freq
            feat = torch.cat((ph.cos(), ph.sin()), dim=-1)
            return pt_t2(TF.silu(pt_t1(feat)))

        with torch.no_grad():
            embs = tuple(pt_t_emb(t) for t in (0.0, 0.75, 1.0))
            for b in pt_blocks:
                b.precompute(embs)
            f_scales = torch.cat([1 + pt_f_ada(TF.silu(t)) for t in embs])

            src_lat = torch.randn(1, channels, 4, 2, 2)
            ref_lat = torch.randn(1, channels, 1, 2, 2)
            cap = torch.randn(1, 5, text_dim)
            mask = torch.tensor([[1, 1, 1, 1, 0]])
            noises = [torch.randn(4, channels) for _ in range(4)]

            # PyTorch prefill
            ref_tok = pt_patch1(pt_patch0(ref_lat[0, :, 0].flatten(1).T))
            cap_tok = pt_yproj(cap[0][mask[0].bool()])
            ref_rope = _pt_video_rotary([(1, 2, 2)], 0, hidden // heads, mode="pow", pinned=False)
            ref_seg = _pt_temporal_rotary(2, 1, hidden // heads, mode="pow")
            conds = []
            for b in pt_blocks:
                ref_tok, cap_tok, cond = b.prefill_editing(ref_tok, cap_tok, ref_rope, ref_seg)
                conds.append(cond)

            pt_cache = ()
            pt_outs = []
            for c_idx in range(4):
                s_tok = src_lat[0, :, c_idx].flatten(1).T
                sink_cnt = min(1, len(pt_cache))
                pos_v = _pt_video_rotary([(1, 2, 2)], len(pt_cache), hidden // heads, mode="pow")
                pos_win = _pt_video_rotary([(len(pt_cache) - sink_cnt, 2, 2)], sink_cnt, hidden // heads, mode="pow")
                src_seg = _pt_temporal_rotary(1, 1, hidden // heads, mode="pow")
                vid = noises[c_idx].clone()
                ts = (0.0, 0.75, 1.0)
                cur = []
                for step in (2, 1):
                    vh = pt_patch1(pt_patch0(vid))
                    sh = pt_patch1(pt_patch0(s_tok))
                    cur = []
                    for i, b in enumerate(pt_blocks):
                        vh, sh, kv = b.forward_editing(
                            vh, sh, step, conds[i], [p[i] for p in pt_cache],
                            pos_v, pos_win, src_seg, sink_cnt, cache_sink=(c_idx < 1),
                        )
                        if step == 1:
                            cur.append(kv)
                    vel = pt_f_lin(pt_f_norm(vh) * f_scales[step])
                    vid = vid + vel * (ts[step - 1] - ts[step])
                pt_cache = (*pt_cache, cur)
                if len(pt_cache) > 3:
                    pt_cache = pt_cache[:1] + pt_cache[-2:]
                pt_outs.append(vid.T.reshape(1, channels, 1, 2, 2))

        # Run MLX 4 chunks (triggers eviction on chunk 3!)
        mx_src = _pt_to_mx(src_lat)
        mx_ref = (_pt_to_mx(ref_lat),)
        mx_cap = _pt_to_mx(cap)
        mx_mask = _pt_to_mx(mask.to(torch.int32))
        for c_idx in range(4):
            req = ViduS3EditingBackboneRequest(
                source_latent=mx_src,
                prompt=mx_cap if c_idx == 0 else None,
                prompt_mask=mx_mask if c_idx == 0 else None,
                reference_latents=mx_ref,
                video_latent_size=(2, 2),
                mode="prefill" if c_idx == 0 else "decode",
            )
            mx_out = mx_bb.infer_editing(req, noise_fn=lambda _sh, i=c_idx: _pt_to_mx(noises[i])).video_latent
            diff = np.max(np.abs(pt_outs[c_idx].numpy() - _mx_to_np(mx_out)))
            self.assertLess(diff, 5e-4, msg=f"Backbone Editing chunk {c_idx} diff={diff}")

    def test_dense_refiner_editing_parity(self):
        hidden, heads, ffn, channels, up_c, up_b = 128, 4, 256, 48, 32, 1
        cfg = {
            "hidden_size": hidden,
            "num_attention_heads": heads,
            "num_layers": 2,
            "ffn_hidden_size": ffn,
            "video_channels": channels,
            "upscaler_channels": up_c,
            "upscaler_blocks": up_b,
        }
        mx_ref = ViduS3DenseRefinerMLX(cfg, task="editing", dtype=mx.float32)

        # Build PyTorch CPU LatentUpscaler + Refiner
        class _PtUpBlock(tnn.Module):
            def __init__(self, c):
                super().__init__()
                self.conv1 = tnn.Conv3d(c, c, 3, padding=1)
                self.norm1 = tnn.GroupNorm(32, c)
                self.conv2 = tnn.Conv3d(c, c, 3, padding=1)
                self.norm2 = tnn.GroupNorm(32, c)

            def forward(self, x):
                return TF.silu(x + self.norm2(self.conv2(TF.silu(self.norm1(self.conv1(x))))))

        class _PtUpscaler(tnn.Module):
            def __init__(self, in_c, c, blocks):
                super().__init__()
                self.initial_conv = tnn.Conv3d(in_c, c, 3, padding=1)
                self.initial_norm = tnn.GroupNorm(32, c)
                self.res_blocks = tnn.ModuleList(_PtUpBlock(c) for _ in range(blocks))
                self.upsampler_conv = tnn.Conv2d(c, 4 * c, 3, padding=1)
                self.post_upsample_res_blocks = tnn.ModuleList(_PtUpBlock(c) for _ in range(blocks))
                self.final_conv = tnn.Conv3d(c, in_c, 3, padding=1)

            def forward(self, x):
                b, _, t, _, _ = x.shape
                h = TF.silu(self.initial_norm(self.initial_conv(x)))
                for blk in self.res_blocks:
                    h = blk(h)
                h = TF.pixel_shuffle(self.upsampler_conv(h.transpose(1, 2).flatten(0, 1)), 2)
                h = h.unflatten(0, (b, t)).transpose(1, 2)
                for blk in self.post_upsample_res_blocks:
                    h = blk(h)
                skip = TF.interpolate(x.transpose(1, 2).flatten(0, 1), size=h.shape[-2:], mode="bilinear", align_corners=False)
                return self.final_conv(h) + skip.unflatten(0, (b, t)).transpose(1, 2)

        pt_up = _PtUpscaler(channels, up_c, up_b).eval()
        pt_pe0 = tnn.Linear(channels, hidden)
        pt_pe1 = _RefRMSNorm(hidden)
        pt_t1 = tnn.Linear(256, hidden)
        pt_t2 = tnn.Linear(hidden, hidden)
        pt_fl_ada = tnn.Linear(hidden, hidden)
        pt_fl_lin = tnn.Linear(hidden, channels)
        pt_fl_norm = _RefRMSNorm(hidden, affine=False)

        class _PtRefBlock(tnn.Module):
            def __init__(self):
                super().__init__()
                self.x_qkv = tnn.Linear(hidden, 3 * hidden, bias=False)
                self.x_proj = tnn.Linear(hidden, hidden, bias=False)
                self.q_ln = _RefRMSNorm(hidden // heads)
                self.k_ln = _RefRMSNorm(hidden // heads)
                self.fc1 = tnn.Linear(hidden, 2 * ffn, bias=False)
                self.fc2 = tnn.Linear(ffn, hidden, bias=False)
                self.mod_proj = tnn.Linear(hidden, 4 * hidden)

            def precompute(self, embs):
                vals = []
                for t in embs:
                    a, b, c, d = self.mod_proj(TF.silu(t)).chunk(4, dim=-1)
                    vals.append(torch.cat([a, b.tanh(), c, d.tanh()]))
                s = torch.stack(vals)
                s[:, 0].add_(1)
                s[:, 2].add_(1)
                self.mod = s

            def forward(self, video, selector, rope):
                xs, xg, xms, xmg = self.mod.unbind(1)
                def aff(x, m, res=None):
                    inv = torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
                    d = x.float() * inv * m[selector]
                    return d if res is None else (res.float() + d)
                vi = aff(video, xs)
                b, t, _ = vi.shape
                q, k, v = self.x_qkv(vi).reshape(b, t, heads, 3, hidden // heads).permute(0, 2, 1, 3, 4).unbind(-2)
                q = _pt_apply_rotary(self.q_ln(q.float()), rope)
                k = _pt_apply_rotary(self.k_ln(k.float()), rope)
                out = TF.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, hidden)
                vx = self.x_proj(out)
                video = aff(vx, xg, video)
                vi = aff(video, xms)
                g, u = self.fc1(vi).chunk(2, dim=-1)
                vu = self.fc2(TF.silu(g.float()) * u.float())
                return aff(vu, xmg, video)

        pt_blocks = tnn.ModuleList([_PtRefBlock(), _PtRefBlock()])

        # Copy weights to MLX Refiner
        w = {
            "patch_embed.0.weight": _pt_to_mx(pt_pe0.weight),
            "patch_embed.0.bias": _pt_to_mx(pt_pe0.bias),
            "patch_embed.1.weight": _pt_to_mx(pt_pe1.weight),
            "timestep_embed.linear1.weight": _pt_to_mx(pt_t1.weight),
            "timestep_embed.linear1.bias": _pt_to_mx(pt_t1.bias),
            "timestep_embed.linear2.weight": _pt_to_mx(pt_t2.weight),
            "timestep_embed.linear2.bias": _pt_to_mx(pt_t2.bias),
            "final_layer.adaln_modulation.1.weight": _pt_to_mx(pt_fl_ada.weight),
            "final_layer.adaln_modulation.1.bias": _pt_to_mx(pt_fl_ada.bias),
            "final_layer.linear.weight": _pt_to_mx(pt_fl_lin.weight),
            "final_layer.linear.bias": _pt_to_mx(pt_fl_lin.bias),
        }
        for k, val in pt_up.state_dict().items():
            dst_k = "upscaler.upsampler.conv." + k.split(".", 1)[1] if k.startswith("upsampler_conv.") else "upscaler." + k
            arr = val.detach().numpy()
            if arr.ndim == 5:
                arr = np.transpose(arr, (0, 2, 3, 4, 1))
            elif arr.ndim == 4:
                arr = np.transpose(arr, (0, 2, 3, 1))
            w[dst_k] = mx.array(arr)
        for i, b in enumerate(pt_blocks):
            p = f"vidu_blocks.{i}."
            w[p + "self_attention.x_qkv.weight"] = _pt_to_mx(b.x_qkv.weight)
            w[p + "self_attention.x_proj.weight"] = _pt_to_mx(b.x_proj.weight)
            w[p + "self_attention.q_layernorm.weight"] = _pt_to_mx(b.q_ln.weight)
            w[p + "self_attention.k_layernorm.weight"] = _pt_to_mx(b.k_ln.weight)
            w[p + "x_adamod.modulate_proj.weight"] = _pt_to_mx(b.mod_proj.weight)
            w[p + "x_adamod.modulate_proj.bias"] = _pt_to_mx(b.mod_proj.bias)
            w[p + "x_mlp.linear_fc1.weight"] = _pt_to_mx(b.fc1.weight)
            w[p + "x_mlp.linear_fc2.weight"] = _pt_to_mx(b.fc2.weight)

        mx_ref.load_weights(list(w.items()), strict=True)
        mx_ref.precompute_adaln()
        mx.eval(mx_ref.parameters())

        with torch.no_grad():
            def t_emb(t_val):
                idx = torch.arange(128, dtype=torch.float32)
                ph = (torch.tensor([t_val]) * 1000)[:, None] * torch.exp(-math.log(10000) * idx / 128)
                return pt_t2(TF.silu(pt_t1(torch.cat((ph.cos(), ph.sin()), dim=-1))))

            embs = tuple(t_emb(t) for t in (0.0, 0.5))
            for b in pt_blocks:
                b.precompute(embs)
            fl_scale = torch.cat([1 + pt_fl_ada(TF.silu(t)) for t in embs])

            lr0 = torch.randn(1, channels, 1, 2, 2)
            lr1 = torch.randn(1, channels, 1, 2, 2)
            hr_ref = torch.randn(1, channels, 1, 4, 4)
            n0 = torch.randn(channels, 4, 4)
            n1 = torch.randn(channels, 4, 4)

            # Chunk 0 (first=True, prefix=0)
            st0 = pt_up(lr0)
            st0[:, :, 0] = 0.5 * st0[:, :, 0] + 0.5 * n0
            sel0 = torch.ones(16, dtype=torch.long)
            rope0 = _pt_video_rotary([(1, 4, 4)], 0, hidden // heads, mode="exp")
            v0 = pt_pe1(pt_pe0(st0.permute(0, 2, 3, 4, 1).reshape(1, 16, channels)))
            for b in pt_blocks:
                v0 = b(v0, sel0, rope0)
            vel0 = pt_fl_lin(pt_fl_norm(v0) * fl_scale[sel0]).reshape(1, 1, 4, 4, channels).permute(0, 4, 1, 2, 3)
            pt_ref0 = st0 - 0.5 * vel0

            # Chunk 1 (first=False, prefix=1)
            win1 = torch.cat((lr0, lr1), dim=2)
            st1 = pt_up(win1)
            st1[:, :, :1] = hr_ref
            st1[:, :, 1] = 0.5 * st1[:, :, 1] + 0.5 * n1
            sel1 = (torch.arange(2) >= 1).repeat_interleave(16).long()
            rope1 = _pt_video_rotary([(2, 4, 4)], 0, hidden // heads, mode="exp")
            v1 = pt_pe1(pt_pe0(st1.permute(0, 2, 3, 4, 1).reshape(1, 32, channels)))
            for b in pt_blocks:
                v1 = b(v1, sel1, rope1)
            vel1 = pt_fl_lin(pt_fl_norm(v1) * fl_scale[sel1]).reshape(1, 2, 4, 4, channels).permute(0, 4, 1, 2, 3)
            pt_ref1 = st1[:, :, 1:] - 0.5 * vel1[:, :, 1:]

        mx_out0 = mx_ref.infer(
            ViduS3EditingRefinerRequest(_pt_to_mx(lr0), None, 0, 42),
            noise_fn=lambda _f, _s: _pt_to_mx(n0),
        ).video_latent
        mx_out1 = mx_ref.infer(
            ViduS3EditingRefinerRequest(_pt_to_mx(lr1), _pt_to_mx(hr_ref), 1, 42),
            noise_fn=lambda _f, _s: _pt_to_mx(n1),
        ).video_latent

        self.assertLess(np.max(np.abs(pt_ref0.numpy() - _mx_to_np(mx_out0))), 5e-4)
        self.assertLess(np.max(np.abs(pt_ref1.numpy() - _mx_to_np(mx_out1))), 5e-4)

    def test_converter_dry_run_and_quantized_roundtrip(self):
        # 1) Real HF dry-run report check
        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp) / "dry_out"
            plans = [
                plan_component(c, out_root, bits=4, refiner_bits=8)
                for c in ("lightvae", "wan22-vae", "editing-refiner", "editing-mini-backbone", "t5gemma")
            ]
            report = format_dry_run_report(plans, out_root)
            by_name = {p.component: p for p in plans}
            self.assertEqual(len(by_name["t5gemma"].shards_to_process), 4)
            self.assertEqual(len(by_name["t5gemma"].skipped_shards), 5)
            self.assertEqual(len(by_name["editing-mini-backbone"].shards_to_process), 3)
            self.assertEqual(len(by_name["editing-refiner"].shards_to_process), 2)
            self.assertIn("Total raw streamed", report)

        # 2) Synthetic shard-by-shard INT8 -> MLX 4-bit/8-bit roundtrip
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src_bb = tmp_dir / "src_bb"
            src_bb.mkdir()
            hidden, heads, ffn, channels, text_dim, cap_len = 128, 4, 256, 48, 64, 16
            bb_cfg = {
                "hidden_size": hidden,
                "num_attention_heads": heads,
                "num_layers": 2,
                "ffn_hidden_size": ffn,
                "video_channels": channels,
                "text_dim": text_dim,
                "caption_length": cap_len,
            }
            (src_bb / "config.json").write_text(json.dumps(bb_cfg), encoding="utf-8")

            def _make_int8(out_f, in_f, gs):
                return (
                    torch.randint(-64, 64, (out_f, in_f), dtype=torch.int8),
                    torch.rand(out_f, in_f // gs, dtype=torch.float32) * 0.02,
                )

            shard1 = {
                "patch_embed.0.weight": torch.randn(hidden, channels, dtype=torch.bfloat16),
                "patch_embed.0.bias": torch.randn(hidden, dtype=torch.bfloat16),
                "patch_embed.1.weight": torch.ones(hidden, dtype=torch.bfloat16),
                "c_embed.y_embedding": torch.zeros(cap_len, text_dim, dtype=torch.bfloat16),
                "c_embed.y_proj.weight": torch.randn(hidden, text_dim, dtype=torch.bfloat16),
                "c_embed.y_proj.bias": torch.randn(hidden, dtype=torch.bfloat16),
                "timestep_embed.linear1.weight": torch.randn(hidden, 256, dtype=torch.bfloat16),
                "timestep_embed.linear1.bias": torch.randn(hidden, dtype=torch.bfloat16),
                "timestep_embed.linear2.weight": torch.randn(hidden, hidden, dtype=torch.bfloat16),
                "timestep_embed.linear2.bias": torch.randn(hidden, dtype=torch.bfloat16),
                "final_layer.adaln_modulation.1.weight": torch.randn(hidden, hidden, dtype=torch.bfloat16),
                "final_layer.adaln_modulation.1.bias": torch.randn(hidden, dtype=torch.bfloat16),
                "final_layer.linear.weight": torch.randn(channels, hidden, dtype=torch.bfloat16),
                "final_layer.linear.bias": torch.randn(channels, dtype=torch.bfloat16),
                # Dormant audio keys that converter must drop:
                "a_embed.0.weight": torch.randn(hidden, 16, dtype=torch.bfloat16),
            }
            shard2 = {}
            for i in range(2):
                p = f"vidu_blocks.{i}."
                w, s = _make_int8(3 * hidden, hidden, 64)
                shard1[p + "self_attention.x_qkv.weight"] = w
                shard1[p + "self_attention.x_qkv.weight_scale"] = s
                w, s = _make_int8(hidden, hidden, 64)
                shard1[p + "self_attention.x_proj.weight"] = w
                shard1[p + "self_attention.x_proj.weight_scale"] = s
                shard1[p + "self_attention.c_qkv.weight"] = torch.randn(3 * hidden, hidden, dtype=torch.bfloat16)
                shard1[p + "self_attention.q_layernorm.weight"] = torch.ones(hidden // heads, dtype=torch.bfloat16)
                shard1[p + "self_attention.k_layernorm.weight"] = torch.ones(hidden // heads, dtype=torch.bfloat16)
                shard1[p + "self_attention.c_q_layernorm.weight"] = torch.ones(hidden // heads, dtype=torch.bfloat16)
                shard1[p + "self_attention.c_k_layernorm.weight"] = torch.ones(hidden // heads, dtype=torch.bfloat16)
                shard2[p + "x_adamod.modulate_proj.weight"] = torch.randn(4 * hidden, hidden, dtype=torch.bfloat16)
                shard2[p + "x_adamod.modulate_proj.bias"] = torch.randn(4 * hidden, dtype=torch.bfloat16)
                shard2[p + "c_adamod.modulate_proj.weight"] = torch.randn(4 * hidden, hidden, dtype=torch.bfloat16)
                shard2[p + "c_adamod.modulate_proj.bias"] = torch.randn(4 * hidden, dtype=torch.bfloat16)
                w, s = _make_int8(2 * ffn, hidden, 128)
                shard2[p + "x_mlp.linear_fc1.weight"] = w
                shard2[p + "x_mlp.linear_fc1.weight_scale"] = s
                w, s = _make_int8(hidden, ffn, 64)
                shard2[p + "x_mlp.linear_fc2.weight"] = w
                shard2[p + "x_mlp.linear_fc2.weight_scale"] = s
                if i == 0:
                    shard2[p + "self_attention.c_proj.weight"] = torch.randn(hidden, hidden, dtype=torch.bfloat16)
                    w, s = _make_int8(2 * ffn, hidden, 128)
                    shard2[p + "c_mlp.linear_fc1.weight"] = w
                    shard2[p + "c_mlp.linear_fc1.weight_scale"] = s
                    w, s = _make_int8(hidden, ffn, 64)
                    shard2[p + "c_mlp.linear_fc2.weight"] = w
                    shard2[p + "c_mlp.linear_fc2.weight_scale"] = s

            pt_save_file(shard1, str(src_bb / "s1.safetensors"))
            pt_save_file(shard2, str(src_bb / "s2.safetensors"))
            wm = {k: "s1.safetensors" for k in shard1}
            wm.update({k: "s2.safetensors" for k in shard2})
            (src_bb / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}), encoding="utf-8")

            from vidu_s3_mlx.convert import ComponentPlan
            syn_plan = ComponentPlan(
                component="editing-mini-backbone",
                repo_id="local",
                subfolder=None,
                output_subdir="editing_mini_backbone",
                shards_to_process=["s1.safetensors", "s2.safetensors"],
                skipped_shards=[],
                raw_bytes_total=0,
                max_shard_bytes=0,
                estimated_output_bytes=0,
                bits=4,
                group_size=64,
            )
            out_bb_dir = convert_sharded_component(syn_plan, tmp_dir / "mlx_bb", src_dir=src_bb)
            self.assertFalse((out_bb_dir / ".staging").exists())
            bb_meta = json.loads((out_bb_dir / "mlx_config.json").read_text(encoding="utf-8"))
            self.assertTrue(bb_meta["precomputed_adaln"])
            bb_idx = json.loads((out_bb_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
            self.assertFalse(any("adamod" in k or "timestep_embed" in k for k in bb_idx["weight_map"]))

            out_bb_raw_dir = convert_sharded_component(
                syn_plan, tmp_dir / "mlx_bb_raw", src_dir=src_bb, precompute_adaln=False
            )
            bb_loaded = ViduS3DenseBackboneMLX.from_pretrained(out_bb_dir, task="editing")
            bb_raw = ViduS3DenseBackboneMLX.from_pretrained(out_bb_raw_dir, task="editing")
            req_in = ViduS3EditingBackboneRequest(
                source_latent=mx.zeros((1, channels, 2, 2, 2), dtype=mx.bfloat16),
                prompt=mx.zeros((1, 4, text_dim), dtype=mx.bfloat16),
                prompt_mask=mx.ones((1, 4), dtype=mx.int32),
                reference_latents=(mx.zeros((1, channels, 1, 2, 2), dtype=mx.bfloat16),),
                seed=77,
                mode="prefill",
            )
            out_lat = bb_loaded.infer_editing(req_in).video_latent
            out_raw = bb_raw.infer_editing(req_in).video_latent
            bb_quant = ViduS3DenseBackboneMLX.from_pretrained(out_bb_dir, task="editing", dequantize_on_load=False)
            out_quant = bb_quant.infer_editing(req_in).video_latent
            mx.eval(out_lat, out_raw, out_quant)
            self.assertEqual(out_lat.shape, (1, channels, 1, 2, 2))
            self.assertEqual(np.max(np.abs(_mx_to_np(out_lat) - _mx_to_np(out_raw))), 0.0)
            a_bb, b_bb = _mx_to_np(out_lat), _mx_to_np(out_quant)
            self.assertLess(np.max(np.abs(a_bb - b_bb)) / (np.max(np.abs(a_bb)) + 1e-6), 0.05)
            self.assertGreater(
                float(np.dot(a_bb.ravel(), b_bb.ravel()) / (np.linalg.norm(a_bb) * np.linalg.norm(b_bb) + 1e-12)),
                0.9995,
            )

            bb_f32_dq = ViduS3DenseBackboneMLX.from_pretrained(
                out_bb_dir, task="editing", dtype=mx.float32, dequantize_on_load=True
            )
            bb_f32_q = ViduS3DenseBackboneMLX.from_pretrained(
                out_bb_dir, task="editing", dtype=mx.float32, dequantize_on_load=False
            )
            o32_dq = bb_f32_dq.infer_editing(req_in).video_latent
            o32_q = bb_f32_q.infer_editing(req_in).video_latent
            mx.eval(o32_dq, o32_q)
            a32, b32 = _mx_to_np(o32_dq), _mx_to_np(o32_q)
            self.assertLess(np.max(np.abs(a32 - b32)) / (np.max(np.abs(a32)) + 1e-6), 0.01)
            self.assertGreater(
                float(np.dot(a32.ravel(), b32.ravel()) / (np.linalg.norm(a32) * np.linalg.norm(b32) + 1e-12)),
                0.9999,
            )

    def test_media_video_roundtrip_and_ref_image(self):
        import av
        from PIL import Image
        from vidu_s3_mlx.media import frames_from_video, load_editing_reference, load_editing_video, save_video

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            vid_path = tmp_dir / "src.mp4"
            ref_path = tmp_dir / "ref.png"
            raw_frames = np.random.randint(0, 255, (12, 128, 128, 3), dtype=np.uint8)
            save_video(raw_frames, vid_path, fps=24)
            Image.fromarray(raw_frames[0]).save(ref_path)

            pixels, h, w, exp_f = load_editing_video(vid_path, preset="384", duration=0.5)
            self.assertEqual(h, 384)
            self.assertEqual(w, 384)
            self.assertEqual(exp_f, 12)
            self.assertEqual(pixels.shape, (1, 3, 13, 384, 384))
            ref_t = load_editing_reference(ref_path, "384")
            self.assertEqual(ref_t.shape, (1, 3, 1, 384, 384))
            back_u8 = frames_from_video(pixels)
            self.assertEqual(back_u8.shape, (13, 384, 384, 3))

            out_no_audio = tmp_dir / "no_audio.mp4"
            save_video(raw_frames, out_no_audio, fps=24, source_audio_path=vid_path)
            with av.open(str(out_no_audio)) as container:
                self.assertEqual(len(container.streams.video), 1)
                self.assertEqual(len(container.streams.audio), 0)

            src_with_audio = (
                Path(__file__).resolve().parents[1] / "upstream_vidu_s3" / "assets" / "editing_example_source.mp4"
            )
            if src_with_audio.exists():
                out_with_audio = tmp_dir / "with_audio.mp4"
                save_video(raw_frames, out_with_audio, fps=24, source_audio_path=src_with_audio)
                with av.open(str(out_with_audio)) as container:
                    self.assertEqual(len(container.streams.video), 1)
                    self.assertEqual(len(container.streams.audio), 1)
                    self.assertEqual(container.streams.audio[0].codec_context.name, "aac")

    def test_refiner_converter_roundtrip(self):
        from vidu_s3_mlx.convert import ComponentPlan

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src_ref = tmp_dir / "src_ref"
            src_ref.mkdir()
            hidden, heads, ffn, channels, up_c, up_b = 128, 4, 256, 48, 32, 1
            ref_cfg = {
                "hidden_size": hidden,
                "num_attention_heads": heads,
                "num_layers": 2,
                "ffn_hidden_size": ffn,
                "video_channels": channels,
                "upscaler_channels": up_c,
                "upscaler_blocks": up_b,
            }
            (src_ref / "config.json").write_text(json.dumps(ref_cfg), encoding="utf-8")

            def _make_int8(out_f, in_f, gs):
                return (
                    torch.randint(-64, 64, (out_f, in_f), dtype=torch.int8),
                    torch.rand(out_f, in_f // gs, dtype=torch.float32) * 0.02,
                )

            shard1 = {
                "patch_embed.0.weight": torch.randn(hidden, channels, dtype=torch.bfloat16),
                "patch_embed.0.bias": torch.randn(hidden, dtype=torch.bfloat16),
                "patch_embed.1.weight": torch.ones(hidden, dtype=torch.bfloat16),
                "timestep_embed.linear1.weight": torch.randn(hidden, 256, dtype=torch.bfloat16),
                "timestep_embed.linear1.bias": torch.randn(hidden, dtype=torch.bfloat16),
                "timestep_embed.linear2.weight": torch.randn(hidden, hidden, dtype=torch.bfloat16),
                "timestep_embed.linear2.bias": torch.randn(hidden, dtype=torch.bfloat16),
                "final_layer.adaln_modulation.1.weight": torch.randn(hidden, hidden, dtype=torch.bfloat16),
                "final_layer.adaln_modulation.1.bias": torch.randn(hidden, dtype=torch.bfloat16),
                "final_layer.linear.weight": torch.randn(channels, hidden, dtype=torch.bfloat16),
                "final_layer.linear.bias": torch.randn(channels, dtype=torch.bfloat16),
                # PyTorch layout upscaler weights: Conv3d (O,I,D,H,W), Conv2d (O,I,H,W)
                "upscaler.initial_conv.weight": torch.randn(up_c, channels, 3, 3, 3, dtype=torch.float32),
                "upscaler.initial_conv.bias": torch.zeros(up_c, dtype=torch.float32),
                "upscaler.initial_norm.weight": torch.ones(up_c, dtype=torch.float32),
                "upscaler.initial_norm.bias": torch.zeros(up_c, dtype=torch.float32),
                "upscaler.upsampler.conv.weight": torch.randn(4 * up_c, up_c, 3, 3, dtype=torch.float32),
                "upscaler.upsampler.conv.bias": torch.zeros(4 * up_c, dtype=torch.float32),
                "upscaler.final_conv.weight": torch.randn(channels, up_c, 3, 3, 3, dtype=torch.float32),
                "upscaler.final_conv.bias": torch.zeros(channels, dtype=torch.float32),
            }
            for prefix in ("upscaler.res_blocks.0.", "upscaler.post_upsample_res_blocks.0."):
                for k in (1, 2):
                    shard1[f"{prefix}conv{k}.weight"] = torch.randn(up_c, up_c, 3, 3, 3, dtype=torch.float32)
                    shard1[f"{prefix}conv{k}.bias"] = torch.zeros(up_c, dtype=torch.float32)
                    shard1[f"{prefix}norm{k}.weight"] = torch.ones(up_c, dtype=torch.float32)
                    shard1[f"{prefix}norm{k}.bias"] = torch.zeros(up_c, dtype=torch.float32)

            shard2 = {}
            for i in range(2):
                p = f"vidu_blocks.{i}."
                w, s = _make_int8(3 * hidden, hidden, 64)
                shard1[p + "self_attention.x_qkv.weight"] = w
                shard1[p + "self_attention.x_qkv.weight_scale"] = s
                w, s = _make_int8(hidden, hidden, 64)
                shard1[p + "self_attention.x_proj.weight"] = w
                shard1[p + "self_attention.x_proj.weight_scale"] = s
                shard1[p + "self_attention.q_layernorm.weight"] = torch.ones(hidden // heads, dtype=torch.bfloat16)
                shard1[p + "self_attention.k_layernorm.weight"] = torch.ones(hidden // heads, dtype=torch.bfloat16)
                shard2[p + "x_adamod.modulate_proj.weight"] = torch.randn(4 * hidden, hidden, dtype=torch.bfloat16)
                shard2[p + "x_adamod.modulate_proj.bias"] = torch.randn(4 * hidden, dtype=torch.bfloat16)
                w, s = _make_int8(2 * ffn, hidden, 128)
                shard2[p + "x_mlp.linear_fc1.weight"] = w
                shard2[p + "x_mlp.linear_fc1.weight_scale"] = s
                w, s = _make_int8(hidden, ffn, 64)
                shard2[p + "x_mlp.linear_fc2.weight"] = w
                shard2[p + "x_mlp.linear_fc2.weight_scale"] = s

            pt_save_file(shard1, str(src_ref / "s1.safetensors"))
            pt_save_file(shard2, str(src_ref / "s2.safetensors"))
            wm = {k: "s1.safetensors" for k in shard1}
            wm.update({k: "s2.safetensors" for k in shard2})
            (src_ref / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}), encoding="utf-8")

            syn_plan = ComponentPlan(
                component="editing-refiner",
                repo_id="local",
                subfolder=None,
                output_subdir="editing_refiner",
                shards_to_process=["s1.safetensors", "s2.safetensors"],
                skipped_shards=[],
                raw_bytes_total=0,
                max_shard_bytes=0,
                estimated_output_bytes=0,
                bits=8,
                group_size=64,
            )
            out_ref_dir = convert_sharded_component(syn_plan, tmp_dir / "mlx_ref", src_dir=src_ref)
            self.assertFalse((out_ref_dir / ".staging").exists())
            ref_meta = json.loads((out_ref_dir / "mlx_config.json").read_text(encoding="utf-8"))
            self.assertTrue(ref_meta["precomputed_adaln"])
            ref_idx = json.loads((out_ref_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
            self.assertFalse(any("adamod" in k or "timestep_embed" in k for k in ref_idx["weight_map"]))

            out_ref_raw_dir = convert_sharded_component(
                syn_plan, tmp_dir / "mlx_ref_raw", src_dir=src_ref, precompute_adaln=False
            )
            ref_loaded = ViduS3DenseRefinerMLX.from_pretrained(out_ref_dir, task="editing")
            ref_raw = ViduS3DenseRefinerMLX.from_pretrained(out_ref_raw_dir, task="editing")

            out0 = ref_loaded.infer(
                ViduS3EditingRefinerRequest(
                    video_latent=mx.zeros((1, channels, 1, 2, 2), dtype=mx.bfloat16),
                    reference_latent=None,
                    latent_start=0,
                    seed=42,
                )
            ).video_latent
            out0_raw = ref_raw.infer(
                ViduS3EditingRefinerRequest(
                    video_latent=mx.zeros((1, channels, 1, 2, 2), dtype=mx.bfloat16),
                    reference_latent=None,
                    latent_start=0,
                    seed=42,
                )
            ).video_latent
            out1 = ref_loaded.infer(
                ViduS3EditingRefinerRequest(
                    video_latent=mx.zeros((1, channels, 1, 2, 2), dtype=mx.bfloat16),
                    reference_latent=mx.zeros((1, channels, 1, 4, 4), dtype=mx.bfloat16),
                    latent_start=1,
                    seed=42,
                )
            ).video_latent
            out1_raw = ref_raw.infer(
                ViduS3EditingRefinerRequest(
                    video_latent=mx.zeros((1, channels, 1, 2, 2), dtype=mx.bfloat16),
                    reference_latent=mx.zeros((1, channels, 1, 4, 4), dtype=mx.bfloat16),
                    latent_start=1,
                    seed=42,
                )
            ).video_latent
            mx.eval(out0, out0_raw, out1, out1_raw)
            self.assertEqual(out0.shape, (1, channels, 1, 4, 4))
            self.assertEqual(out1.shape, (1, channels, 1, 4, 4))
            self.assertEqual(np.max(np.abs(_mx_to_np(out0) - _mx_to_np(out0_raw))), 0.0)
            self.assertEqual(np.max(np.abs(_mx_to_np(out1) - _mx_to_np(out1_raw))), 0.0)

            ref_quant = ViduS3DenseRefinerMLX.from_pretrained(out_ref_dir, task="editing", dequantize_on_load=False)
            out0_q = ref_quant.infer(
                ViduS3EditingRefinerRequest(
                    video_latent=mx.zeros((1, channels, 1, 2, 2), dtype=mx.bfloat16),
                    reference_latent=None,
                    latent_start=0,
                    seed=42,
                )
            ).video_latent
            out1_q = ref_quant.infer(
                ViduS3EditingRefinerRequest(
                    video_latent=mx.zeros((1, channels, 1, 2, 2), dtype=mx.bfloat16),
                    reference_latent=mx.zeros((1, channels, 1, 4, 4), dtype=mx.bfloat16),
                    latent_start=1,
                    seed=42,
                )
            ).video_latent
            mx.eval(out0_q, out1_q)
            a0, b0 = _mx_to_np(out0), _mx_to_np(out0_q)
            a1, b1 = _mx_to_np(out1), _mx_to_np(out1_q)
            self.assertLess(np.max(np.abs(a0 - b0)) / (np.max(np.abs(a0)) + 1e-6), 0.05)
            self.assertLess(np.max(np.abs(a1 - b1)) / (np.max(np.abs(a1)) + 1e-6), 0.05)
            self.assertGreater(
                float(np.dot(a0.ravel(), b0.ravel()) / (np.linalg.norm(a0) * np.linalg.norm(b0) + 1e-12)),
                0.9995,
            )
            self.assertGreater(
                float(np.dot(a1.ravel(), b1.ravel()) / (np.linalg.norm(a1) * np.linalg.norm(b1) + 1e-12)),
                0.9995,
            )

            ref_f32_dq = ViduS3DenseRefinerMLX.from_pretrained(
                out_ref_dir, task="editing", dtype=mx.float32, dequantize_on_load=True
            )
            ref_f32_q = ViduS3DenseRefinerMLX.from_pretrained(
                out_ref_dir, task="editing", dtype=mx.float32, dequantize_on_load=False
            )
            o32_dq = ref_f32_dq.infer(
                ViduS3EditingRefinerRequest(
                    video_latent=mx.zeros((1, channels, 1, 2, 2), dtype=mx.float32),
                    reference_latent=None,
                    latent_start=0,
                    seed=42,
                )
            ).video_latent
            o32_q = ref_f32_q.infer(
                ViduS3EditingRefinerRequest(
                    video_latent=mx.zeros((1, channels, 1, 2, 2), dtype=mx.float32),
                    reference_latent=None,
                    latent_start=0,
                    seed=42,
                )
            ).video_latent
            mx.eval(o32_dq, o32_q)
            r32_a, r32_b = _mx_to_np(o32_dq), _mx_to_np(o32_q)
            self.assertLess(np.max(np.abs(r32_a - r32_b)) / (np.max(np.abs(r32_a)) + 1e-6), 0.01)
            self.assertGreater(
                float(np.dot(r32_a.ravel(), r32_b.ravel()) / (np.linalg.norm(r32_a) * np.linalg.norm(r32_b) + 1e-12)),
                0.9999,
            )


if __name__ == "__main__":
    unittest.main()
