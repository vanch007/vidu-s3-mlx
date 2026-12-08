"""Disk-safe shard-by-shard converter from Hugging Face Vidu-S3 weights to MLX format."""

from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import huggingface_hub.constants as _hf_constants
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from huggingface_hub import HfApi, get_token, hf_hub_download
from safetensors import safe_open

from .models.wan22_vae import (
    LightWan22VAEDecoderMLX,
    Wan22VAEEncoderMLX,
    convert_torch_vae_state_dict,
)
from .ops.layers import AdaLN, TimestepEmbedding
from .ops.quantize import dequantize_int8_linear, dequantize_w4a8_linear, quantize_linear_weight


class _NoExternalRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Follow redirects only on huggingface.co so Bearer tokens never leak to CDNs."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urllib.parse.urlparse(newurl)
        host = (parsed.hostname or "").lower()
        if host == "huggingface.co" or host.endswith(".huggingface.co"):
            return super().redirect_request(req, fp, code, msg, headers, newurl)
        return None


def _resolve_hf_cdn_url(repo_id: str, filename: str, revision: str = "main") -> str | None:
    """Resolve HF resolve/<revision> URL to an unauthenticated presigned CDN URL if redirected."""
    quoted_file = urllib.parse.quote(filename.lstrip("/"), safe="/")
    quoted_rev = urllib.parse.quote(revision, safe="")
    url = f"https://huggingface.co/{repo_id}/resolve/{quoted_rev}/{quoted_file}"
    headers: dict[str, str] = {"User-Agent": "vidu-s3-mlx/0.1"}
    token = get_token()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    opener = urllib.request.build_opener(_NoExternalRedirectHandler())
    req = urllib.request.Request(url, headers=headers, method="HEAD")
    try:
        with opener.open(req, timeout=30) as resp:
            final_host = (urllib.parse.urlparse(resp.geturl()).hostname or "").lower()
            if final_host != "huggingface.co" and not final_host.endswith(".huggingface.co"):
                return resp.geturl()
            return None
    except urllib.error.HTTPError as exc:
        if exc.code in (301, 302, 303, 307, 308):
            location = exc.headers.get("Location")
            if location:
                parsed = urllib.parse.urlparse(location)
                host = (parsed.hostname or "").lower()
                if (
                    parsed.scheme in ("http", "https")
                    and host != "huggingface.co"
                    and not host.endswith(".huggingface.co")
                ):
                    return location
        return None
    except Exception:
        return None


def _fast_download_file(
    repo_id: str,
    filename: str,
    local_dir: Path,
    revision: str = "main",
) -> Path:
    """Download a single HF file via multi-connection aria2c, with hf_transfer fallback."""
    local_dir = Path(local_dir)
    dest = local_dir / filename
    dest.parent.mkdir(parents=True, exist_ok=True)

    aria2c_bin = shutil.which("aria2c")
    if aria2c_bin is not None:
        cdn_url = _resolve_hf_cdn_url(repo_id, filename, revision=revision)
        if cdn_url:
            if dest.is_symlink():
                dest.unlink()
            print(f"Downloading {filename} via aria2c (-x 16 -s 16)...", flush=True)
            cmd = [
                aria2c_bin,
                "-x",
                "16",
                "-s",
                "16",
                "-k",
                "8M",
                "--file-allocation=none",
                "--continue=true",
                "--auto-file-renaming=false",
                "--max-tries=5",
                "--retry-wait=2",
                "--summary-interval=5",
                "--console-log-level=warn",
                "-d",
                str(dest.parent),
                "-o",
                dest.name,
                cdn_url,
            ]
            res = subprocess.run(cmd, check=False)
            if res.returncode == 0 and dest.exists() and dest.stat().st_size > 0:
                return dest
            print(
                f"aria2c exited with {res.returncode} for {filename}; falling back to hf_hub_download.",
                flush=True,
            )

    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    _hf_constants.HF_HUB_ENABLE_HF_TRANSFER = True
    return Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            local_dir=str(local_dir),
        )
    )

GB = 1024 ** 3


@dataclass
class ComponentPlan:
    component: str
    repo_id: str
    subfolder: str | None
    output_subdir: str
    shards_to_process: list[str]
    skipped_shards: list[str]
    raw_bytes_total: int
    max_shard_bytes: int
    estimated_output_bytes: int
    bits: int | None
    group_size: int
    notes: str = ""


def _check_disk_space(target_dir: Path, min_free_gb: float, *, force: bool = False) -> None:
    probe = target_dir
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    free_gb = usage.free / GB
    if free_gb < min_free_gb and not force:
        raise RuntimeError(
            f"Insufficient free disk space at {probe}: {free_gb:.2f} GiB free, "
            f"require at least {min_free_gb:.2f} GiB safety margin (pass --force to override)."
        )


def _fetch_hf_json(repo_id: str, rel_path: str) -> Any:
    local = hf_hub_download(repo_id=repo_id, filename=rel_path)
    return json.loads(Path(local).read_text(encoding="utf-8"))


def _repo_file_sizes(repo_id: str) -> dict[str, int]:
    info = HfApi().model_info(repo_id, files_metadata=True)
    return {s.rfilename: int(s.size or 0) for s in info.siblings}


def _is_dormant_editing_audio_key(key: str) -> bool:
    return (
        key.startswith("a_embed.")
        or ".a_adamod." in key
        or ".a_mlp." in key
        or ".a_qkv." in key
        or ".a_proj." in key
        or ".a_q_layernorm." in key
        or ".a_k_layernorm." in key
    )


def _should_quantize_key(component: str, clean_key: str, shape: tuple[int, ...], group_size: int) -> bool:
    if len(shape) != 2 or shape[1] % group_size != 0:
        return False
    if component == "t5gemma":
        return clean_key.startswith("layers.") and clean_key.endswith(".weight") and "layernorm" not in clean_key
    if component in ("editing-mini-backbone", "editing-refiner"):
        return (
            clean_key.startswith("vidu_blocks.")
            and clean_key.endswith(".weight")
            and "adamod" not in clean_key
            and "layernorm" not in clean_key
        )
    return False


def plan_component(
    component: str,
    output_dir: str | Path,
    *,
    bits: int = 4,
    refiner_bits: int = 8,
    group_size: int = 64,
    use_bf16_backbone: bool = False,
) -> ComponentPlan:
    output_dir = Path(output_dir)
    if component == "t5gemma":
        repo_id, sub = "google/t5gemma-9b-9b-prefixlm-it", None
        sizes = _repo_file_sizes(repo_id)
        idx = _fetch_hf_json(repo_id, "model.safetensors.index.json")
        wm: dict[str, str] = idx["weight_map"]
        keep_shards = sorted({sh for k, sh in wm.items() if k.startswith(("model.encoder.", "encoder."))})
        all_shards = sorted(set(wm.values()))
        skip_shards = [s for s in all_shards if s not in keep_shards]
        raw_total = sum(sizes.get(s, 0) for s in keep_shards)
        max_shard = max((sizes.get(s, 0) for s in keep_shards), default=0)
        # Encoder ~9B params: embed_tokens (~0.9B in BF16 = 1.8 GB) + layers (~8.1B quantized)
        est_out = int(1.85 * GB + (8.1e9 * (bits / 8.0) * 1.1))
        return ComponentPlan(
            component=component,
            repo_id=repo_id,
            subfolder=sub,
            output_subdir="text_encoder",
            shards_to_process=keep_shards,
            skipped_shards=skip_shards,
            raw_bytes_total=raw_total,
            max_shard_bytes=max_shard,
            estimated_output_bytes=est_out,
            bits=bits,
            group_size=group_size,
            notes="Encoder-only extraction (skips decoder shards 5-9)",
        )

    if component == "editing-mini-backbone":
        repo_id = "GensPI/Vidu-S3"
        sub = "editing-mini/backbone/bf16" if use_bf16_backbone else "editing-mini/backbone/quantized"
        sizes = _repo_file_sizes(repo_id)
        idx = _fetch_hf_json(repo_id, f"{sub}/model.safetensors.index.json")
        wm = idx["weight_map"]
        all_shards = sorted(set(wm.values()))
        raw_total = sum(sizes.get(f"{sub}/{s}", 0) for s in all_shards)
        max_shard = max((sizes.get(f"{sub}/{s}", 0) for s in all_shards), default=0)
        est_out = int((5.05 if bits == 4 else 7.20) * GB)
        return ComponentPlan(
            component=component,
            repo_id=repo_id,
            subfolder=sub,
            output_subdir="editing_mini_backbone",
            shards_to_process=all_shards,
            skipped_shards=[],
            raw_bytes_total=raw_total,
            max_shard_bytes=max_shard,
            estimated_output_bytes=est_out,
            bits=bits,
            group_size=group_size,
            notes=f"Streams {sub} 1 shard at a time -> MLX {bits}-bit + precomputed AdaLN",
        )

    if component == "editing-refiner":
        repo_id, sub = "GensPI/Vidu-S3", "refiner/editing/quantized"
        sizes = _repo_file_sizes(repo_id)
        idx = _fetch_hf_json(repo_id, f"{sub}/model.safetensors.index.json")
        wm = idx["weight_map"]
        all_shards = sorted(set(wm.values()))
        raw_total = sum(sizes.get(f"{sub}/{s}", 0) for s in all_shards)
        max_shard = max((sizes.get(f"{sub}/{s}", 0) for s in all_shards), default=0)
        est_out = int((4.80 if refiner_bits == 8 else 2.65) * GB)
        return ComponentPlan(
            component=component,
            repo_id=repo_id,
            subfolder=sub,
            output_subdir="editing_refiner",
            shards_to_process=all_shards,
            skipped_shards=[],
            raw_bytes_total=raw_total,
            max_shard_bytes=max_shard,
            estimated_output_bytes=est_out,
            bits=refiner_bits,
            group_size=group_size,
            notes=f"Streams INT8 Refiner 1 shard at a time -> MLX {refiner_bits}-bit + precomputed AdaLN",
        )

    if component == "wan22-vae":
        repo_id, filename = "Wan-AI/Wan2.2-TI2V-5B", "Wan2.2_VAE.pth"
        sizes = _repo_file_sizes(repo_id)
        sz = sizes.get(filename, int(2.63 * GB))
        return ComponentPlan(
            component=component,
            repo_id=repo_id,
            subfolder=None,
            output_subdir="wan22_vae",
            shards_to_process=[filename],
            skipped_shards=[],
            raw_bytes_total=sz,
            max_shard_bytes=sz,
            estimated_output_bytes=int(1.05 * GB),
            bits=None,
            group_size=group_size,
            notes="Extracts encoder-only weights from Wan2.2_VAE.pth to BF16 MLX safetensors",
        )

    if component == "lightvae":
        repo_id, filename = "GensPI/Vidu-S3", "lightvae/decoder.safetensors"
        sizes = _repo_file_sizes(repo_id)
        sz = sizes.get(filename, int(0.26 * GB))
        return ComponentPlan(
            component=component,
            repo_id=repo_id,
            subfolder=None,
            output_subdir="lightvae",
            shards_to_process=[filename],
            skipped_shards=[],
            raw_bytes_total=sz,
            max_shard_bytes=sz,
            estimated_output_bytes=sz,
            bits=None,
            group_size=group_size,
            notes="Extracts 75%-pruned EMA LightVAE decoder weights to BF16 MLX safetensors",
        )

    raise ValueError(f"Unknown component: {component!r}")


def _to_mx(tensor_pt: Any) -> mx.array:
    import torch

    if isinstance(tensor_pt, torch.Tensor):
        if tensor_pt.dtype == torch.bfloat16:
            return mx.array(tensor_pt.view(torch.uint16).cpu().numpy()).view(mx.bfloat16)
        return mx.array(tensor_pt.cpu().numpy())
    return mx.array(tensor_pt)


def convert_sharded_component(
    plan: ComponentPlan,
    output_root: Path,
    *,
    src_dir: Path | None = None,
    staging_dir: Path | None = None,
    min_free_gb: float = 8.0,
    min_output_free_gb: float = 2.0,
    force: bool = False,
    precompute_adaln: bool = True,
) -> Path:
    """Stream-convert a sharded HF component one shard at a time with minimal peak disk."""
    out_dir = output_root / plan.output_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    staging = staging_dir if staging_dir is not None else (out_dir / ".staging")
    staging.mkdir(parents=True, exist_ok=True)

    _check_disk_space(staging, min_free_gb, force=force)
    _check_disk_space(out_dir, min_output_free_gb, force=force)

    prefix = f"{plan.subfolder}/" if plan.subfolder else ""
    if src_dir is not None:
        cfg_data = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
        idx_data = json.loads((src_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    else:
        cfg_data = _fetch_hf_json(plan.repo_id, f"{prefix}config.json")
        idx_data = _fetch_hf_json(plan.repo_id, f"{prefix}model.safetensors.index.json")

    (out_dir / "config.json").write_text(json.dumps(cfg_data, indent=2), encoding="utf-8")

    # Copy tokenizer assets for t5gemma.
    if plan.component == "t5gemma":
        tok_files = [
            "tokenizer.json",
            "tokenizer.model",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "generation_config.json",
        ]
        for fname in tok_files:
            if src_dir is not None:
                cand = src_dir / fname
                if cand.exists():
                    shutil.copy2(cand, out_dir / fname)
            else:
                try:
                    _fast_download_file(plan.repo_id, fname, out_dir)
                except Exception:
                    pass
        cache_dir = out_dir / ".cache"
        if cache_dir.exists():
            shutil.rmtree(cache_dir, ignore_errors=True)

    weight_map: dict[str, str] = idx_data["weight_map"]
    do_precompute = precompute_adaln and plan.component in ("editing-mini-backbone", "editing-refiner")
    schedule: tuple[float, ...] = (0.0, 0.75, 1.0) if plan.component == "editing-mini-backbone" else (0.0, 0.5)
    hidden = int(cfg_data.get("hidden_size", 0))

    shards_order = list(plan.shards_to_process)
    if do_precompute:
        te_shards = {sh for k, sh in weight_map.items() if k.startswith("timestep_embed.")}
        shards_order = sorted(shards_order, key=lambda s: (0 if s in te_shards else 1, s))

    shard_to_keys: dict[str, list[str]] = {}
    for k, sh in weight_map.items():
        if sh in shards_order:
            shard_to_keys.setdefault(sh, []).append(k)

    out_weight_map: dict[str, str] = {}
    pending_tensors: dict[str, Any] = {}
    precomputed_embeddings: tuple[mx.array, ...] | None = None
    total_shards = len(shards_order)

    for shard_idx, shard_name in enumerate(shards_order, start=1):
        _check_disk_space(staging, min_free_gb, force=force)
        _check_disk_space(out_dir, min_output_free_gb, force=force)
        if src_dir is not None:
            shard_path = src_dir / shard_name
            delete_after = False
        else:
            shard_path = _fast_download_file(plan.repo_id, f"{prefix}{shard_name}", staging)
            delete_after = True

        out_tensors: dict[str, mx.array] = {}
        try:
            with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                keys_in_shard = [k for k in shard_to_keys.get(shard_name, list(f.keys()))]
                raw_batch: dict[str, Any] = {}
                for k in keys_in_shard:
                    if plan.component == "t5gemma":
                        if not k.startswith(("model.encoder.", "encoder.")) or ".rotary_emb." in k:
                            continue
                    if plan.component == "editing-mini-backbone" and _is_dormant_editing_audio_key(k):
                        continue
                    raw_batch[k] = f.get_tensor(k)
        finally:
            if delete_after and shard_path.exists():
                shard_path.unlink()
            st_cache = staging / ".cache"
            if st_cache.exists():
                shutil.rmtree(st_cache, ignore_errors=True)

        pending_tensors.update(raw_batch)
        raw_batch.clear()

        if do_precompute and precomputed_embeddings is None:
            te_keys = (
                "timestep_embed.linear1.weight",
                "timestep_embed.linear1.bias",
                "timestep_embed.linear2.weight",
                "timestep_embed.linear2.bias",
            )
            if all(tk in pending_tensors for tk in te_keys):
                te_mod = TimestepEmbedding(hidden, fp32_silu=False)
                te_mod.load_weights(
                    [
                        ("linear1.weight", _to_mx(pending_tensors[te_keys[0]]).astype(mx.bfloat16)),
                        ("linear1.bias", _to_mx(pending_tensors[te_keys[1]]).astype(mx.bfloat16)),
                        ("linear2.weight", _to_mx(pending_tensors[te_keys[2]]).astype(mx.bfloat16)),
                        ("linear2.bias", _to_mx(pending_tensors[te_keys[3]]).astype(mx.bfloat16)),
                    ],
                    strict=True,
                )
                precomputed_embeddings = tuple(te_mod(mx.array([t], dtype=mx.bfloat16)) for t in schedule)
                mx.eval(*precomputed_embeddings)
                for tk in te_keys:
                    pending_tensors.pop(tk, None)

        processed_keys: set[str] = set()
        for k in list(pending_tensors.keys()):
            if k in processed_keys:
                continue
            if k.endswith(".weight_scale") or k.endswith(".group_scale") or k.endswith(".channel_scale") or k.endswith(".inv_smooth"):
                continue

            if do_precompute:
                if k.startswith("timestep_embed."):
                    continue
                if k.endswith((
                    ".x_adamod.modulate_proj.bias",
                    ".c_adamod.modulate_proj.bias",
                    "final_layer.adaln_modulation.1.bias",
                )):
                    continue
                if k.endswith((
                    ".x_adamod.modulate_proj.weight",
                    ".c_adamod.modulate_proj.weight",
                    "final_layer.adaln_modulation.1.weight",
                )):
                    b_key = k[: -len(".weight")] + ".bias"
                    if precomputed_embeddings is None or (b_key in weight_map and b_key not in pending_tensors):
                        continue
                    w_arr = _to_mx(pending_tensors[k]).astype(mx.bfloat16)
                    b_arr = _to_mx(pending_tensors[b_key]).astype(mx.bfloat16)
                    if k.endswith(".x_adamod.modulate_proj.weight"):
                        blk_prefix = k[: -len("x_adamod.modulate_proj.weight")]
                        is_bb = plan.component == "editing-mini-backbone"
                        ada = AdaLN(hidden, fp32_silu=False, add_one=is_bb)
                        ada.load_weights([("modulate_proj.weight", w_arr), ("modulate_proj.bias", b_arr)], strict=True)
                        if is_bb:
                            x_mod = mx.stack([mx.concatenate(ada(t), axis=0) for t in precomputed_embeddings], axis=0)
                        else:
                            add = mx.array([[1.0], [0.0], [1.0], [0.0]], dtype=mx.float32)
                            x_mod = mx.stack(
                                [mx.concatenate(ada(t), axis=0).astype(mx.float32) + add for t in precomputed_embeddings],
                                axis=0,
                            )
                        out_tensors[blk_prefix + "x_modulation"] = x_mod
                    elif k.endswith(".c_adamod.modulate_proj.weight"):
                        blk_prefix = k[: -len("c_adamod.modulate_proj.weight")]
                        ada = AdaLN(hidden, fp32_silu=False, add_one=True)
                        ada.load_weights([("modulate_proj.weight", w_arr), ("modulate_proj.bias", b_arr)], strict=True)
                        out_tensors[blk_prefix + "c_modulation"] = mx.concatenate(
                            ada(precomputed_embeddings[0]), axis=0
                        )
                    else:
                        lin = nn.Linear(hidden, hidden, bias=True)
                        lin.load_weights([("weight", w_arr), ("bias", b_arr)], strict=True)
                        if plan.component == "editing-mini-backbone":
                            scale = mx.concatenate([1.0 + lin(nn.silu(t)) for t in precomputed_embeddings], axis=0)
                        else:
                            scale = mx.concatenate(
                                [1.0 + lin(nn.silu(t)).astype(mx.float32) for t in precomputed_embeddings], axis=0
                            )
                        out_tensors["final_layer.scale"] = scale
                    processed_keys.update((k, b_key))
                    continue

            clean_k = k
            if plan.component == "t5gemma":
                if clean_k.startswith("model.encoder."):
                    clean_k = clean_k[len("model.encoder.") :]
                elif clean_k.startswith("encoder."):
                    clean_k = clean_k[len("encoder.") :]

            tensor_pt = pending_tensors[k]
            scale_key = f"{k}_scale"
            w4_group = k[: -len(".weight")] + ".group_scale"
            w4_chan = k[: -len(".weight")] + ".channel_scale"
            w4_inv = k[: -len(".weight")] + ".inv_smooth"

            if scale_key in weight_map and scale_key not in pending_tensors:
                continue
            if w4_group in weight_map and (
                w4_group not in pending_tensors or w4_chan not in pending_tensors or w4_inv not in pending_tensors
            ):
                continue

            if scale_key in pending_tensors:
                w_np = tensor_pt.detach().cpu().numpy() if hasattr(tensor_pt, "detach") else np.asarray(tensor_pt)
                s_np = pending_tensors[scale_key]
                s_np = s_np.detach().cpu().numpy() if hasattr(s_np, "detach") else np.asarray(s_np)
                dense = dequantize_int8_linear(w_np, s_np, dtype=mx.bfloat16)
                processed_keys.update((k, scale_key))
            elif w4_group in pending_tensors:
                dense = dequantize_w4a8_linear(
                    pending_tensors[k].numpy(),
                    pending_tensors[w4_group].numpy(),
                    pending_tensors[w4_chan].numpy(),
                    pending_tensors[w4_inv].numpy(),
                    dtype=mx.bfloat16,
                )
                processed_keys.update((k, w4_group, w4_chan, w4_inv))
            else:
                dense = _to_mx(tensor_pt)
                if plan.component == "editing-refiner" and clean_k.startswith("upscaler."):
                    dense = dense.astype(mx.float32)
                    if dense.ndim == 5:
                        dense = dense.transpose(0, 2, 3, 4, 1)
                    elif dense.ndim == 4:
                        dense = dense.transpose(0, 2, 3, 1)
                elif dense.dtype in (mx.float32, mx.float16) and not clean_k.startswith("upscaler."):
                    dense = dense.astype(mx.bfloat16)
                processed_keys.add(k)

            if plan.bits is not None and _should_quantize_key(plan.component, clean_k, dense.shape, plan.group_size):
                qdict = quantize_linear_weight(dense, bits=plan.bits, group_size=plan.group_size)
                base_k = clean_k[: -len(".weight")]
                out_tensors[f"{base_k}.weight"] = qdict["weight"]
                out_tensors[f"{base_k}.scales"] = qdict["scales"]
                out_tensors[f"{base_k}.biases"] = qdict["biases"]
            else:
                out_tensors[clean_k] = dense

        for pk in processed_keys:
            pending_tensors.pop(pk, None)

        out_shard_name = f"model-{shard_idx:05d}-of-{total_shards:05d}.safetensors"
        for tk in out_tensors:
            out_weight_map[tk] = out_shard_name
        if out_tensors:
            mx.eval(*out_tensors.values())
        mx.save_safetensors(str(out_dir / out_shard_name), out_tensors)
        del out_tensors
        gc.collect()
        mx.clear_cache()

    if pending_tensors:
        raise RuntimeError(f"Unpaired tensors remaining after shard streaming: {list(pending_tensors.keys())[:10]}")

    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"format": "mlx"}, "weight_map": out_weight_map}, indent=2),
        encoding="utf-8",
    )
    meta_json: dict[str, Any] = {
        "component": plan.component,
        "bits": plan.bits,
        "group_size": plan.group_size,
        "source_repo": plan.repo_id,
        "source_subfolder": plan.subfolder,
        "precomputed_adaln": do_precompute,
    }
    if do_precompute:
        meta_json["timesteps"] = list(schedule)
    (out_dir / "mlx_config.json").write_text(json.dumps(meta_json, indent=2), encoding="utf-8")
    if staging.exists():
        shutil.rmtree(staging, ignore_errors=True)
    return out_dir


def convert_wan22_vae(
    output_root: Path,
    *,
    pth_path: str | Path | None = None,
    staging_dir: Path | None = None,
    min_free_gb: float = 8.0,
    min_output_free_gb: float = 2.0,
    force: bool = False,
) -> Path:
    import torch

    out_dir = output_root / "wan22_vae"
    out_dir.mkdir(parents=True, exist_ok=True)
    staging = staging_dir if staging_dir is not None else (out_dir / ".staging")
    staging.mkdir(parents=True, exist_ok=True)
    _check_disk_space(staging, min_free_gb, force=force)
    _check_disk_space(out_dir, min_output_free_gb, force=force)

    delete_after = False
    if pth_path is None:
        local_pth = _fast_download_file("Wan-AI/Wan2.2-TI2V-5B", "Wan2.2_VAE.pth", staging)
        delete_after = True
    else:
        local_pth = Path(pth_path)

    try:
        try:
            sd = torch.load(str(local_pth), map_location="cpu", weights_only=True)
        except Exception:
            sd = torch.load(str(local_pth), map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        converted = convert_torch_vae_state_dict(sd, prefixes=("encoder.", "conv1."))
        casted = {k: v.astype(mx.bfloat16) for k, v in converted.items()}
        mx.eval(*casted.values())
        out_file = out_dir / "wan22_vae_encoder.safetensors"
        mx.save_safetensors(str(out_file), casted)
    finally:
        if delete_after and local_pth.exists():
            local_pth.unlink()
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        gc.collect()
    return out_file


def convert_lightvae(
    output_root: Path,
    *,
    ckpt_path: str | Path | None = None,
    staging_dir: Path | None = None,
    pruning_rate: float = 0.75,
    dec_dim: int = 256,
    use_ema: bool = True,
    dtype: mx.Dtype = mx.bfloat16,
    min_free_gb: float = 4.0,
    min_output_free_gb: float = 1.0,
    force: bool = False,
) -> Path:
    out_dir = output_root / "lightvae"
    out_dir.mkdir(parents=True, exist_ok=True)
    staging = staging_dir if staging_dir is not None else (out_dir / ".staging")
    staging.mkdir(parents=True, exist_ok=True)
    _check_disk_space(staging, min_free_gb, force=force)
    _check_disk_space(out_dir, min_output_free_gb, force=force)

    delete_after = False
    if ckpt_path is None:
        local_ckpt = _fast_download_file("GensPI/Vidu-S3", "lightvae/decoder.safetensors", staging)
        delete_after = True
    else:
        local_ckpt = Path(ckpt_path)

    try:
        sd: dict[str, Any] = {}
        with safe_open(str(local_ckpt), framework="pt", device="cpu") as f:
            for k in f.keys():
                sd[k] = f.get_tensor(k)

        ref_model = LightWan22VAEDecoderMLX(dec_dim=dec_dim, pruning_rate=pruning_rate, dtype=dtype)
        # Flatten parameter keys for decoder.* and conv2.*
        from mlx.utils import tree_flatten
        target_keys = {k for k, _ in tree_flatten(ref_model.parameters()) if k.startswith(("decoder.", "conv2."))}
        if use_ema:
            converted = convert_torch_vae_state_dict(
                sd,
                prefixes=(),
                strip_ema_prefix="ae.student",
                target_keys=target_keys,
            )
        else:
            raw = {
                k[len("ae.student.") :]: v
                for k, v in sd.items()
                if k.startswith(("ae.student.decoder.", "ae.student.conv2."))
            }
            converted = convert_torch_vae_state_dict(raw, prefixes=("decoder.", "conv2."))

        if len(converted) != len(target_keys):
            missing = sorted(target_keys - set(converted.keys()))
            raise RuntimeError(
                f"LightVAE conversion missing {len(missing)}/{len(target_keys)} keys: {missing[:5]}"
            )

        casted = {k: v.astype(dtype) for k, v in converted.items()}
        mx.eval(*casted.values())
        out_file = out_dir / "lightvae_decoder.safetensors"
        mx.save_safetensors(str(out_file), casted)
    finally:
        if delete_after and local_ckpt.exists():
            local_ckpt.unlink()
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        gc.collect()
    return out_file


def format_dry_run_report(plans: list[ComponentPlan], output_dir: Path) -> str:
    probe = output_dir
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    free_gb = shutil.disk_usage(probe).free / GB
    total_raw = sum(p.raw_bytes_total for p in plans)
    peak_temp = max((p.max_shard_bytes for p in plans), default=0)
    total_out = sum(p.estimated_output_bytes for p in plans)
    lines = [
        f"=== Vidu-S3 MLX Dry-Run Conversion Plan ===",
        f"Target output dir: {output_dir}",
        f"Current free disk: {free_gb:.2f} GiB",
        "",
    ]
    for p in plans:
        lines.append(
            f"[{p.component}] repo={p.repo_id}"
            + (f" ({p.subfolder})" if p.subfolder else "")
            + f" -> {p.output_subdir}/"
        )
        lines.append(
            f"  shards: {len(p.shards_to_process)} process, {len(p.skipped_shards)} skipped | "
            f"stream raw={p.raw_bytes_total / GB:.2f} GiB (max 1 shard={p.max_shard_bytes / GB:.2f} GiB) | "
            f"est MLX out={p.estimated_output_bytes / GB:.2f} GiB | bits={p.bits}"
        )
        if p.notes:
            lines.append(f"  note: {p.notes}")
    lines.extend(
        [
            "",
            f"Summary across {len(plans)} component(s):",
            f"  Total raw streamed (deleted per shard): {total_raw / GB:.2f} GiB",
            f"  Max single temp shard overhead:         {peak_temp / GB:.2f} GiB",
            f"  Estimated final MLX footprint:          {total_out / GB:.2f} GiB",
            f"  Peak disk required (out + 1 shard):     {(total_out + peak_temp) / GB:.2f} GiB",
        ]
    )
    return "\n".join(lines)
