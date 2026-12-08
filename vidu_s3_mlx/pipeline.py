"""Staged offline Editing Mini pipeline on MLX unified memory."""

from __future__ import annotations

import gc
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from .media import (
    frames_from_video,
    load_editing_reference,
    load_editing_video,
    save_video,
)
from .models.dense_backbone import ViduS3DenseBackboneMLX
from .models.dense_refiner import ViduS3DenseRefinerMLX
from .models.t5gemma_encoder import T5GemmaTextEncoderMLX
from .models.types import ViduS3EditingBackboneRequest, ViduS3EditingRefinerRequest
from .models.wan22_vae import LightWan22VAEDecoderMLX, Wan22VAEEncoderMLX


class EditingMiniPipeline:
    """Sequential stage-unloaded Editing Mini inference for Apple Silicon."""

    def __init__(self, model_dir: str | Path, dtype: mx.Dtype = mx.bfloat16, *, dequantize_on_load: bool = True):
        self.model_dir = Path(model_dir)
        self.dtype = dtype
        self.dequantize_on_load = bool(dequantize_on_load)

    def run(
        self,
        *,
        video_path: str | Path,
        prompt: str,
        reference_images: list[str | Path] | tuple[str | Path, ...] = (),
        output_path: str | Path = "outputs/editing-mini.mp4",
        resolution: str = "512",
        duration: float | None = None,
        seed: int = 42,
        skip_refiner: bool = False,
    ) -> Path:
        if len(reference_images) > 2:
            raise ValueError("Editing accepts at most two reference images")

        def _reset_peak():
            if hasattr(mx, "reset_peak_memory"):
                mx.reset_peak_memory()

        def _peak_gb() -> float:
            if hasattr(mx, "get_peak_memory"):
                return mx.get_peak_memory() / (1024 ** 3)
            return 0.0

        t_total = time.perf_counter()

        # Stage 1: Text encoding
        t0 = time.perf_counter()
        _reset_peak()
        text_enc = T5GemmaTextEncoderMLX(self.model_dir / "text_encoder")
        prompt_hidden, prompt_mask = text_enc.encode(prompt, return_attention_mask=True)
        mx.eval(prompt_hidden, prompt_mask)
        print(f"[Stage 1/4 TextEncoder] {time.perf_counter() - t0:.2f}s | peak MLX={_peak_gb():.2f} GiB", flush=True)
        del text_enc
        gc.collect()
        mx.clear_cache()

        # Stage 2: Pixel encoding
        t0 = time.perf_counter()
        _reset_peak()
        pixels, height, width, expected_frames = load_editing_video(
            video_path, preset=resolution, duration=duration
        )
        vae_enc = Wan22VAEEncoderMLX.from_pretrained(
            self.model_dir / "wan22_vae" / "wan22_vae_encoder.safetensors",
            dtype=self.dtype,
        )
        source_latent = vae_enc.encode_video(pixels)
        ref_latents = tuple(
            vae_enc.encode_single_image(load_editing_reference(p, resolution))
            for p in reference_images
        )
        mx.eval(source_latent, *ref_latents)
        print(
            f"[Stage 2/4 VAEEncoder] {time.perf_counter() - t0:.2f}s | shape={tuple(source_latent.shape)} | peak MLX={_peak_gb():.2f} GiB",
            flush=True,
        )
        del pixels, vae_enc
        gc.collect()
        mx.clear_cache()

        # Stage 3: Backbone 512p chunked generation
        t0 = time.perf_counter()
        _reset_peak()
        backbone = ViduS3DenseBackboneMLX.from_pretrained(
            self.model_dir / "editing_mini_backbone",
            task="editing",
            dtype=self.dtype,
            dequantize_on_load=self.dequantize_on_load,
        )
        chunks = source_latent.shape[2]
        req = ViduS3EditingBackboneRequest(
            source_latent=source_latent,
            prompt=prompt_hidden,
            prompt_mask=prompt_mask,
            reference_latents=ref_latents or (source_latent[:, :, :1, :, :],),
            seed=seed,
            video_latent_size=(height // 16, width // 16),
            mode="prefill",
        )
        low_res: list[mx.array] = []
        for idx in range(chunks):
            tc = time.perf_counter()
            out = backbone.infer_editing(req)
            low_res.append(out.video_latent)
            mx.eval(out.video_latent)
            print(f"  [Backbone chunk {idx + 1}/{chunks}] {time.perf_counter() - tc:.2f}s", flush=True)
            if (idx + 1) % 4 == 0:
                mx.clear_cache()
            req = ViduS3EditingBackboneRequest(
                source_latent=source_latent,
                prompt=None,
                prompt_mask=None,
                reference_latents=req.reference_latents,
                seed=seed,
                video_latent_size=req.video_latent_size,
                mode="decode",
            )
        print(f"[Stage 3/4 Backbone] {time.perf_counter() - t0:.2f}s | peak MLX={_peak_gb():.2f} GiB", flush=True)
        del backbone, source_latent, ref_latents, prompt_hidden, prompt_mask
        gc.collect()
        mx.clear_cache()

        # Stage 4 + 5: Refiner + LightVAE streaming decode (+ HR feedback encode)
        t0 = time.perf_counter()
        _reset_peak()
        light_vae = LightWan22VAEDecoderMLX.from_pretrained(
            self.model_dir / "lightvae" / "lightvae_decoder.safetensors",
            dtype=self.dtype,
        )
        light_vae.streaming_decode_init()
        decoded_chunks: list[np.ndarray] = []

        if skip_refiner:
            for latent in low_res:
                frames = light_vae.streaming_decode_chunk(latent)
                decoded_chunks.append(frames_from_video(frames))
        else:
            refiner = ViduS3DenseRefinerMLX.from_pretrained(
                self.model_dir / "editing_refiner",
                task="editing",
                dtype=self.dtype,
                dequantize_on_load=self.dequantize_on_load,
            )
            vae_fb = Wan22VAEEncoderMLX.from_pretrained(
                self.model_dir / "wan22_vae" / "wan22_vae_encoder.safetensors",
                dtype=self.dtype,
            )
            reference: mx.array | None = None
            start = 0
            for idx, lr in enumerate(low_res):
                tc = time.perf_counter()
                r_req = ViduS3EditingRefinerRequest(
                    video_latent=lr,
                    reference_latent=reference,
                    latent_start=start,
                    seed=seed,
                )
                refined = refiner.infer(r_req).video_latent
                frames = light_vae.streaming_decode_chunk(refined)
                decoded_chunks.append(frames_from_video(frames))
                if idx + 1 < len(low_res):
                    reference = vae_fb.encode_single_image(frames[-1:])
                    mx.eval(reference)
                print(f"  [Refiner+LightVAE chunk {idx + 1}/{len(low_res)}] {time.perf_counter() - tc:.2f}s", flush=True)
                start += lr.shape[2]
                if (idx + 1) % 4 == 0:
                    mx.clear_cache()
            del refiner, vae_fb

        light_vae.streaming_decode_finish()
        print(
            f"[Stage 4/4 Refiner+Decode] {time.perf_counter() - t0:.2f}s | peak MLX={_peak_gb():.2f} GiB | total={time.perf_counter() - t_total:.2f}s",
            flush=True,
        )
        del light_vae
        gc.collect()
        mx.clear_cache()

        all_frames = np.concatenate(decoded_chunks, axis=0)[:expected_frames]
        return save_video(all_frames, output_path, fps=24, source_audio_path=video_path)
