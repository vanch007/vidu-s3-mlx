# vidu-s3-mlx

> **This product is based on Vidu S3.**  
> Native Apple Silicon MLX port of [shengshu-ai/Vidu-S3](https://github.com/shengshu-ai/Vidu-S3).

`vidu-s3-mlx` runs **Vidu S3 Editing Mini** offline natively on Apple Silicon Unified Memory (Metal GPU) without CUDA, Triton, or SageAttention. Pre-converted MLX weights are hosted at [vanch007/Vidu-S3-Editing-Mini-mlx](https://huggingface.co/vanch007/Vidu-S3-Editing-Mini-mlx).

---

## Architecture & Modifications

Built from upstream [shengshu-ai/Vidu-S3](https://github.com/shengshu-ai/Vidu-S3) with the following Apple Silicon MLX implementation and optimizations:

- **End-to-End `Editing Mini` Pipeline (`vidu_s3_mlx/`)**:
  - `T5Gemma-9B` Encoder-only text encoder (4-bit / 8-bit MLX quantization)
  - `Wan2.2 VAE` Encoder (`NDHWC` causal 3D convolutions for source video + up to 2 reference images)
  - `ViduS3DenseBackbone` (12.8B Editing Mini, 2-step Euler solver, `sink=1` + 6-frame rolling KV cache; Avatar architecture included structurally)
  - `ViduS3DenseRefiner` (6.5B Editing Refiner + FP32 `LatentUpscaler` 2× Conv3d/PixelShuffle)
  - `LightVAE` (75%-pruned Wan2.2 streaming causal decoder)
- **Disk-Safe Streaming Weight Converter (`vidu-s3-mlx convert`)**:
  - Streams one Hugging Face `safetensors` shard at a time via temporary `--staging-dir`, unpacks INT8 / W4A8 or converts BF16 weights, quantizes to MLX affine format, precomputes AdaLN timestep modulations (`~9 GiB` saved), and deletes each raw shard immediately after conversion.
  - Multi-connection `aria2c -x 16 -s 16` HF CDN downloader (`_resolve_hf_cdn_url` + Bearer-safe redirect handling) with `hf_transfer` fallback.
- **100% Lossless MLX Performance Optimizations**:
  - `dequantize_on_load=True` by default on video hot paths (`x_qkv`, `x_proj`, `x_mlp.*` in Backbone; linear layers in Refiner) to turn compute-bound GEMMs into native `BF16` while keeping Backbone caption weights (`c_*`) quantized (`--keep-quantized` available for tighter RAM budgets).
  - Backbone Euler step-2 → step-1 reuse of `source` KV + rotated rolling history (`EditingStepLayerCache`) and batched `[target, source]` `x_qkv` projection.
  - Fused `mx.fast.rms_norm` (preserving FP32 affine weight scaling), `@mx.compile` FP32 SwiGLU, compiled broadcast frame-level `refiner_affine`, RoPE table caching, and periodic `mx.clear_cache()`.
- **Media Export (`media.py`)**:
  - PyAV (`libx264`, `yuv420p`, CRF 18) video encoding plus automatic `ffmpeg` `aac` source audio muxing and `+faststart` MP4 metadata.

---

## Installation

Requirements: macOS with Apple Silicon, Python `>=3.11`, and optional `ffmpeg` (for preserving source audio) & `aria2c` (for fast raw shard downloads).

```bash
git clone https://github.com/vanch007/vidu-s3-mlx.git
cd vidu-s3-mlx
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

---

## Quickstart

### Option A: Download Pre-Converted MLX Weights (Recommended)

Accept the upstream licenses ([Vidu S3 Agreement](https://huggingface.co/GensPI/Vidu-S3) and [Gemma Terms](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it)), then download the ready-to-run `~16.3 GiB` bundle from [vanch007/Vidu-S3-Editing-Mini-mlx](https://huggingface.co/vanch007/Vidu-S3-Editing-Mini-mlx):

```bash
pip install -U "huggingface_hub[cli]"
hf download vanch007/Vidu-S3-Editing-Mini-mlx --local-dir ./models/editing-mini
```

### Option B: Convert Directly from Upstream Checkpoints

Inspect remote shard counts and disk budget first (`--dry-run`):

```bash
vidu-s3-mlx convert --component all-editing-mini --output-dir ./models/editing-mini --dry-run
```

Stream and quantize all 5 components (`Backbone` 4-bit, `T5Gemma` 4-bit, `Refiner` 8-bit, `Wan2.2 VAE`, `LightVAE`):

```bash
vidu-s3-mlx convert \
  --component all-editing-mini \
  --output-dir ./models/editing-mini \
  --staging-dir ./.staging \
  --bits 4 \
  --refiner-bits 8
```

---

## Offline Video Editing Usage

Full `1080p` pipeline (`Backbone` → `Refiner` → `LightVAE`, preserving source `aac` audio):

```bash
vidu-s3-mlx edit \
  --model-dir ./models/editing-mini \
  --video source.mp4 \
  --reference-image subject.png \
  --reference-image background.png \
  --prompt-file prompt.txt \
  --duration 5.0 \
  --output outputs/edited-1080p.mp4
```

Fast preview / memory-saving options:

- `--skip-refiner`: Decode `512p` Backbone latents directly with `LightVAE` (skips the 6.5B Refiner stage for fast iteration).
- `--resolution 384`: Run Backbone at `384` area preset (`2×` upscaled by Refiner to `~720p`) for ~3× faster full-pipeline rendering.
- `--keep-quantized`: Keep linear weights 4-bit / 8-bit in RAM instead of dequantizing to `BF16` on load (reduces Refiner peak MLX memory from `10.90 GiB` to `6.70 GiB`).
- Omit `--duration` to process the entire source video.

---

## Measured Apple M3 Max (128 GB) Benchmarks

Tested on official portrait `Vidu-S3` Editing example assets (`782×1174` source video, 2 reference images, `fps=24`):

| Run Configuration | Output Specs | Total Time | Per-Stage Breakdown / Steady State | Quality & Notes |
|---|---|---|---|---|
| **0.5s `512p` (`--skip-refiner`)** | `416×624` · `13` frames | `33.00s` | Text `2.07s` · VAE `2.45s` · Backbone `27.48s` (`11.32 GiB`) · Decode `0.66s` | Fast preview |
| **0.5s `1080p` (Baseline → Optimized)** | `832×1248` · `13` frames + `aac` | `89.45s` → **`72.35s`** | Backbone `26.70s` → `21.42s`; Refiner `58.44s` → `42.98s` | **`MAE = 0.000/255`**, **`PSNR = 208.13 dB`** vs baseline |
| **2.0s `1080p` Backbone (13 chunks)** | Crosses `>7` chunk KV eviction | — | `79.17s` → **`57.58s`** (**`3.35–4.81s/chunk`**) | Zero jitter past KV eviction |
| **Refiner Steady State (`4` chunks A/B)** | `832×1248` | — | Default (`BF16` load): **`11.37–12.47s/chunk`** (`10.90 GiB`)<br>`--keep-quantized`: **`12.77–13.10s/chunk`** (`6.70 GiB`) | Down from `16.3–17.4s/chunk` pre-optimization |
| **5.0s `1080p` Full End-to-End** | `832×1248` · `121` frames + `aac` | `871.27s` (pre-opt baseline) | `31` chunks; full actor motion & identity preserved across `0s–5s` | Source `aac 44.1 kHz` audio preserved |

*Note: On sustained multi-minute MacBook Pro GPU runs, macOS fan-ramp thermal hysteresis can temporarily elevate Refiner chunk times around ~2–3 minutes before settling.*

---

## Testing & Parity Verification

All unit and PyTorch-vs-MLX parity tests reside in `tests/test_parity.py`:

```bash
python -m unittest discover -s tests -v
```

Latest verified suite: `Ran 10 tests in 20.884s - OK` (RoPE 3-mode parity, INT8/W4A8 unpacking, T5Gemma Encoder, Wan2.2 VAE + LightVAE streaming + real EMA checkpoint `< 1e-3`, Backbone 4-chunk KV eviction `< 5e-4`, Refiner + Upscaler `< 5e-4`, converter roundtrips with `0.0` AdaLN parity, quantized vs dequantized equivalence, and PyAV/FFmpeg audio muxing).

---

## License & Third-Party Notices

**This product is based on Vidu S3.**

- Vidu S3 code adaptations and model derivative packaging are governed by the **Vidu S3 Community Model License Agreement** in [LICENSE](LICENSE) (including territorial scope, Section III redistribution/attribution requirements, Section IV revenue threshold terms, Section V use restrictions, and Exhibit A Acceptable Use Policy).
- Third-party components retain their respective terms as detailed in [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md):
  - **Wan2.2 / LightVAE portions**: [Apache License 2.0](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B)
  - **T5Gemma text encoder & tokenizer (`google/t5gemma-9b-9b-prefixlm-it`)**: Governed by the [Gemma Terms of Use](https://ai.google.dev/gemma/terms) and [Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy) (see Vidu S3 Agreement Section V.4).
