"""CLI entry point for vidu-s3-mlx (convert & edit)."""

from __future__ import annotations

import argparse
from pathlib import Path

from .convert import (
    convert_lightvae,
    convert_sharded_component,
    convert_wan22_vae,
    format_dry_run_report,
    plan_component,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vidu-s3-mlx", description="Vidu S3 native Apple Silicon MLX CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    conv = sub.add_parser("convert", help="Convert Hugging Face Vidu-S3 checkpoints to MLX format")
    conv.add_argument(
        "--component",
        required=True,
        choices=(
            "all-editing-mini",
            "t5gemma",
            "wan22-vae",
            "lightvae",
            "editing-mini-backbone",
            "editing-refiner",
        ),
    )
    conv.add_argument("--output-dir", type=Path, required=True)
    conv.add_argument("--bits", type=int, default=4, choices=(4, 8), help="Quantization bits for backbone & T5Gemma")
    conv.add_argument("--refiner-bits", type=int, default=8, choices=(4, 8), help="Quantization bits for Editing Refiner")
    conv.add_argument("--group-size", type=int, default=64)
    conv.add_argument("--use-bf16-backbone", action="store_true", help="Stream BF16 backbone instead of quantized INT8")
    conv.add_argument("--dry-run", action="store_true", help="Inspect remote shard plan & disk budget without downloading weights")
    conv.add_argument("--staging-dir", type=Path, default=None, help="Temporary staging directory for raw shard downloads")
    conv.add_argument("--min-free-gb", type=float, default=8.0)
    conv.add_argument("--min-output-free-gb", type=float, default=2.0)
    conv.add_argument("--no-precompute-adaln", action="store_true")
    conv.add_argument("--force", action="store_true")

    edit = sub.add_parser("edit", help="Run offline Editing Mini video generation on MLX")
    edit.add_argument("--model-dir", type=Path, required=True)
    edit.add_argument("--video", type=Path, required=True)
    prompt_grp = edit.add_mutually_exclusive_group(required=True)
    prompt_grp.add_argument("--prompt", type=str)
    prompt_grp.add_argument("--prompt-file", type=Path)
    edit.add_argument("--reference-image", type=Path, action="append", default=[])
    edit.add_argument("--duration", type=float, default=None)
    edit.add_argument("--resolution", type=str, default="512")
    edit.add_argument("--seed", type=int, default=42)
    edit.add_argument("--skip-refiner", action="store_true", help="Decode 512p backbone latents directly with LightVAE")
    edit.add_argument(
        "--keep-quantized",
        action="store_true",
        help="Keep backbone/refiner weights quantized in RAM instead of dequantizing to BF16 on load",
    )
    edit.add_argument("--output", type=Path, default=Path("outputs/editing-mini.mp4"))
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "convert":
        components = (
            ["lightvae", "wan22-vae", "editing-refiner", "editing-mini-backbone", "t5gemma"]
            if args.component == "all-editing-mini"
            else [args.component]
        )
        plans = [
            plan_component(
                c,
                args.output_dir,
                bits=args.bits,
                refiner_bits=args.refiner_bits,
                group_size=args.group_size,
                use_bf16_backbone=args.use_bf16_backbone,
            )
            for c in components
        ]
        if args.dry_run:
            print(format_dry_run_report(plans, args.output_dir))
            return 0

        for plan in plans:
            print(f"Converting {plan.component} -> {args.output_dir / plan.output_subdir} ...", flush=True)
            if plan.component == "wan22-vae":
                out = convert_wan22_vae(
                    args.output_dir,
                    staging_dir=args.staging_dir,
                    min_free_gb=args.min_free_gb,
                    min_output_free_gb=args.min_output_free_gb,
                    force=args.force,
                )
            elif plan.component == "lightvae":
                out = convert_lightvae(
                    args.output_dir,
                    staging_dir=args.staging_dir,
                    min_free_gb=args.min_free_gb,
                    min_output_free_gb=args.min_output_free_gb,
                    force=args.force,
                )
            else:
                out = convert_sharded_component(
                    plan,
                    args.output_dir,
                    staging_dir=args.staging_dir,
                    min_free_gb=args.min_free_gb,
                    min_output_free_gb=args.min_output_free_gb,
                    force=args.force,
                    precompute_adaln=not args.no_precompute_adaln,
                )
            print(f"  Done: {out}", flush=True)
        return 0

    if args.command == "edit":
        from .pipeline import EditingMiniPipeline

        prompt = args.prompt if args.prompt is not None else args.prompt_file.read_text(encoding="utf-8").strip()
        pipe = EditingMiniPipeline(args.model_dir, dequantize_on_load=not args.keep_quantized)
        out = pipe.run(
            video_path=args.video,
            prompt=prompt,
            reference_images=args.reference_image,
            output_path=args.output,
            resolution=args.resolution,
            duration=args.duration,
            seed=args.seed,
            skip_refiner=args.skip_refiner,
        )
        print(f"Saved edited video to {out}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
