#!/usr/bin/env python3
"""Run the reusable classical C0 pipeline on one transmitted image."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.core.config import ConfigError
from src.core.image_io import ImageIOError, load_rgb_image
from src.dataset.jpeg_parser import MetadataError, extract_image_metadata
from src.pipeline.c0_configuration import load_c0_config
from src.pipeline.classical import PipelineRunError, run_c0, save_c0_run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--document-id", required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        config = load_c0_config(args.config)
        image = load_rgb_image(args.input)
        metadata = extract_image_metadata(args.input)
        result = run_c0(args.document_id, image, metadata, config)
        report_path, config_path = save_c0_run(
            result, config, args.output_dir, overwrite=args.overwrite
        )
    except (ConfigError, ImageIOError, MetadataError, PipelineRunError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1

    for stage_name, stage_result in result.stages.items():
        print(f"{stage_name}: {stage_result.status.value}")
    print(f"Succeeded: {result.succeeded}")
    if result.failure_reason:
        print(f"Failure: {result.failure_reason}")
    print(f"Report: {report_path}")
    print(f"Configuration: {config_path}")
    return 0 if result.succeeded else 1


if __name__ == "__main__":
    raise SystemExit(main())
