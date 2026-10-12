#!/usr/bin/env python3
"""Compare OCR on original, transmitted, and one or more restored images."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.core.config import ConfigError
from src.core.image_io import ImageIOError, load_rgb_image
from src.evaluation.ocr_comparison import (
    ORIGINAL_REFERENCE,
    TRANSMISSION_BASELINE,
    load_ocr_evaluation_config,
    run_ocr_comparison,
    save_ocr_comparison,
)


def _restored_image(value: str) -> tuple[str, Path]:
    label, separator, path = value.partition("=")
    if not separator or not label.strip() or not path.strip():
        raise argparse.ArgumentTypeError("expected LABEL=PATH")
    if label in {ORIGINAL_REFERENCE, TRANSMISSION_BASELINE}:
        raise argparse.ArgumentTypeError(f"reserved image label: {label}")
    return label, Path(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--document-id", required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--transmitted", type=Path, required=True)
    parser.add_argument(
        "--restored",
        type=_restored_image,
        action="append",
        required=True,
        metavar="LABEL=PATH",
    )
    parser.add_argument("--transcript", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    restored = dict(args.restored)
    if len(restored) != len(args.restored):
        print("ERROR: restored image labels must be unique")
        return 1
    try:
        reference_text = args.transcript.read_text(encoding="utf-8")
        if not reference_text.strip():
            raise ValueError("transcript must not be empty")
        config = load_ocr_evaluation_config(args.config)
        images = {
            ORIGINAL_REFERENCE: load_rgb_image(args.original),
            TRANSMISSION_BASELINE: load_rgb_image(args.transmitted),
            **{label: load_rgb_image(path) for label, path in restored.items()},
        }
        result = run_ocr_comparison(
            args.document_id, images, reference_text, config
        )
        report_path, config_path = save_ocr_comparison(
            result, config, args.output_dir, overwrite=args.overwrite
        )
    except (OSError, UnicodeError, ConfigError, ImageIOError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1

    for label, evaluation in result.evaluations.items():
        cer = evaluation.cer.value if evaluation.cer is not None else None
        wer = evaluation.wer.value if evaluation.wer is not None else None
        print(
            f"{label}: status={evaluation.status}, CER={cer}, WER={wer}, "
            f"runtime_ms={evaluation.runtime_ms}"
        )
    print(f"Succeeded: {result.succeeded}")
    print(f"Report: {report_path}")
    print(f"Configuration: {config_path}")
    return 0 if result.succeeded else 1


if __name__ == "__main__":
    raise SystemExit(main())
