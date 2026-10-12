#!/usr/bin/env python3
"""Run pipeline variants and ablations over manifest documents, with optional OCR scoring."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.core.config import ConfigError
from src.dataset.manifest import load_manifest_records
from src.evaluation.experiments import BootstrapSettings, run_experiment
from src.evaluation.ocr import OcrError, resolve_tesseract_executable
from src.evaluation.ocr_config import load_ocr_settings
from src.pipeline.c0_configuration import load_c0_config
from src.pipeline.runner import STANDARD_VARIANTS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/documents.csv"))
    parser.add_argument("--config", type=Path, required=True, help="classical pipeline configuration")
    parser.add_argument(
        "--variants", nargs="+", required=True, choices=sorted(STANDARD_VARIANTS),
        help="configurations (C0, C3, C4, C34) and ablations (A1-A4) to run",
    )
    parser.add_argument(
        "--split", choices=("development", "final_test"),
        help="only run documents whose manifest split matches",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-dir", type=Path, default=Path("."))
    parser.add_argument("--ocr-config", type=Path, help="score outputs with this OCR configuration")
    parser.add_argument("--bootstrap-resamples", type=int)
    parser.add_argument("--bootstrap-confidence", type=float)
    parser.add_argument("--bootstrap-seed", type=int)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if (args.output_dir / "summary.json").exists() and not args.overwrite:
        print(f"ERROR: {args.output_dir / 'summary.json'} exists; pass --overwrite explicitly")
        return 1
    bootstrap_values = (args.bootstrap_resamples, args.bootstrap_confidence, args.bootstrap_seed)
    if any(value is not None for value in bootstrap_values) and None in bootstrap_values:
        print("ERROR: bootstrap resamples, confidence, and seed must be given together")
        return 1
    try:
        config = load_c0_config(args.config)
        records = load_manifest_records(args.manifest)
        ocr = None
        if args.ocr_config is not None:
            ocr = load_ocr_settings(args.ocr_config)
            resolve_tesseract_executable(ocr.tesseract.executable)
    except (ConfigError, OcrError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1
    if args.split:
        records = [record for record in records if record["split"].strip() == args.split]

    summary = run_experiment(
        records,
        config,
        [STANDARD_VARIANTS[name] for name in args.variants],
        args.output_dir,
        base_dir=args.base_dir,
        ocr=ocr,
        bootstrap=(
            BootstrapSettings(*bootstrap_values) if args.bootstrap_resamples is not None else None
        ),
    )
    print(f"Configuration purpose: {summary['configuration_purpose']}")
    print(f"Documents: {summary['document_count']}; document errors: {len(summary['document_errors'])}")
    for name, count in summary["variant_failures"].items():
        print(f"{name}: failed on {count} document(s)")
    print(f"Shared stage cache: {summary['stage_cache']}")
    if not summary["ocr_configured"]:
        print("OCR not configured: images and run reports only, no CER/WER.")
    print(f"Summary: {args.output_dir / 'summary.json'}")
    return 1 if summary["document_errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
