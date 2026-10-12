#!/usr/bin/env python3
"""Score OCR on each unprocessed original and transmitted image."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.core.config import ConfigError
from src.core.image_io import ImageIOError, load_rgb_image
from src.dataset.manifest import load_manifest_records
from src.evaluation.document_evaluation import (
    ORIGINAL_REFERENCE,
    TRANSMISSION_BASELINE,
    evaluate_image,
)
from src.evaluation.ocr import OcrError, resolve_tesseract_executable
from src.evaluation.ocr_config import load_ocr_settings
from src.evaluation.statistics import summarize_error_rates


INPUTS = {ORIGINAL_REFERENCE: "original_path", TRANSMISSION_BASELINE: "transmitted_path"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/documents.csv"))
    parser.add_argument("--ocr-config", type=Path, default=Path("configs/ocr.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/metrics/ocr_baselines"))
    parser.add_argument("--base-dir", type=Path, default=Path("."))
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary_path = args.output_dir / "summary.json"
    if summary_path.exists() and not args.overwrite:
        print(f"ERROR: {summary_path} exists; pass --overwrite explicitly")
        return 1
    try:
        settings = load_ocr_settings(args.ocr_config)
        resolve_tesseract_executable(settings.tesseract.executable)
        records = load_manifest_records(args.manifest)
    except (ConfigError, OcrError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    error_rates = {name: {"cer": [], "wer": []} for name in INPUTS}
    failures = 0
    for record in records:
        document_id = record["document_id"].strip()
        reference = (args.base_dir / record["transcript_path"].strip()).read_text(encoding="utf-8")
        document_report: dict[str, object] = {"document_id": document_id}
        for configuration, field in INPUTS.items():
            try:
                image = load_rgb_image(args.base_dir / record[field].strip())
                result = evaluate_image(
                    document_id,
                    configuration,
                    image,
                    reference,
                    settings.tesseract,
                    settings.normalization,
                )
            except (ImageIOError, OcrError) as exc:
                failures += 1
                document_report[configuration] = {"status": "failed", "error": str(exc)}
                print(f"{document_id} {configuration}: FAILED {exc}")
                continue
            error_rates[configuration]["cer"].append(result.cer)
            error_rates[configuration]["wer"].append(result.wer)
            document_report[configuration] = result.to_dict()
            print(f"{document_id} {configuration}: CER={result.cer.value} WER={result.wer.value}")
        (args.output_dir / f"{document_id}.json").write_text(
            json.dumps(document_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    summary = {
        "document_count": len(records),
        "failure_count": failures,
        "ocr": {
            "executable": settings.tesseract.executable,
            "language": settings.tesseract.language,
            "page_segmentation_mode": settings.tesseract.page_segmentation_mode,
        },
        "references": {
            name: {
                "cer": summarize_error_rates(rates["cer"]).to_dict(),
                "wer": summarize_error_rates(rates["wer"]).to_dict(),
            }
            for name, rates in error_rates.items()
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Summary: {summary_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
