#!/usr/bin/env python3
"""Register each transmitted image onto its original and save the alignment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.core.config import ConfigError
from src.core.image_io import ImageIOError, load_rgb_image, save_png
from src.dataset.manifest import load_manifest_records
from src.dataset.pair_registration import (
    RegistrationStatus,
    align_transmitted,
    load_registration_config,
    register_pair,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/documents.csv"))
    parser.add_argument("--config", type=Path, default=Path("configs/registration.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/alignment"))
    parser.add_argument("--base-dir", type=Path, default=Path("."))
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        config, border_value = load_registration_config(args.config)
        records = load_manifest_records(args.manifest)
    except (ConfigError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1

    counts = {status: 0 for status in RegistrationStatus}
    errors = 0
    for record in records:
        document_id = record["document_id"].strip()
        report_path = args.output_dir / f"{document_id}.json"
        if report_path.exists() and not args.overwrite:
            print(f"ERROR: {report_path} exists; pass --overwrite explicitly")
            return 1
        try:
            original = load_rgb_image(args.base_dir / record["original_path"].strip())
            transmitted = load_rgb_image(args.base_dir / record["transmitted_path"].strip())
        except ImageIOError as exc:
            print(f"{document_id}: ERROR {exc}")
            errors += 1
            continue

        result = register_pair(original, transmitted, config)
        counts[result.status] += 1
        report = {
            "document_id": document_id,
            "original_shape": list(original.shape),
            "transmitted_shape": list(transmitted.shape),
            "registration": result.to_dict(),
        }
        args.output_dir.mkdir(parents=True, exist_ok=True)
        if result.transmitted_to_original is not None and result.overlap_mask is not None:
            save_png(args.output_dir / f"{document_id}__overlap_mask.png", result.overlap_mask)
            save_png(
                args.output_dir / f"{document_id}__transmitted_aligned.png",
                align_transmitted(
                    transmitted,
                    result.transmitted_to_original,
                    original.shape[:2],
                    border_value=border_value,
                ),
            )
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        ratio = f"{result.inlier_ratio:.3f}" if result.inlier_ratio is not None else "n/a"
        print(
            f"{document_id}: {result.status.value} "
            f"({result.inlier_count}/{result.match_count} inliers, ratio {ratio})"
        )

    summary = ", ".join(f"{status.value}={count}" for status, count in counts.items())
    print(f"Pairs: {len(records)}; {summary}; read errors={errors}")
    return 1 if errors or counts[RegistrationStatus.FAILED] else 0


if __name__ == "__main__":
    raise SystemExit(main())
