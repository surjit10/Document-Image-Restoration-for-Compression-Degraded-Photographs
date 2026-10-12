#!/usr/bin/env python3
"""Validate the dataset manifest, split leakage, and optionally the pair files."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.dataset.manifest import load_manifest_records, validate_manifest
from src.dataset.pair_validation import (
    PairValidationConfig,
    PairValidationError,
    validate_pairs,
)
from src.dataset.splits import SplitRecord, find_split_leakage


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/manifests/documents.csv"),
        help="path to the CSV manifest",
    )
    parser.add_argument(
        "--check-files",
        action="store_true",
        help="also decode and compare each original/transmitted pair and transcript",
    )
    parser.add_argument(
        "--aspect-ratio-tolerance",
        type=float,
        help="maximum relative upright aspect-ratio difference (required with --check-files)",
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path("."),
        help="directory that relative manifest paths are resolved against",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = validate_manifest(args.manifest)
    print(f"Records: {report.record_count}")
    if not report.is_valid:
        for issue in report.issues:
            location = f"row {issue.row_number}" if issue.row_number is not None else "manifest"
            if issue.field:
                location += f", field {issue.field}"
            print(f"ERROR [{location}]: {issue.message}")
        return 1
    print("Manifest structure and populated rows are valid.")

    records = load_manifest_records(args.manifest)
    leaked = find_split_leakage(
        [
            SplitRecord(
                row["document_id"].strip(),
                row["source_group_id"].strip(),
                row["category"].strip(),
            )
            for row in records
        ],
        {row["document_id"].strip(): row["split"] for row in records},
    )
    if leaked:
        print("ERROR: source groups appear in more than one split: " + ", ".join(leaked))
        return 1

    if not args.check_files:
        return 0
    if args.aspect_ratio_tolerance is None:
        print("ERROR: --aspect-ratio-tolerance is required with --check-files")
        return 1
    try:
        config = PairValidationConfig(args.aspect_ratio_tolerance)
    except PairValidationError as exc:
        print(f"ERROR: {exc}")
        return 1

    failures = 0
    for pair in validate_pairs(records, config, base_dir=args.base_dir):
        status = "OK" if pair.is_valid else "FAILED"
        print(f"{pair.document_id}: {status}")
        for issue in pair.issues:
            print(f"  {issue.severity.upper()} [{issue.field}]: {issue.message}")
        failures += not pair.is_valid
    print(f"Pairs checked: {len(records)}; failed: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
