#!/usr/bin/env python3
"""Validate the dataset manifest structure and populated values."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.dataset.manifest import validate_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/manifests/documents.csv"),
        help="path to the CSV manifest",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = validate_manifest(args.manifest)
    print(f"Records: {report.record_count}")
    if report.is_valid:
        print("Manifest structure and populated rows are valid.")
        return 0
    for issue in report.issues:
        location = f"row {issue.row_number}" if issue.row_number is not None else "manifest"
        if issue.field:
            location += f", field {issue.field}"
        print(f"ERROR [{location}]: {issue.message}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

