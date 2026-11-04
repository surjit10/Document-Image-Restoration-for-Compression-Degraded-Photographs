#!/usr/bin/env python3
"""Build the SmartDoc-QA capture manifest (read-only with respect to the dataset)."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from src.dataset.smartdoc_qa import (
    SmartDocError,
    locate_dataset_root,
    scan_captures,
    write_manifest,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True,
                        help="extracted 'Dataset SmartDoc-QA' folder (or its parent)")
    parser.add_argument("--output", type=Path, default=Path("data/manifests/smartdoc_qa.csv"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        root = locate_dataset_root(args.dataset_root)
        records = scan_captures(root)
    except SmartDocError as exc:
        print(f"ERROR: {exc}")
        return 1
    count = write_manifest(records, args.output)
    print(f"Dataset root: {root}")
    print(f"Wrote {count} capture records to {args.output}")
    for label, key in (
        ("category", lambda r: r.category),
        ("phone", lambda r: r.phone),
        ("distortion family", lambda r: r.distortion_family),
    ):
        print(f"By {label}:")
        for name, number in sorted(Counter(key(r) for r in records).items()):
            print(f"  {name}: {number}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
