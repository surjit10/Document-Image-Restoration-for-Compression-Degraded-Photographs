#!/usr/bin/env python3
"""Build a grouped, stratified development/final-test split from the manifest."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from src.dataset.manifest import load_manifest_records
from src.dataset.splits import SplitConfig, SplitError, SplitRecord, assign_splits


def _development_count(value: str) -> tuple[str, int]:
    category, separator, count = value.partition("=")
    if not separator:
        raise argparse.ArgumentTypeError("use CATEGORY=COUNT")
    try:
        return category.strip(), int(count)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid count in {value!r}") from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/documents.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/manifests/splits.csv"))
    parser.add_argument("--seed", type=int, required=True, help="recorded split random seed")
    parser.add_argument(
        "--development-count",
        type=_development_count,
        action="append",
        required=True,
        metavar="CATEGORY=COUNT",
        help="development documents for one category; repeat for every category present",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.output.exists() and not args.overwrite:
        print(f"ERROR: {args.output} exists; pass --overwrite explicitly")
        return 1
    try:
        records = load_manifest_records(args.manifest)
        counts = dict(args.development_count)
        if len(counts) != len(args.development_count):
            raise SplitError("each category may be given only once")
        assignment = assign_splits(
            [
                SplitRecord(
                    row["document_id"].strip(),
                    row["source_group_id"].strip(),
                    row["category"].strip(),
                )
                for row in records
            ],
            SplitConfig(seed=args.seed, development_counts=counts),
        )
    except (SplitError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["document_id", "source_group_id", "category", "split", "seed"])
        for row in records:
            document_id = row["document_id"].strip()
            writer.writerow(
                [
                    document_id,
                    row["source_group_id"].strip(),
                    row["category"].strip(),
                    assignment.assignments[document_id],
                    args.seed,
                ]
            )

    for category, split_counts in sorted(assignment.counts.items()):
        print(
            f"{category}: development={split_counts['development']}, "
            f"final_test={split_counts['final_test']}"
        )
    for note in assignment.notes:
        print(f"NOTE: {note}")
    print(f"Split table: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
