#!/usr/bin/env python3
"""Extract observed metadata for images listed in the dataset manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.dataset.channel_metadata import compare_channel
from src.dataset.jpeg_parser import ImageMetadata, MetadataError, extract_image_metadata
from src.dataset.manifest import load_manifest_records


IMAGE_FIELDS = ("original_path", "transmitted_path", "document_mode_path")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/documents.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/metadata"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        records = load_manifest_records(args.manifest)
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 1

    failures = 0
    written = 0
    for record in records:
        document_id = record["document_id"].strip()
        document_metadata: dict[str, object] = {"document_id": document_id, "images": {}}
        images = document_metadata["images"]
        assert isinstance(images, dict)
        for field in IMAGE_FIELDS:
            value = record[field].strip()
            if not value:
                images[field] = None
                continue
            try:
                images[field] = extract_image_metadata(value).to_dict()
            except MetadataError as exc:
                failures += 1
                images[field] = {"status": "failed", "error": str(exc)}

        original = images.get("original_path")
        transmitted = images.get("transmitted_path")
        if (
            isinstance(original, dict)
            and isinstance(transmitted, dict)
            and "sha256" in original
            and "sha256" in transmitted
        ):
            document_metadata["channel"] = compare_channel(
                ImageMetadata(**original), ImageMetadata(**transmitted)
            ).to_dict()
        else:
            document_metadata["channel"] = None

        args.output_dir.mkdir(parents=True, exist_ok=True)
        output_path = args.output_dir / f"{document_id}.json"
        output_path.write_text(
            json.dumps(document_metadata, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        written += 1

    print(f"Metadata records written: {written}")
    print(f"Image metadata failures: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

