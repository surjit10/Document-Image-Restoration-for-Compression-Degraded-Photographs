#!/usr/bin/env python3
"""Send every original in a manifest through a simulated messaging channel.

Writes the received JPEGs and a copy of the manifest whose transmitted paths
and hashes point at them, ready for scripts/07_run_experiment.py.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

from src.dataset.channel_simulator import PRESETS, transmit_file
from src.dataset.manifest import load_manifest_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--preset", choices=sorted(PRESETS), required=True)
    parser.add_argument("--base-dir", type=Path, default=Path("."))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="where received images go (default: data/raw/simulated/<preset>)",
    )
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=None,
        help="output manifest (default: data/manifests/simulated_<preset>.csv)",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = PRESETS[args.preset]
    output_dir = args.output_dir or Path("data/raw/simulated") / args.preset
    manifest_out = args.manifest_out or Path("data/manifests") / f"simulated_{args.preset}.csv"
    if manifest_out.exists() and not args.overwrite:
        print(f"ERROR: {manifest_out} exists; pass --overwrite to replace it")
        return 1

    records = load_manifest_records(args.manifest)
    if not records:
        print("ERROR: manifest has no records")
        return 1
    for record in records:
        source = args.base_dir / record["original_path"]
        destination = output_dir / f"{record['document_id']}.jpg"
        if destination.exists() and not args.overwrite:
            print(f"ERROR: {destination} exists; pass --overwrite to replace it")
            return 1
        transmit_file(source, args.base_dir / destination, config)
        record["transmitted_path"] = destination.as_posix()
        record["transmitted_sha256"] = hashlib.sha256(
            (args.base_dir / destination).read_bytes()
        ).hexdigest()
        record["platform_name"] = f"simulated:{config.name}"
        record["platform_version"] = ""
        record["retrieval_method"] = "simulated_channel"
        record["channel_metadata_status"] = "pending"
        print(f"{record['document_id']}: {destination}")

    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    with manifest_out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"Preset: {config.name}; documents: {len(records)}; manifest: {manifest_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
