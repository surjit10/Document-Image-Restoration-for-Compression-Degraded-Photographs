#!/usr/bin/env python3
"""Run pipeline variants on SmartDoc-QA captures and score them against the
dataset's own transcriptions (baseline = OCR of the unrestored capture)."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import logging
from pathlib import Path
import sys
import time

from src.dataset.smartdoc_qa import SmartDocError, locate_dataset_root, read_manifest
from src.evaluation.ocr import OcrError, resolve_tesseract_executable
from src.evaluation.ocr_config import load_ocr_settings
from src.evaluation.smartdoc_experiment import (
    ROTATIONS,
    init_worker,
    process_capture,
    select_stratified_subset,
)
from src.pipeline.runner import STANDARD_VARIANTS


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=Path("data/manifests/smartdoc_qa.csv"))
    p.add_argument("--pipeline-config", type=Path, default=Path("configs/c0.yaml"))
    p.add_argument("--ocr-config", action="append", metavar="NAME=PATH",
                   help="repeatable; default: psm11=configs/ocr.yaml")
    p.add_argument("--variants", nargs="+", default=["C0"], choices=sorted(STANDARD_VARIANTS))
    p.add_argument("--rotation", choices=ROTATIONS, default="fixed")
    p.add_argument("--max-long-edge", type=int, default=0,
                   help="working resolution cap in pixels (0 = native); applied to baseline and restored paths alike")
    p.add_argument("--save-stages", choices=("all", "final", "none"), default="final")
    p.add_argument("--subset-total", type=int, help="size of a deterministic subset "
                   "stratified by (category, distortion family); omit for the whole manifest")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--shuffle", action="store_true",
                   help="process the selected rows in a seeded random order so any completed prefix is a random sample")
    p.add_argument("--limit", type=int, help="process only the first N selected rows")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s",
        handlers=[logging.FileHandler(out / "run.log"), logging.StreamHandler(sys.stdout)],
    )
    log = logging.getLogger("smartdoc")
    ocr_specs = args.ocr_config or ["psm11=configs/ocr.yaml"]
    ocr_configs: dict[str, str] = {}
    try:
        root = locate_dataset_root(args.dataset_root)
        for spec in ocr_specs:
            name, _, path = spec.partition("=")
            settings = load_ocr_settings(path)
            resolve_tesseract_executable(settings.tesseract.executable)
            ocr_configs[name] = path
        rows = read_manifest(args.manifest)
    except (SmartDocError, OcrError, ValueError, OSError) as exc:
        log.error("setup failed: %s", exc)
        return 1
    if args.subset_total:
        rows = select_stratified_subset(rows, seed=args.seed, total=args.subset_total)
    if args.shuffle:
        import numpy as np

        order = np.random.default_rng(args.seed).permutation(len(rows))
        rows = [rows[int(i)] for i in order]
    if args.limit:
        rows = rows[: args.limit]
    log.info("images: %d | variants: %s | ocr: %s | rotation: %s | workers: %d",
             len(rows), args.variants, ocr_configs, args.rotation, args.workers)
    (out / "selection.json").write_text(json.dumps(
        {"seed": args.seed, "subset_total": args.subset_total,
         "variants": args.variants, "ocr_configs": ocr_configs, "rotation": args.rotation,
         "max_long_edge": args.max_long_edge, "shuffled": args.shuffle, "pipeline_config": str(args.pipeline_config),
         "image_ids": [r["image_id"] for r in rows]}, indent=1), encoding="utf-8")

    tasks = [{
        "row": row, "dataset_root": str(root), "output_dir": str(out),
        "pipeline_config": str(args.pipeline_config), "ocr_configs": ocr_configs,
        "variants": args.variants, "rotation": args.rotation,
        "max_long_edge": args.max_long_edge, "save_stages": args.save_stages, "overwrite": args.overwrite,
    } for row in rows]

    started = time.time()
    errors = 0
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker) as pool:
        futures = {pool.submit(process_capture, t): t["row"]["image_id"] for t in tasks}
        for future in as_completed(futures):
            image_id = futures[future]
            try:
                result = future.result()
            except Exception as exc:  # worker crash (e.g. out of memory)
                errors += 1
                log.error("%s worker failure: %s", image_id, exc)
                continue
            done += 1
            if result.get("error"):
                errors += 1
                log.error("%s FAILED: %s", image_id, result["error"])
            elif done % 10 == 0 or len(tasks) <= 40:
                log.info("[%d/%d] %s %.1fs%s", done, len(tasks), image_id,
                         result["total_seconds"], " (resumed)" if result.get("resumed") else "")
    log.info("finished %d images, %d errors, %.1f min", done, errors, (time.time() - started) / 60)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
