#!/usr/bin/env python3
"""Resumable SmartDoc-QA experiment matrix driver (one variant group per job).

Examples
--------
Classical group (baseline, C0, A1-A4), both conditions, CPU workers:
    python scripts/12_run_smartdoc_matrix.py --group classical --workers 24 ...
Learned group (C3, C4, C34), both conditions, GPU models:
    python scripts/12_run_smartdoc_matrix.py --group learned --models-config configs/models_gpu.yaml --use-gpu ...

Every (condition, group, image) result is one atomically written JSON record, so
a re-run skips finished work and never corrupts earlier records.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import logging
import os
import platform
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from src.dataset.smartdoc_qa import locate_dataset_root, read_manifest
from src.evaluation.ocr import resolve_tesseract_executable
from src.evaluation.ocr_config import load_ocr_settings
from src.evaluation.smartdoc_matrix import (
    ALL_CONDITIONS,
    CONDITIONS,
    GROUPS,
    init_matrix_worker,
    process_item,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=Path("data/manifests/smartdoc_qa.csv"))
    p.add_argument("--sim-root", type=Path, required=True,
                   help="where simulated-transmission JPEGs are written/read (never the dataset folder)")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--group", choices=sorted(GROUPS), required=True)
    p.add_argument("--conditions", nargs="+", choices=ALL_CONDITIONS, default=list(CONDITIONS),
                   help="default: the required matrix; resized_nojpeg_control is the resolution-matched sensitivity control")
    p.add_argument("--pipeline-config", type=Path, default=Path("configs/c0.yaml"))
    p.add_argument("--models-config", type=Path, help="required for the learned group")
    p.add_argument("--max-long-edge", type=int, default=0,
                   help="working-resolution cap in px; 0 (default) = native resolution, no resizing")
    p.add_argument("--use-gpu", action="store_true")
    p.add_argument("--ocr-primary", type=Path, default=Path("configs/ocr.yaml"))
    p.add_argument("--ocr-sensitivity", type=Path, default=Path("configs/smartdoc_ocr_psm3.yaml"))
    p.add_argument("--sensitivity-ids", type=Path, help="JSON list/selection.json of image ids that also get PSM 3")
    p.add_argument("--save-image-ids", type=Path, help="JSON list/selection.json of image ids whose images are saved")
    p.add_argument("--variants", nargs="+", help="subset of the group's variants (default: all of the group)")
    p.add_argument("--sensitivity-all", action="store_true", help="score the secondary OCR configuration on every image")
    p.add_argument("--offset", type=int, default=0, help="skip the first N images of the shuffled order (before --limit)")
    p.add_argument("--reverse", action="store_true",
                   help="process the selected images in reverse order (a second job can help an unfinished one; finished records are skipped)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--shard", default="0/1", help="i/n: process images with index %% n == i")
    p.add_argument("--limit", type=int, help="process only the first N images (of this shard)")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--retry-errors", action="store_true", help="recompute items whose stored record is an item-level error")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def load_id_list(path: Path | None) -> set[str]:
    if path is None:
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    return set(data["image_ids"] if isinstance(data, dict) else data)


def environment_record(args: argparse.Namespace) -> dict:
    def version(module: str) -> str | None:
        try:
            return __import__(module).__version__
        except Exception:
            return None

    tesseract = None
    try:
        tesseract = subprocess.run(["tesseract", "--version"], capture_output=True, text=True).stdout.splitlines()[0]
    except Exception:
        pass
    gpu = None
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                              "--format=csv,noheader"], capture_output=True, text=True).stdout.strip() or None
    except Exception:
        pass
    return {
        "host": platform.node(), "python": sys.version.split()[0], "platform": platform.platform(),
        "numpy": version("numpy"), "cv2": version("cv2"), "PIL": version("PIL"), "torch": version("torch"),
        "tensorflow": version("tensorflow"), "tesseract": tesseract, "gpu": gpu,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "slurm_cpus": os.environ.get("SLURM_CPUS_ON_NODE"),
        "args": {k: str(v) for k, v in vars(args).items()},
    }


def main() -> int:
    args = parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    shard_index, shard_count = (int(x) for x in args.shard.split("/"))
    tag = f"{args.group}_shard{shard_index}of{shard_count}"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(out / f"run_{tag}.log"), logging.StreamHandler(sys.stdout)])
    log = logging.getLogger("matrix")

    if args.group == "learned" and args.models_config is None:
        log.error("--models-config is required for the learned group")
        return 1
    root = locate_dataset_root(args.dataset_root)
    rows = read_manifest(args.manifest)
    order = np.random.default_rng(args.seed).permutation(len(rows))  # same order as the earlier 1,000-image run
    rows = [rows[int(i)] for i in order]
    rows = [r for k, r in enumerate(rows) if k % shard_count == shard_index]
    if args.offset:
        rows = rows[args.offset:]
    if args.limit:
        rows = rows[: args.limit]
    if args.reverse:
        rows = rows[::-1]

    ocr_configs = {"psm11": str(args.ocr_primary), "psm3": str(args.ocr_sensitivity)}
    for path in ocr_configs.values():
        resolve_tesseract_executable(load_ocr_settings(path).tesseract.executable)
    sensitivity = load_id_list(args.sensitivity_ids)
    if args.sensitivity_all:
        sensitivity = {r["image_id"] for r in rows}
    variants = list(args.variants) if args.variants else list(GROUPS[args.group])
    unknown = set(variants) - set(GROUPS[args.group])
    if unknown:
        log.error("variants %s are not in group %s", sorted(unknown), args.group)
        return 1
    save_ids = load_id_list(args.save_image_ids)

    meta = environment_record(args)
    meta["n_images_in_shard"] = len(rows)
    meta["started"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out / f"run_meta_{tag}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    log.info("group=%s variants=%s conditions=%s images=%d workers=%d gpu=%s",
             args.group, variants, args.conditions, len(rows), args.workers, args.use_gpu)

    tasks = []
    for row in rows:  # both conditions of an image are adjacent so partial runs stay balanced
        for condition in args.conditions:
            tasks.append({
                "row": row, "condition": condition, "group": args.group,
                "variants": variants, "score_baseline": args.group in ("classical", "explore"),
                "dataset_root": str(root), "sim_root": str(args.sim_root), "output_dir": str(out),
                "pipeline_config": str(args.pipeline_config),
                "models_config": str(args.models_config) if args.models_config else None,
                "base_dir": ".", "max_long_edge": args.max_long_edge, "ocr_configs": ocr_configs, "primary_ocr": "psm11",
                "sensitivity_ids": sensitivity, "save_image_ids": save_ids, "overwrite": args.overwrite,
                "retry_errors": args.retry_errors,
            })

    started = time.time()
    done = errors = resumed = 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_matrix_worker,
                             initargs=(args.use_gpu,)) as pool:
        futures = {pool.submit(process_item, t): (t["condition"], t["row"]["image_id"]) for t in tasks}
        for future in as_completed(futures):
            condition, image_id = futures[future]
            try:
                result = future.result()
            except Exception as exc:  # worker crash (e.g. killed); the record is simply absent -> retried on resume
                errors += 1
                log.error("%s/%s worker failure: %s", condition, image_id, exc)
                continue
            done += 1
            resumed += bool(result.get("resumed"))
            if result.get("error"):
                errors += 1
                log.error("%s/%s ERROR: %s", condition, image_id, result["error"])
            if done % 25 == 0 or done == len(tasks):
                rate = (done - resumed) / max(time.time() - started, 1e-9) * 60
                log.info("[%d/%d] done (resumed %d, errors %d) %.1f items/min", done, len(tasks), resumed, errors, rate)
    log.info("finished %d items, %d errors, %.1f min", done, errors, (time.time() - started) / 60)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
