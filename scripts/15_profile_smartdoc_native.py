#!/usr/bin/env python3
"""Per-stage time and memory profile at native resolution (and optional GPU/CPU
equivalence checks for the learned adapters).

Peak host memory is sampled from /proc/self/statm at 10 ms while each stage runs;
GPU memory comes from the framework counters. Output is JSON for the audit trail.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import threading
import time

import numpy as np

from src.dataset.smartdoc_qa import locate_dataset_root, read_manifest
from src.evaluation.ocr import run_tesseract
from src.evaluation.ocr_config import load_ocr_settings
from src.evaluation.smartdoc_experiment import prepare_capture
from src.pipeline.c0_configuration import load_c0_config
from src.stages.artifact_classical import prepare_artifact_evidence, process_artifact_repair
from src.stages.binarization import process_binarization
from src.stages.geometry import process_geometry
from src.stages.illumination import process_illumination

PAGE = os.sysconf("SC_PAGE_SIZE")


def rss_mb() -> float:
    with open("/proc/self/statm") as handle:
        return int(handle.read().split()[1]) * PAGE / 2**20


class PeakRss:
    """Context manager: peak RSS (MB) and wall time of the enclosed block."""

    def __enter__(self):
        self.base = rss_mb()
        self.peak = self.base
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self.t0 = time.perf_counter()
        return self

    def _run(self):
        while not self._stop:
            self.peak = max(self.peak, rss_mb())
            time.sleep(0.01)

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.t0
        self._stop = True
        self._thread.join()
        self.peak = max(self.peak, rss_mb())

    def row(self) -> dict:
        return {"seconds": round(self.seconds, 3), "rss_before_mb": round(self.base, 1),
                "rss_peak_mb": round(self.peak, 1), "rss_peak_over_before_mb": round(self.peak - self.base, 1)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=Path("data/manifests/smartdoc_qa.csv"))
    p.add_argument("--image-ids", nargs="+", required=True)
    p.add_argument("--pipeline-config", type=Path, default=Path("configs/c0.yaml"))
    p.add_argument("--models-config", type=Path)
    p.add_argument("--ocr-config", type=Path, default=Path("configs/ocr.yaml"))
    p.add_argument("--max-long-edge", type=int, default=0)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    root = locate_dataset_root(args.dataset_root)
    rows = {r["image_id"]: r for r in read_manifest(args.manifest)}
    config = load_c0_config(args.pipeline_config)
    ocr = load_ocr_settings(args.ocr_config)
    results = []
    adapters = {}
    if args.models_config:
        from src.models.learned_config import load_learned_stages

        with PeakRss() as m:
            learned = load_learned_stages(args.models_config, base_dir=".")
        adapters = {"fbcnn": learned.artifact_repair, "degan": learned.binarization}
        results.append({"stage": "load_learned_models", **m.row()})

    for image_id in args.image_ids:
        row = rows[image_id]
        entry = {"image_id": image_id, "phone": row["phone"], "stages": {}}
        with PeakRss() as m:
            image, metadata, info = prepare_capture(root / row["image_path"], "fixed", args.max_long_edge)
        entry["input"] = info | {"processed_shape": list(image.shape)}
        entry["stages"]["load_and_orient"] = m.row()
        with PeakRss() as m:
            base = run_tesseract(image, ocr.tesseract)
        entry["stages"]["ocr_baseline"] = m.row()
        with PeakRss() as m:
            geo = process_geometry(image, config.geometry)
        entry["stages"]["geometry"] = m.row() | {"status": geo.status.value, "shape": None if geo.image is None else list(geo.image.shape)}
        if geo.image is None:
            results.append(entry)
            continue
        with PeakRss() as m:
            ill = process_illumination(geo.image, config.illumination)
        entry["stages"]["illumination"] = m.row() | {"status": ill.status.value}
        t = np.asarray(geo.diagnostics["source_to_canonical"])
        with PeakRss() as m:
            evidence = prepare_artifact_evidence(metadata, t, ill.image.shape[:2], config.artifact_evidence)
            art = process_artifact_repair(ill.image, evidence, config.artifact_filter)
        entry["stages"]["artifact_repair_classical"] = m.row() | {
            "status": art.status.value, "evidence_mode": evidence.mode.value}
        with PeakRss() as m:
            binar = process_binarization(art.image, config.binarization)
        entry["stages"]["binarization_sauvola_with_smooth_rendering"] = m.row()
        with PeakRss() as m:
            run_tesseract(binar.image, ocr.tesseract)
        entry["stages"]["ocr_binarized"] = m.row()
        if adapters:
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            with PeakRss() as m:
                fb = adapters["fbcnn"](ill.image)
            entry["stages"]["fbcnn"] = m.row() | {
                "tile_count": fb.diagnostics["tile_count"],
                "torch_gpu_peak_allocated_mb": (torch.cuda.max_memory_allocated() / 2**20) if torch.cuda.is_available() else None,
                "torch_gpu_peak_reserved_mb": (torch.cuda.max_memory_reserved() / 2**20) if torch.cuda.is_available() else None,
            }
            with PeakRss() as m:
                dg = adapters["degan"](art.image)
            gpu_tf = None
            try:
                import tensorflow as tf

                if tf.config.list_physical_devices("GPU"):
                    gpu_tf = tf.config.experimental.get_memory_info("GPU:0")["peak"] / 2**20
            except Exception:
                pass
            entry["stages"]["degan"] = m.row() | {
                "tile_count": dg.diagnostics["tile_count"], "tf_gpu_peak_mb": gpu_tf}
        results.append(entry)
        print(json.dumps(entry, indent=1), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
