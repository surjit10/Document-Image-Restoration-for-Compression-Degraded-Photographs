#!/usr/bin/env python3
"""Compare CPU and GPU execution of the learned adapters (FBCNN, DE-GAN) and time them.

Crops (default 1024x1024) are run on both devices to bound the CPU cost; full native-resolution
images are run on the GPU only (timing and GPU memory). Inputs are the real pipeline inputs:
FBCNN receives the illumination output, DE-GAN the classical artifact-repair output.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from src.dataset.smartdoc_qa import locate_dataset_root, read_manifest
from src.evaluation.smartdoc_experiment import prepare_capture
from src.models.learned_config import load_learned_stages
from src.pipeline.c0_configuration import load_c0_config
from src.stages.artifact_classical import prepare_artifact_evidence, process_artifact_repair
from src.stages.geometry import process_geometry
from src.stages.illumination import process_illumination


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=Path("data/manifests/smartdoc_qa.csv"))
    p.add_argument("--image-ids", nargs="+", required=True)
    p.add_argument("--cpu-config", type=Path, default=Path("configs/models.yaml"))
    p.add_argument("--gpu-config", type=Path, default=Path("configs/models_gpu.yaml"))
    p.add_argument("--crop", type=int, default=1024)
    p.add_argument("--pipeline-config", type=Path, default=Path("configs/execution/c0_no_display_render.yaml"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()

    import torch

    torch.set_num_threads(8)
    root = locate_dataset_root(a.dataset_root)
    rows = {r["image_id"]: r for r in read_manifest(a.manifest)}
    cfg = load_c0_config(a.pipeline_config)
    cpu = load_learned_stages(a.cpu_config, base_dir=".")
    gpu = load_learned_stages(a.gpu_config, base_dir=".")
    assert next(gpu.artifact_repair._model.parameters()).device.type == "cuda"
    report = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "images": []}
    for image_id in a.image_ids:
        image, metadata, info = prepare_capture(root / rows[image_id]["image_path"], "fixed", 0)
        geo = process_geometry(image, cfg.geometry)
        if geo.image is None:
            report["images"].append({"image_id": image_id, "note": "geometry failed; skipped"})
            continue
        ill = process_illumination(geo.image, cfg.illumination)
        ev = prepare_artifact_evidence(metadata, np.asarray(geo.diagnostics["source_to_canonical"]),
                                       ill.image.shape[:2], cfg.artifact_evidence)
        art = process_artifact_repair(ill.image, ev, cfg.artifact_filter)
        h, w = ill.image.shape[:2]
        y0, x0 = max(0, h // 2 - a.crop // 2), max(0, w // 2 - a.crop // 2)
        sl = (slice(y0, y0 + a.crop), slice(x0, x0 + a.crop))
        entry = {"image_id": image_id, "native_after_geometry": [h, w], "crop": a.crop}
        fb_in, dg_in = np.ascontiguousarray(ill.image[sl]), np.ascontiguousarray(art.image[sl])

        for name, adapter_c, adapter_g, data in (("fbcnn", cpu.artifact_repair, gpu.artifact_repair, fb_in),
                                                 ("degan", cpu.binarization, gpu.binarization, dg_in)):
            adapter_g(data)  # warm-up (cuDNN autotune/JIT) so timing is steady-state
            t0 = time.perf_counter(); rc = adapter_c(data); tc = time.perf_counter() - t0
            t0 = time.perf_counter(); rg = adapter_g(data); tg = time.perf_counter() - t0
            diff = np.abs(rc.image.astype(np.int16) - rg.image.astype(np.int16))
            entry[name] = {"cpu_seconds": round(tc, 3), "gpu_seconds": round(tg, 3), "speedup": round(tc / tg, 1),
                           "pixels_differing_fraction": float((diff > 0).mean()), "max_abs_diff": int(diff.max()),
                           "mean_abs_diff": float(diff.mean())}
        # full native image on the GPU only
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter(); fb = gpu.artifact_repair(ill.image); t_fb = time.perf_counter() - t0
        peak_fb = torch.cuda.max_memory_allocated() / 2**20
        t0 = time.perf_counter(); dg = gpu.binarization(art.image); t_dg = time.perf_counter() - t0
        entry["full_native_gpu"] = {"fbcnn_seconds": round(t_fb, 2), "fbcnn_tiles": fb.diagnostics["tile_count"],
                                    "fbcnn_torch_peak_alloc_mb": round(peak_fb, 0),
                                    "degan_seconds": round(t_dg, 2), "degan_tiles": dg.diagnostics["tile_count"],
                                    "fbcnn_predicted_quality_mean": fb.diagnostics["predicted_jpeg_quality_mean"]}
        report["images"].append(entry)
        print(json.dumps(entry), flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
