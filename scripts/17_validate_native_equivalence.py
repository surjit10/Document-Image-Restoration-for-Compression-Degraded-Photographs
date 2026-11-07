#!/usr/bin/env python3
"""Verify that the execution optimisation (display-only smooth rendering disabled) leaves every
pipeline output bit-identical, on native-resolution captures of both phones.

For each image the classical variants are run with the frozen configs/c0.yaml (rendering on) and
with configs/execution/c0_no_display_render.yaml (rendering off); every stage image of every variant is compared.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from src.dataset.smartdoc_qa import locate_dataset_root, read_manifest
from src.evaluation.smartdoc_experiment import prepare_capture
from src.pipeline.c0_configuration import load_c0_config
from src.pipeline.runner import STANDARD_VARIANTS, StageCache, run_variants

VARIANTS = ["C0", "A1", "A2", "A3", "A4"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=Path("data/manifests/smartdoc_qa.csv"))
    p.add_argument("--image-ids", nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    root = locate_dataset_root(a.dataset_root)
    rows = {r["image_id"]: r for r in read_manifest(a.manifest)}
    full = load_c0_config("configs/c0.yaml")
    lean = load_c0_config("configs/execution/c0_no_display_render.yaml")
    report = []
    for image_id in a.image_ids:
        image, metadata, info = prepare_capture(root / rows[image_id]["image_path"], "fixed", 0)
        timings = {}
        results = {}
        for name, cfg in (("rendering_on", full), ("rendering_off", lean)):
            t0 = time.perf_counter()
            results[name] = run_variants(image_id, image, metadata, cfg,
                                         [STANDARD_VARIANTS[v] for v in VARIANTS], cache=StageCache())
            timings[name] = round(time.perf_counter() - t0, 2)
        entry = {"image_id": image_id, "shape": list(image.shape), "seconds": timings, "variants": {}}
        for v in VARIANTS:
            ra, rb = results["rendering_on"][v], results["rendering_off"][v]
            same = {"succeeded_equal": ra.succeeded == rb.succeeded}
            for stage in ra.stages:
                ia, ib = ra.stages[stage].image, rb.stages[stage].image
                same[stage] = bool(ia is None and ib is None or (ia is not None and ib is not None and np.array_equal(ia, ib)))
            entry["variants"][v] = same
        entry["all_identical"] = all(all(s.values()) for s in entry["variants"].values())
        report.append(entry)
        print(image_id, "identical" if entry["all_identical"] else "DIFFERENT", timings, flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0 if all(e["all_identical"] for e in report) else 1


if __name__ == "__main__":
    raise SystemExit(main())
