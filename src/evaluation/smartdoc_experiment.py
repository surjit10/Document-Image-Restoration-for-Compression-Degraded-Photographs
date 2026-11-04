"""OCR-based restoration experiment on SmartDoc-QA captures.

Differences from ``experiments.run_experiment`` (which is built around the
WhatsApp original/transmitted pairs) and why they exist:

* There is no untransmitted "original photo" of the same scene, so there is no
  ceiling reference and no recovery fraction. The reference is the dataset's own
  manually keyed transcription; the baseline is OCR of the unrestored capture.
* Capture orientation is handled once, identically for baseline and restored
  paths, by treating every capture as if its EXIF orientation were
  ``CAPTURE_EXIF_ORIENTATION`` (see ``src.dataset.smartdoc_qa``). The metadata
  handed to the artifact-repair stage is updated to match, which is exactly how
  the pipeline already treats a real EXIF rotation tag.

The restoration stages, their configuration, the runner, the OCR wrapper and
the CER/WER code are the existing ones; nothing in them is changed.
"""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import time
import traceback
from typing import Any, Sequence

import numpy as np

from src.core.image_io import load_rgb_image, orient_array, save_png
from src.dataset.jpeg_parser import extract_image_metadata
from src.dataset.smartdoc_qa import (
    CAPTURE_EXIF_ORIENTATION,
    SmartDocError,
    load_transcript,
)
from src.evaluation.edit_distance import levenshtein_distance
from src.evaluation.ocr import run_tesseract
from src.evaluation.text_normalization import normalize_text
from src.evaluation.ocr_config import OcrSettings, load_ocr_settings
from src.pipeline.c0_configuration import load_c0_config
from src.pipeline.classical import save_run
from src.pipeline.runner import (
    STANDARD_VARIANTS,
    StageCache,
    json_compatible,
    run_variants,
)

BASELINE = "baseline_capture"
ROTATIONS = ("fixed", "none")


def prepare_capture(
    image_path: Path, rotation: str, max_long_edge: int = 0
) -> tuple[np.ndarray, Any, dict[str, Any]]:
    """Load a capture and apply the dataset-level working-resolution and orientation.

    ``max_long_edge`` > 0 downscales (area interpolation, never upscales) so the
    long edge is at most that many pixels. The identical array feeds the OCR
    baseline and the pipeline. Once pixels are resampled, the file's JPEG
    quantization tables and 8x8 grid no longer describe the image, so metadata
    is withheld and the artifact stage uses its declared metadata-free fallback.

    The stored EXIF tag is required to be absent or 1 so the dataset orientation
    can never stack on top of a real rotation tag.
    """

    if rotation not in ROTATIONS:
        raise SmartDocError(f"rotation must be one of {ROTATIONS}")
    if max_long_edge < 0:
        raise SmartDocError("max_long_edge must be non-negative")
    image = load_rgb_image(image_path)  # applies any real EXIF orientation
    metadata = extract_image_metadata(image_path)
    if metadata.exif_orientation not in (None, 1):
        raise SmartDocError(
            f"{image_path.name} carries EXIF orientation {metadata.exif_orientation}; "
            "refusing to stack the dataset orientation on top of it"
        )
    info: dict[str, Any] = {
        "capture_rotation": rotation,
        "native_shape": list(image.shape),
    }
    resized = False
    long_edge = max(image.shape[:2])
    if max_long_edge and long_edge > max_long_edge:
        import cv2

        scale = max_long_edge / long_edge
        size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        resized = True
    info["max_long_edge"] = max_long_edge
    info["resized"] = resized
    if rotation == "fixed":
        image = orient_array(image, CAPTURE_EXIF_ORIENTATION)
        info["assumed_exif_orientation"] = CAPTURE_EXIF_ORIENTATION
        if not resized:
            metadata = replace(metadata, exif_orientation=CAPTURE_EXIF_ORIENTATION)
    if resized:
        metadata = None  # JPEG grid evidence no longer applies to resampled pixels
    info["jpeg_metadata_supplied"] = metadata is not None
    return image, metadata, info


def _stage_log(result: Any) -> dict[str, Any]:
    log: dict[str, Any] = {}
    for name, stage in result.stages.items():
        entry: dict[str, Any] = {
            "status": stage.status.value,
            "method": stage.method.value,
            "runtime_ms": stage.runtime_ms,
            "warnings": list(stage.warnings),
        }
        diagnostics = stage.diagnostics
        if name == "geometry":
            entry["page_quadrilateral_found"] = "corners" in diagnostics
            for key in ("page_area_ratio", "median_angle_degrees", "detected_line_count",
                        "accepted_angle_count"):
                if key in diagnostics:
                    entry[key] = diagnostics[key]
            if "rejected" in diagnostics:
                entry["rejected_contours"] = diagnostics["rejected"]
        if name == "illumination":
            for key in ("clipping_fraction", "background_kernel_size", "selected_polarity"):
                if key in diagnostics:
                    entry[key] = diagnostics[key]
        if name == "artifact_repair":
            for key in ("evidence_mode", "raw_quantization_severity",
                        "mapped_severity_strength", "alpha_mean"):
                if key in diagnostics:
                    entry[key] = diagnostics[key]
        log[name] = json_compatible(entry)
    return log


try:  # optional exact accelerator; results are identical to the repository's DP
    from rapidfuzz.distance import Levenshtein as _RapidLevenshtein
except ImportError:  # pragma: no cover - exercised when the extra is not installed
    _RapidLevenshtein = None


def edit_distance(reference: Sequence[Any], hypothesis: Sequence[Any]) -> int:
    """Levenshtein distance; rapidfuzz when installed, else the repository's DP.

    SmartDoc-QA pages carry thousands of characters, which makes the pure-Python
    DP the dominant cost. Both paths implement unit-cost Levenshtein and are
    asserted equal in tests/test_smartdoc_qa.py.
    """

    if _RapidLevenshtein is not None:
        return int(_RapidLevenshtein.distance(reference, hypothesis))
    return levenshtein_distance(reference, hypothesis)


def error_rates(
    reference_text: str, predicted_text: str, policy: Any
) -> dict[str, Any]:
    """CER/WER with the repository's normalisation and definitions."""

    reference = normalize_text(reference_text, policy)
    predicted = normalize_text(predicted_text, policy)
    char_distance = edit_distance(list(reference), list(predicted))
    ref_words, hyp_words = reference.split(), predicted.split()
    word_distance = edit_distance(ref_words, hyp_words)
    return {
        "cer": char_distance / len(reference) if reference else None,
        "cer_edit_distance": char_distance,
        "reference_chars": len(reference),
        "wer": word_distance / len(ref_words) if ref_words else None,
        "wer_edit_distance": word_distance,
        "reference_words": len(ref_words),
        "predicted_chars": len(predicted),
    }


def _score(
    label: str,
    image: np.ndarray,
    reference_text: str,
    ocr_sets: dict[str, OcrSettings],
    document_id: str,
    out_dir: Path | None,
) -> dict[str, Any]:
    scores: dict[str, Any] = {}
    for ocr_name, settings in ocr_sets.items():
        ocr = run_tesseract(image, settings.tesseract)
        scores[ocr_name] = error_rates(reference_text, ocr.text, settings.normalization)
        scores[ocr_name]["ocr_runtime_ms"] = ocr.runtime_ms
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"ocr_{label}_{ocr_name}.txt").write_text(ocr.text, encoding="utf-8")
    return scores


def process_capture(task: dict[str, Any]) -> dict[str, Any]:
    """Process one manifest row; never raises (errors are returned as data)."""

    row = task["row"]
    image_id = row["image_id"]
    record_path = Path(task["output_dir"]) / "records" / f"{image_id}.json"
    if record_path.exists() and not task["overwrite"]:
        return json.loads(record_path.read_text(encoding="utf-8")) | {"resumed": True}

    started = time.perf_counter()
    result_row: dict[str, Any] = {"image_id": image_id, "row": row, "error": None}
    try:
        import cv2

        cv2.setNumThreads(1)
        root = Path(task["dataset_root"])
        config = load_c0_config(task["pipeline_config"])
        ocr_sets = {name: load_ocr_settings(path) for name, path in task["ocr_configs"].items()}
        variants = [STANDARD_VARIANTS[name] for name in task["variants"]]
        reference = load_transcript(root, row["transcript_path"])

        t0 = time.perf_counter()
        image, metadata, rotation_info = prepare_capture(
            root / row["image_path"], task["rotation"], task["max_long_edge"]
        )
        result_row["load_ms"] = (time.perf_counter() - t0) * 1000.0
        result_row["rotation"] = rotation_info
        result_row["processed_shape"] = list(image.shape)

        artefacts = Path(task["output_dir"]) / "artefacts" / image_id
        save_mode = task["save_stages"]

        result_row["baseline"] = _score(
            BASELINE, image, reference, ocr_sets, image_id,
            artefacts if save_mode != "none" else None,
        )

        results = run_variants(
            image_id, image, metadata, config, variants, cache=StageCache()
        )
        result_row["variants"] = {}
        for name, run in results.items():
            entry: dict[str, Any] = {
                "succeeded": run.succeeded,
                "failure_reason": run.failure_reason,
                "stopped_after": run.stopped_after,
                "stages": _stage_log(run),
                "pipeline_runtime_ms": sum(s.runtime_ms for s in run.stages.values()),
            }
            if run.succeeded and run.final_image is not None:
                entry["ocr"] = _score(
                    name, run.final_image, reference, ocr_sets, image_id,
                    artefacts if save_mode != "none" else None,
                )
                entry["final_foreground_fraction"] = float(np.mean(run.final_image == 0))
            if save_mode == "all":
                save_run(run, config, artefacts / name, overwrite=True)
            elif save_mode == "final" and run.final_image is not None:
                save_png(artefacts / f"{name}_final.png", run.final_image)
            result_row["variants"][name] = entry
    except Exception as exc:  # recorded, never swallowed silently
        result_row["error"] = f"{type(exc).__name__}: {exc}"
        result_row["traceback"] = traceback.format_exc()
    result_row["total_seconds"] = time.perf_counter() - started
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(
        json.dumps(json_compatible(result_row), indent=1, sort_keys=True), encoding="utf-8"
    )
    return result_row


def init_worker() -> None:
    """Keep every worker single-threaded so parallelism is across images."""

    os.environ["OMP_THREAD_LIMIT"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"


def select_stratified_subset(
    rows: Sequence[dict[str, str]], *, seed: int, total: int
) -> list[dict[str, str]]:
    """Deterministic stratified subset of at most ``total`` captures.

    Strata are (category, distortion family). Picks are made in rounds: round r
    takes one capture from every stratum (strata visited in a seeded order),
    alternating phones between rounds and never repeating a document inside a
    stratum, until ``total`` captures are chosen. Every stratum is therefore
    represented before any stratum is represented twice.
    """

    rng = np.random.default_rng(seed)
    strata: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in rows:
        strata.setdefault((row["category"], row["distortion_family"]), []).append(row)
    keys = sorted(strata)
    visiting = [keys[int(i)] for i in rng.permutation(len(keys))]
    used_documents: dict[tuple[str, str], set[str]] = {k: set() for k in keys}
    chosen: list[dict[str, str]] = []
    for round_number in range(8):
        wanted_phone = ("Samsung_phone", "Nokia_phone")[round_number % 2]
        for key in visiting:
            if len(chosen) >= total:
                return chosen
            candidates = [
                r for r in strata[key]
                if r["document_id"] not in used_documents[key] and r["phone"] == wanted_phone
            ]
            if not candidates:
                continue
            row = candidates[int(rng.integers(len(candidates)))]
            used_documents[key].add(row["document_id"])
            chosen.append(row)
    return chosen
