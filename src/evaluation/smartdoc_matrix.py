"""Full experiment matrix on SmartDoc-QA: {capture-only, simulated WhatsApp
transmission} x {baseline, C0, C3, C4, C34, A1-A4}.

Conditions
----------
``capture_only``
    The SmartDoc-QA capture as shipped (already a camera JPEG). No additional
    transmission compression. Dataset orientation; processed at native
    resolution (``max_long_edge`` = 0, no cap). The capture's own JPEG
    metadata is supplied to the pipeline because no pixels are resampled.
``sim_whatsapp_2026``
    The same capture first passed through the project's channel simulator
    (``src.dataset.channel_simulator``, preset ``whatsapp_2026``: long edge
    1600 px, Lanczos downscale, the quantization table measured in the 24
    real WhatsApp image-mode files, 4:2:0 chroma, metadata dropped). This is a
    *simulation*; nothing was sent through the WhatsApp application. The
    simulator receives the native-resolution capture; its own downscale to a
    1600 px long edge is part of the simulated channel. The simulated file is a real JPEG whose 8x8 grid is intact, so its metadata is
    given to the pipeline (quantization-aware artifact repair), as for real
    transmitted files in the original project.

Both conditions apply the same dataset-level orientation, the same OCR, the same
transcript and the same frozen restoration configuration.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import time
import traceback
from typing import Any

import numpy as np
from PIL import Image
from PIL.JpegImagePlugin import get_sampling

from src.core.image_io import load_rgb_image, save_png
from src.dataset.channel_simulator import PRESETS, WHATSAPP_2026_TABLE, ChannelConfig, transmit_bytes
from src.dataset.smartdoc_qa import load_transcript
from src.evaluation.ocr_config import OcrSettings, load_ocr_settings
from src.evaluation.smartdoc_experiment import BASELINE, _score, prepare_capture
from src.pipeline.c0_configuration import load_c0_config
from src.pipeline.runner import STANDARD_VARIANTS, StageCache, StageChoice, Variant, json_compatible, run_variants

CAPTURE_ONLY = "capture_only"
SIM_WHATSAPP = "sim_whatsapp_2026"
RESIZED_CONTROL = "resized_nojpeg_control"
CONDITIONS = (CAPTURE_ONLY, SIM_WHATSAPP)  # the required matrix
ALL_CONDITIONS = (CAPTURE_ONLY, SIM_WHATSAPP, RESIZED_CONTROL)  # + resolution-matched sensitivity control
SIM_PRESET = {SIM_WHATSAPP: "whatsapp_2026"}

# Variant groups (independent jobs; each group re-derives its own shared prefix).
GROUPS = {
    "classical": ("C0", "A1", "A2", "A3", "A4"),
    "learned": ("C3", "C4", "C34"),
    # Exploratory group (added after seeing that removing illumination and/or binarisation helped at ~1,600 px):
    # A24 = geometry + artifact repair only (illumination and binarisation removed).
    "explore": ("C0", "A2", "A4", "A24"),
}
ALL_VARIANTS = {**STANDARD_VARIANTS,
                "A24": Variant("A24", StageChoice.CLASSICAL, StageChoice.REMOVED, StageChoice.CLASSICAL, StageChoice.REMOVED)}
NATIVE_RESOLUTION = 0  # no working-resolution cap (the earlier 2048 px cap was a 2 GiB-memory workaround)


# --------------------------------------------------------------------------
# Simulated transmission
# --------------------------------------------------------------------------
def simulator_scale(width: int, height: int, config: ChannelConfig) -> float:
    """Scale factor the simulator applies to one image (mirrors ``_encode``)."""

    long_edge = max(width, height)
    scale = config.max_long_edge / long_edge
    if (
        config.halving_min_long_edge is not None
        and config.halving_min_long_edge <= long_edge / 2 <= config.max_long_edge
    ):
        scale = 0.5
    return scale


def _psnr(reference: np.ndarray, test: np.ndarray) -> float:
    mse = float(np.mean((reference.astype(np.float64) - test.astype(np.float64)) ** 2))
    return math.inf if mse == 0 else 10.0 * math.log10(255.0**2 / mse)


def simulation_info(sim_path: Path, source_image: np.ndarray, config: ChannelConfig,
                    simulated_pixels: np.ndarray) -> dict[str, Any]:
    """Facts that show the simulator really ran, plus aligned fidelity metrics.

    Fidelity reference: the *same capture* resized exactly as the simulator
    resizes it, but not JPEG-encoded. This is an aligned reference for the
    channel's compression only. It is not a ground truth for restoration
    outputs, and no such reference exists for the binarized outputs.
    """

    from skimage.metrics import structural_similarity

    with Image.open(sim_path) as handle:
        quantization = {str(k): [int(v) for v in values] for k, values in handle.quantization.items()}
        sampling = get_sampling(handle)
        progressive = bool(handle.info.get("progressive") or handle.info.get("progression"))
        exif_present = bool(handle.getexif())
        size = handle.size
    height, width = source_image.shape[:2]
    scale = simulator_scale(width, height, config)
    expected = (max(1, round(width * scale)), max(1, round(height * scale))) if scale < 1.0 else (width, height)
    reference = source_image
    if scale < 1.0:
        reference = np.asarray(
            Image.fromarray(source_image).resize(expected, Image.Resampling.LANCZOS), dtype=np.uint8
        )
    table = list(config.quantization_table) if config.quantization_table else None
    gray_reference = np.asarray(Image.fromarray(reference).convert("L"))
    gray_simulated = np.asarray(Image.fromarray(simulated_pixels).convert("L"))
    return {
        "preset": config.name,
        "source_size_wh": [width, height],
        "simulated_size_wh": list(size),
        "expected_size_wh": list(expected),
        "size_matches_expected": tuple(size) == tuple(expected),
        "scale": scale,
        "file_bytes": sim_path.stat().st_size,
        "quantization_tables_ids": sorted(quantization),
        "luminance_table_matches_preset": bool(table is not None and quantization.get("0") == table),
        "chroma_table_matches_preset": bool(table is not None and quantization.get("1") == table),
        "pillow_sampling_code": sampling,  # 2 = 4:2:0
        "progressive": progressive,
        "exif_present": exif_present,
        "psnr_vs_resized_capture_db": _psnr(reference, simulated_pixels),
        "ssim_gray_vs_resized_capture": float(
            structural_similarity(gray_reference, gray_simulated, data_range=255)
        ),
    }


def ensure_simulated(source: Path, destination: Path, preset: str) -> dict[str, Any]:
    """Create (atomically) or reuse the simulated transmission of one capture.

    Deterministic: the simulator has no randomness, so reuse equals regeneration.
    """

    config = PRESETS[preset]
    sidecar = destination.with_suffix(".sim.json")
    if destination.is_file() and sidecar.is_file():
        return json.loads(sidecar.read_text(encoding="utf-8"))
    destination.parent.mkdir(parents=True, exist_ok=True)
    image = load_rgb_image(source)  # same loader transmit_file uses
    payload = transmit_bytes(image, config)  # the project's simulator
    temporary = destination.with_name(f"{destination.name}.{os.getpid()}.tmp")  # unique: groups may race
    temporary.write_bytes(payload)
    simulated = load_rgb_image(temporary)
    os.replace(temporary, destination)
    info = simulation_info(destination, image, config, simulated)
    sidecar_tmp = sidecar.with_name(f"{sidecar.name}.{os.getpid()}.tmp")
    sidecar_tmp.write_text(json.dumps(json_compatible(info), indent=1), encoding="utf-8")
    os.replace(sidecar_tmp, sidecar)
    return info


def prepare_resized_control(source: Path, preset: str) -> tuple[np.ndarray, None, dict[str, Any]]:
    """Resolution-matched, JPEG-free control for the simulated condition.

    Applies exactly the simulator's resize (same scale rule, Lanczos) to the capture and
    stops there: no JPEG encoding, so the only difference from the simulated condition is the
    compression itself, and the only difference from capture-only is the downscale. Pixels
    stay in memory (never stored lossy). No JPEG file exists, so no quantization metadata is
    supplied and the artifact stage uses its declared metadata-free fallback.
    """

    from src.core.image_io import orient_array
    from src.dataset.smartdoc_qa import CAPTURE_EXIF_ORIENTATION

    config = PRESETS[preset]
    image = load_rgb_image(source)
    native = list(image.shape)
    scale = simulator_scale(image.shape[1], image.shape[0], config)
    if scale < 1.0:
        size = (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale)))
        image = np.asarray(Image.fromarray(image).resize(size, Image.Resampling.LANCZOS), dtype=np.uint8)
    image = orient_array(image, CAPTURE_EXIF_ORIENTATION)
    return image, None, {
        "capture_rotation": "fixed", "native_shape": native, "max_long_edge": config.max_long_edge,
        "resized": scale < 1.0, "simulator_scale": scale, "assumed_exif_orientation": CAPTURE_EXIF_ORIENTATION,
        "jpeg_metadata_supplied": False, "control": "simulator resize only, no JPEG encoding",
    }


# --------------------------------------------------------------------------
# Per-item processing
# --------------------------------------------------------------------------
_STATE: dict[str, Any] = {}


def init_matrix_worker(use_gpu: bool) -> None:
    """Single-threaded CPU libraries; deterministic, memory-friendly GPU use."""

    os.environ["OMP_THREAD_LIMIT"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    if use_gpu:
        os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
        os.environ["TF_DETERMINISTIC_OPS"] = "1"
        os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import cv2

    cv2.setNumThreads(1)
    if use_gpu:
        import torch

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.set_num_threads(1)


def _gpu_name(learned: Any) -> str | None:
    """Name of the GPU the learned adapters actually run on (None if CPU or no learned stage)."""

    if learned is None or learned.artifact_repair is None:
        return None
    try:
        import torch

        param = next(learned.artifact_repair._model.parameters())
        return torch.cuda.get_device_name(param.device) if param.device.type == "cuda" else None
    except Exception:
        return None


def _worker_resources(task: dict[str, Any]) -> dict[str, Any]:
    key = json.dumps([task["pipeline_config"], task["models_config"], task["variants"],
                      sorted(task["ocr_configs"].items())], sort_keys=True)
    if _STATE.get("key") != key:
        variants = [ALL_VARIANTS[name] for name in task["variants"]]
        learned = None
        if task["models_config"]:
            from src.models.learned_config import load_learned_stages
            from src.pipeline.runner import StageChoice

            need_repair = any(v.artifact_repair == StageChoice.LEARNED for v in variants)
            need_binary = any(v.binarization == StageChoice.LEARNED for v in variants)
            if need_repair or need_binary:
                learned = load_learned_stages(
                    task["models_config"], base_dir=task["base_dir"],
                    artifact_repair=need_repair, binarization=need_binary,
                )
        _STATE.clear()
        _STATE.update({
            "key": key,
            "config": load_c0_config(task["pipeline_config"]),
            "variants": variants,
            "learned": learned,
            "ocr_sets": {name: load_ocr_settings(path) for name, path in task["ocr_configs"].items()},
            "gpu_name": _gpu_name(learned),
        })
    return _STATE


def stage_log(result: Any) -> dict[str, Any]:
    """Per-stage status, timing and the diagnostics needed for failure analysis."""

    log: dict[str, Any] = {}
    for name, stage in result.stages.items():
        entry: dict[str, Any] = {
            "status": stage.status.value, "method": stage.method.value,
            "runtime_ms": stage.runtime_ms, "warnings": list(stage.warnings),
        }
        d = stage.diagnostics
        if name == "geometry":
            entry["page_quadrilateral_found"] = "corners" in d
            for key in ("page_area_ratio", "median_angle_degrees", "detected_line_count",
                        "accepted_angle_count", "rejected"):
                if key in d:
                    entry[key] = d[key]
        elif name == "illumination":
            for key in ("clipping_fraction", "background_kernel_size", "selected_polarity"):
                if key in d:
                    entry[key] = d[key]
        elif name == "artifact_repair":
            for key in ("evidence_mode", "raw_quantization_severity", "mapped_severity_strength",
                        "alpha_mean", "predicted_jpeg_quality_mean", "predicted_jpeg_quality_min",
                        "predicted_jpeg_quality_max", "tile_count"):
                if key in d:
                    entry[key] = d[key]
        elif name == "binarization":
            for key in ("foreground_pixel_count", "foreground_fraction", "tile_count"):
                if key in d:
                    entry[key] = d[key]
        log[name] = json_compatible(entry)
    return log


def record_path(output_dir: Path, condition: str, group: str, image_id: str) -> Path:
    return output_dir / "records" / condition / group / f"{image_id}.json"


def process_item(task: dict[str, Any]) -> dict[str, Any]:
    """Process one (condition, group, image). Never raises; failures are data."""

    row = task["row"]
    image_id = row["image_id"]
    condition = task["condition"]
    group = task["group"]
    output_dir = Path(task["output_dir"])
    path = record_path(output_dir, condition, group, image_id)
    if path.exists() and not task["overwrite"]:
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
            if not (previous.get("error") and task.get("retry_errors")):
                return previous | {"resumed": True}
        except json.JSONDecodeError:
            pass  # a torn record is recomputed

    started = time.perf_counter()
    import platform

    record: dict[str, Any] = {
        "image_id": image_id, "condition": condition, "group": group, "row": row,
        "variants_requested": task["variants"], "error": None, "host": platform.node(),
        "gpu": _STATE.get("gpu_name"),
    }
    try:
        res = _worker_resources(task)
        record["gpu"] = _STATE.get("gpu_name")
        root = Path(task["dataset_root"])
        reference = load_transcript(root, row["transcript_path"])
        source = root / row["image_path"]

        if condition == CAPTURE_ONLY:
            input_path, record["simulation"] = source, None
            image, metadata, info = prepare_capture(input_path, "fixed", task["max_long_edge"])
        elif condition == SIM_WHATSAPP:
            input_path = Path(task["sim_root"]) / SIM_PRESET[condition] / f"{image_id}.jpg"
            record["simulation"] = ensure_simulated(source, input_path, SIM_PRESET[condition])
            image, metadata, info = prepare_capture(input_path, "fixed", task["max_long_edge"])
        elif condition == RESIZED_CONTROL:
            record["simulation"] = None
            image, metadata, info = prepare_resized_control(source, SIM_PRESET[SIM_WHATSAPP])
        else:
            raise ValueError(f"unknown condition: {condition}")
        record["input"] = info | {"processed_shape": list(image.shape)}

        ocr_sets = dict(res["ocr_sets"])
        if image_id not in task["sensitivity_ids"]:
            ocr_sets = {k: v for k, v in ocr_sets.items() if k == task["primary_ocr"]}
        artefacts = output_dir / "artefacts" / condition / image_id
        write_images = image_id in task["save_image_ids"]

        if task["score_baseline"]:
            try:
                record["baseline"] = _score(BASELINE, image, reference, ocr_sets, image_id, artefacts)
            except Exception as exc:  # OCR failure is recorded explicitly
                record["baseline"] = {"error": f"{type(exc).__name__}: {exc}"}
            if write_images:
                artefacts.mkdir(parents=True, exist_ok=True)
                save_png(artefacts / "input_baseline.png", image)

        results = run_variants(
            image_id, image, metadata, res["config"], res["variants"],
            learned=res["learned"], cache=StageCache(),
        )
        record["variants"] = {}
        for name, run in results.items():
            entry: dict[str, Any] = {
                "succeeded": run.succeeded, "failure_reason": run.failure_reason,
                "stopped_after": run.stopped_after, "stages": stage_log(run),
                "pipeline_runtime_ms": sum(s.runtime_ms for s in run.stages.values()),
            }
            if run.succeeded and run.final_image is not None:
                try:
                    entry["ocr"] = _score(name, run.final_image, reference, ocr_sets, image_id, artefacts)
                except Exception as exc:
                    entry["ocr_error"] = f"{type(exc).__name__}: {exc}"
                entry["final_foreground_fraction"] = float(np.mean(run.final_image == 0))
                if write_images:
                    artefacts.mkdir(parents=True, exist_ok=True)
                    save_png(artefacts / f"{name}_final.png", run.final_image)
            record["variants"][name] = entry
    except Exception as exc:  # recorded, never silent
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()
    record["total_seconds"] = time.perf_counter() - started
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(json_compatible(record), indent=1, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)
    return record


@dataclass(frozen=True)
class MatrixPlan:
    conditions: tuple[str, ...]
    group: str

    @property
    def variants(self) -> tuple[str, ...]:
        return GROUPS[self.group]

    @property
    def score_baseline(self) -> bool:
        return self.group in ("classical", "explore")
