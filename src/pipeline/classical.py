"""C0 entry point, run reports, and lossless run output for every variant."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.core.contracts import StageResult
from src.core.image_io import save_png
from src.dataset.jpeg_parser import ImageMetadata
from src.pipeline.runner import (
    STANDARD_VARIANTS,
    ClassicalPipelineConfig,
    PipelineRunError,
    RunResult,
    json_compatible,
    run_variant,
)


__all__ = [
    "C0RunResult",
    "ClassicalPipelineConfig",
    "PipelineRunError",
    "RunResult",
    "STAGE_FILENAMES",
    "run_c0",
    "run_report",
    "save_c0_run",
    "save_run",
]

# Kept for existing callers; every variant now shares one result type.
C0RunResult = RunResult

STAGE_FILENAMES = {
    "geometry": "01_geometry.png",
    "illumination": "02_illumination.png",
    "artifact_repair": "03_artifact_repair.png",
    "binarization": "04_binarization.png",
}


def run_c0(
    document_id: str,
    transmitted_image: np.ndarray,
    transmitted_metadata: ImageMetadata | None,
    config: ClassicalPipelineConfig,
) -> RunResult:
    """Run geometry, illumination, classical repair, and binarization in order."""

    return run_variant(
        document_id, transmitted_image, transmitted_metadata, config, STANDARD_VARIANTS["C0"]
    )


def _stage_summary(result: StageResult) -> dict[str, Any]:
    return {
        "status": result.status.value,
        "method": result.method.value,
        "runtime_ms": result.runtime_ms,
        "warnings": list(result.warnings),
        "output_shape": list(result.image.shape) if result.image is not None else None,
        "output_dtype": str(result.image.dtype) if result.image is not None else None,
        "parameters": json_compatible(result.parameters),
        "diagnostics": json_compatible(result.diagnostics),
        "diagnostic_images": {
            name: list(image.shape) for name, image in result.diagnostic_images.items()
        },
    }


def run_report(result: RunResult, config: ClassicalPipelineConfig) -> dict[str, Any]:
    """Build a JSON-compatible trace without embedding image arrays."""

    configuration_snapshot = asdict(config)
    # Preserve the exact schema/version-1 snapshot for legacy configurations.
    if configuration_snapshot.get("enhancements") is None:
        configuration_snapshot.pop("enhancements", None)

    return {
        "document_id": result.document_id,
        "configuration": result.configuration,
        "variant": result.variant.to_dict(),
        "succeeded": result.succeeded,
        "stopped_after": result.stopped_after,
        "failure_reason": result.failure_reason,
        "input_shape": list(result.input_image.shape),
        "input_dtype": str(result.input_image.dtype),
        "stage_order": list(result.stages.keys()),
        "stages": {
            name: _stage_summary(stage_result)
            for name, stage_result in result.stages.items()
        },
        "artifact_evidence": (
            {
                "mode": result.artifact_evidence.mode.value,
                "raw_quantization_severity": result.artifact_evidence.raw_quantization_severity,
                "luminance_table_id": result.artifact_evidence.luminance_table_id,
                "warnings": list(result.artifact_evidence.warnings),
                "diagnostics": json_compatible(result.artifact_evidence.diagnostics),
            }
            if result.artifact_evidence is not None
            else None
        ),
        "configuration_snapshot": json_compatible(configuration_snapshot),
    }


def save_run(
    result: RunResult,
    config: ClassicalPipelineConfig,
    output_directory: str | Path,
    *,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """Save lossless stage outputs, diagnostics, report, and configuration."""

    output = Path(output_directory)
    report_path = output / "run_report.json"
    config_path = output / "configuration.json"
    if not overwrite and (report_path.exists() or config_path.exists()):
        raise PipelineRunError(
            f"run output already exists in {output}; pass overwrite=True explicitly"
        )
    output.mkdir(parents=True, exist_ok=True)
    save_png(output / "00_input.png", result.input_image)
    for stage_name, stage_result in result.stages.items():
        if stage_result.image is not None:
            save_png(output / STAGE_FILENAMES[stage_name], stage_result.image)
        for diagnostic_name, diagnostic_image in stage_result.diagnostic_images.items():
            save_png(
                output / f"{stage_name}__{diagnostic_name}.png",
                diagnostic_image,
            )
    report = run_report(result, config)
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    config_path.write_text(
        json.dumps(report["configuration_snapshot"], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report_path, config_path


save_c0_run = save_run
