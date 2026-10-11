"""Reusable C0 runner for the four classical document-restoration stages."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.core.contracts import StageResult
from src.core.image_io import save_png
from src.core.validation import ImageContractError, validate_image_array
from src.dataset.jpeg_parser import ImageMetadata
from src.stages.artifact_classical import (
    ArtifactEvidence,
    ArtifactEvidenceConfig,
    ArtifactFilterConfig,
    prepare_artifact_evidence,
    process_artifact_repair,
)
from src.stages.binarization import BinarizationConfig, process_binarization
from src.stages.geometry import GeometryConfig, process_geometry
from src.stages.illumination import IlluminationConfig, process_illumination


class PipelineRunError(ValueError):
    """Raised when a run request or output-writing operation is invalid."""


@dataclass(frozen=True, slots=True)
class ClassicalPipelineConfig:
    purpose: str
    geometry: GeometryConfig
    illumination: IlluminationConfig
    artifact_evidence: ArtifactEvidenceConfig
    artifact_filter: ArtifactFilterConfig
    binarization: BinarizationConfig

    def __post_init__(self) -> None:
        if not self.purpose.strip():
            raise PipelineRunError("configuration purpose must not be empty")


@dataclass(slots=True)
class C0RunResult:
    document_id: str
    input_image: np.ndarray
    stages: dict[str, StageResult]
    artifact_evidence: ArtifactEvidence | None
    succeeded: bool
    stopped_after: str | None
    failure_reason: str | None

    def __post_init__(self) -> None:
        if not self.document_id.strip():
            raise PipelineRunError("document_id must not be empty")
        validate_image_array(self.input_image, allow_grayscale=False)
        if self.succeeded and self.failure_reason is not None:
            raise PipelineRunError("successful run cannot contain a failure reason")
        if not self.succeeded and not self.failure_reason:
            raise PipelineRunError("failed run must contain a failure reason")

    @property
    def final_image(self) -> np.ndarray | None:
        result = self.stages.get("binarization")
        return result.image if result is not None else None


STAGE_FILENAMES = {
    "geometry": "01_geometry.png",
    "illumination": "02_illumination.png",
    "artifact_repair": "03_artifact_repair.png",
    "binarization": "04_binarization.png",
}


def _stopped_run(
    document_id: str,
    image: np.ndarray,
    stages: dict[str, StageResult],
    *,
    stopped_after: str | None,
    reason: str,
    artifact_evidence: ArtifactEvidence | None = None,
) -> C0RunResult:
    return C0RunResult(
        document_id=document_id,
        input_image=image,
        stages=stages,
        artifact_evidence=artifact_evidence,
        succeeded=False,
        stopped_after=stopped_after,
        failure_reason=reason,
    )


def _require_stage_image(
    stage_name: str, result: StageResult
) -> tuple[np.ndarray | None, str | None]:
    if result.image is None:
        warning = "; ".join(result.warnings) if result.warnings else "no image returned"
        return None, f"{stage_name} did not produce an image: {warning}"
    return result.image, None


def _require_same_spatial_shape(
    stage_name: str, previous: np.ndarray, current: np.ndarray
) -> str | None:
    if current.shape[:2] != previous.shape[:2]:
        return (
            f"{stage_name} changed spatial dimensions from "
            f"{previous.shape[:2]} to {current.shape[:2]}"
        )
    return None


def run_c0(
    document_id: str,
    transmitted_image: np.ndarray,
    transmitted_metadata: ImageMetadata | None,
    config: ClassicalPipelineConfig,
) -> C0RunResult:
    """Run geometry, illumination, classical repair, and binarization in order."""

    if not document_id.strip():
        raise PipelineRunError("document_id must not be empty")
    try:
        validate_image_array(transmitted_image, allow_grayscale=False)
    except ImageContractError as exc:
        raise PipelineRunError(f"invalid transmitted image: {exc}") from exc
    input_image = transmitted_image.copy()
    stages: dict[str, StageResult] = {}

    if transmitted_metadata is not None and (
        transmitted_metadata.height != input_image.shape[0]
        or transmitted_metadata.width != input_image.shape[1]
    ):
        return _stopped_run(
            document_id,
            input_image,
            stages,
            stopped_after=None,
            reason=(
                "transmitted metadata dimensions do not match the decoded image: "
                f"metadata={(transmitted_metadata.height, transmitted_metadata.width)}, "
                f"image={input_image.shape[:2]}"
            ),
        )

    geometry = process_geometry(input_image, config.geometry)
    stages["geometry"] = geometry
    geometry_image, reason = _require_stage_image("geometry", geometry)
    if geometry_image is None:
        assert reason is not None
        return _stopped_run(
            document_id,
            input_image,
            stages,
            stopped_after="geometry",
            reason=reason,
        )

    transform_value = geometry.diagnostics.get("source_to_canonical")
    if transform_value is None:
        return _stopped_run(
            document_id,
            input_image,
            stages,
            stopped_after="geometry",
            reason="geometry did not record source_to_canonical",
        )
    source_to_canonical = np.asarray(transform_value, dtype=np.float64)

    illumination = process_illumination(geometry_image, config.illumination)
    stages["illumination"] = illumination
    illumination_image, reason = _require_stage_image("illumination", illumination)
    if illumination_image is None:
        assert reason is not None
        return _stopped_run(
            document_id,
            input_image,
            stages,
            stopped_after="illumination",
            reason=reason,
        )
    dimension_error = _require_same_spatial_shape(
        "illumination", geometry_image, illumination_image
    )
    if dimension_error:
        return _stopped_run(
            document_id,
            input_image,
            stages,
            stopped_after="illumination",
            reason=dimension_error,
        )

    evidence = prepare_artifact_evidence(
        transmitted_metadata,
        source_to_canonical,
        illumination_image.shape[:2],
        config.artifact_evidence,
    )
    artifact = process_artifact_repair(
        illumination_image, evidence, config.artifact_filter
    )
    stages["artifact_repair"] = artifact
    artifact_image, reason = _require_stage_image("artifact_repair", artifact)
    if artifact_image is None:
        assert reason is not None
        return _stopped_run(
            document_id,
            input_image,
            stages,
            stopped_after="artifact_repair",
            reason=reason,
            artifact_evidence=evidence,
        )
    dimension_error = _require_same_spatial_shape(
        "artifact_repair", illumination_image, artifact_image
    )
    if dimension_error:
        return _stopped_run(
            document_id,
            input_image,
            stages,
            stopped_after="artifact_repair",
            reason=dimension_error,
            artifact_evidence=evidence,
        )

    binarization = process_binarization(artifact_image, config.binarization)
    stages["binarization"] = binarization
    binary_image, reason = _require_stage_image("binarization", binarization)
    if binary_image is None:
        assert reason is not None
        return _stopped_run(
            document_id,
            input_image,
            stages,
            stopped_after="binarization",
            reason=reason,
            artifact_evidence=evidence,
        )
    dimension_error = _require_same_spatial_shape(
        "binarization", artifact_image, binary_image
    )
    if dimension_error:
        return _stopped_run(
            document_id,
            input_image,
            stages,
            stopped_after="binarization",
            reason=dimension_error,
            artifact_evidence=evidence,
        )
    if binary_image.ndim != 2 or not np.isin(binary_image, (0, 255)).all():
        return _stopped_run(
            document_id,
            input_image,
            stages,
            stopped_after="binarization",
            reason="binarization output violates the shared 0/255 grayscale contract",
            artifact_evidence=evidence,
        )

    return C0RunResult(
        document_id=document_id,
        input_image=input_image,
        stages=stages,
        artifact_evidence=evidence,
        succeeded=True,
        stopped_after=None,
        failure_reason=None,
    )


def _json_compatible(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_compatible(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _stage_summary(result: StageResult) -> dict[str, Any]:
    return {
        "status": result.status.value,
        "method": result.method.value,
        "runtime_ms": result.runtime_ms,
        "warnings": list(result.warnings),
        "output_shape": list(result.image.shape) if result.image is not None else None,
        "output_dtype": str(result.image.dtype) if result.image is not None else None,
        "parameters": _json_compatible(result.parameters),
        "diagnostics": _json_compatible(result.diagnostics),
        "diagnostic_images": {
            name: list(image.shape) for name, image in result.diagnostic_images.items()
        },
    }


def run_report(
    result: C0RunResult, config: ClassicalPipelineConfig
) -> dict[str, Any]:
    """Build a JSON-compatible trace without embedding image arrays."""

    return {
        "document_id": result.document_id,
        "configuration": "C0",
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
                "diagnostics": _json_compatible(result.artifact_evidence.diagnostics),
            }
            if result.artifact_evidence is not None
            else None
        ),
        "configuration_snapshot": _json_compatible(asdict(config)),
    }


def save_c0_run(
    result: C0RunResult,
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
