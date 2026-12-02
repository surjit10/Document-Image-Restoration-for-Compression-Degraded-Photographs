"""One configurable runner for C0/C3/C4/C34 and the classical-stage ablations.

Stage 3 and Stage 4 strategies are selected per variant. Learned stages are
supplied as adapters; when an adapter is absent the stage fails explicitly and
the run stops, so no other method is ever substituted under the same label.
Stage outputs are cached under keys chained from the input hash, the stage
configuration, and every upstream key, so variants that share a prefix reuse
the identical arrays.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
import hashlib
import json
from time import perf_counter
import traceback
from typing import Any, Callable, Protocol

import numpy as np

from src.core.contracts import StageMethod, StageResult, StageStatus
from src.core.image_io import upright_size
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
from src.stages.enhanced import (
    EnhancementConfig,
    apply_quality_gate,
    process_binarization_adaptive,
    process_geometry_enhanced,
    process_text_enhancement,
)


STAGE_ORDER = ("geometry", "illumination", "artifact_repair", "binarization")
RUNNER_VERSION = "1"


class PipelineRunError(ValueError):
    """Raised when a run request or output-writing operation is invalid."""


class StageChoice(StrEnum):
    CLASSICAL = "classical"
    LEARNED = "learned"
    REMOVED = "removed"


@dataclass(frozen=True, slots=True)
class ClassicalPipelineConfig:
    purpose: str
    geometry: GeometryConfig
    illumination: IlluminationConfig
    artifact_evidence: ArtifactEvidenceConfig
    artifact_filter: ArtifactFilterConfig
    binarization: BinarizationConfig
    enhancements: EnhancementConfig | None = None

    def __post_init__(self) -> None:
        if not self.purpose.strip():
            raise PipelineRunError("configuration purpose must not be empty")


@dataclass(frozen=True, slots=True)
class Variant:
    name: str
    geometry: StageChoice
    illumination: StageChoice
    artifact_repair: StageChoice
    binarization: StageChoice

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise PipelineRunError("variant name must not be empty")
        if StageChoice.LEARNED in (self.geometry, self.illumination):
            raise PipelineRunError("geometry and illumination have no learned method")

    def choice(self, stage_name: str) -> StageChoice:
        return getattr(self, stage_name)

    def to_dict(self) -> dict[str, str]:
        return {stage: self.choice(stage).value for stage in STAGE_ORDER}


_C, _L, _R = StageChoice.CLASSICAL, StageChoice.LEARNED, StageChoice.REMOVED
STANDARD_VARIANTS: dict[str, Variant] = {
    variant.name: variant
    for variant in (
        Variant("C0", _C, _C, _C, _C),
        Variant("C3", _C, _C, _L, _C),
        Variant("C4", _C, _C, _C, _L),
        Variant("C34", _C, _C, _L, _L),
        Variant("A1", _R, _C, _C, _C),
        Variant("A2", _C, _R, _C, _C),
        Variant("A3", _C, _C, _R, _C),
        Variant("A4", _C, _C, _C, _R),
    )
}


class LearnedStage(Protocol):
    """A verified learned adapter; ``identity`` must change with model or settings."""

    identity: str

    def __call__(self, image: np.ndarray) -> StageResult: ...


@dataclass(frozen=True, slots=True)
class LearnedStages:
    artifact_repair: LearnedStage | None = None
    binarization: LearnedStage | None = None


@dataclass(slots=True)
class StageCache:
    """In-memory cache of stage outputs keyed by content and configuration."""

    entries: dict[str, tuple[StageResult, Any]] = field(default_factory=dict)
    hits: int = 0
    misses: int = 0

    def get_or_run(
        self, key: str, compute: Callable[[], tuple[StageResult, Any]]
    ) -> tuple[StageResult, Any]:
        if key in self.entries:
            self.hits += 1
            return self.entries[key]
        self.misses += 1
        value = compute()
        self.entries[key] = value
        return value


@dataclass(slots=True)
class RunResult:
    document_id: str
    configuration: str
    variant: Variant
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
        """The binarization output, or the Stage 3 image when Stage 4 is removed."""

        result = self.stages.get("binarization")
        return result.image if result is not None else None


def array_key(image: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(str((image.shape, str(image.dtype))).encode())
    digest.update(np.ascontiguousarray(image).tobytes())
    return digest.hexdigest()


def json_compatible(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_compatible(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, StrEnum):
        return value.value
    if hasattr(value, "__fspath__"):
        return str(value)
    return value


def _chain(*parts: Any) -> str:
    payload = json.dumps(json_compatible(list(parts)), sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def _removed(image: np.ndarray, **diagnostics: Any) -> StageResult:
    return StageResult(
        image=image.copy(),
        status=StageStatus.SKIPPED,
        method=StageMethod.NONE,
        diagnostics={"removed": True, **diagnostics},
    )


def _run_learned(stage_name: str, adapter: LearnedStage | None, image: np.ndarray) -> StageResult:
    if adapter is None:
        return StageResult(
            image=None,
            status=StageStatus.FAILED,
            method=StageMethod.LEARNED,
            warnings=[f"learned {stage_name} is unavailable: no verified adapter was supplied"],
        )
    started = perf_counter()
    try:
        result = adapter(image)
    except Exception as exc:  # recorded, never replaced by another method
        return StageResult(
            image=None,
            status=StageStatus.FAILED,
            method=StageMethod.LEARNED,
            runtime_ms=(perf_counter() - started) * 1000.0,
            warnings=[f"learned {stage_name} raised {type(exc).__name__}: {exc}"],
            diagnostics={"traceback": traceback.format_exc()},
        )
    if result.method != StageMethod.LEARNED:
        return StageResult(
            image=None,
            status=StageStatus.FAILED,
            method=StageMethod.LEARNED,
            warnings=[f"learned {stage_name} adapter reported method {result.method.value}"],
        )
    return result


def _stop(
    document_id: str,
    variant: Variant,
    image: np.ndarray,
    stages: dict[str, StageResult],
    stopped_after: str | None,
    reason: str,
    evidence: ArtifactEvidence | None = None,
) -> RunResult:
    return RunResult(
        document_id=document_id,
        configuration=variant.name,
        variant=variant,
        input_image=image,
        stages=stages,
        artifact_evidence=evidence,
        succeeded=False,
        stopped_after=stopped_after,
        failure_reason=reason,
    )


def _stage_failure(
    stage_name: str, result: StageResult, previous: np.ndarray
) -> str | None:
    if result.image is None:
        detail = "; ".join(result.warnings) if result.warnings else "no image returned"
        return f"{stage_name} did not produce an image: {detail}"
    if stage_name != "geometry" and result.image.shape[:2] != previous.shape[:2]:
        return (
            f"{stage_name} changed spatial dimensions from "
            f"{previous.shape[:2]} to {result.image.shape[:2]}"
        )
    return None


def run_variant(
    document_id: str,
    transmitted_image: np.ndarray,
    transmitted_metadata: ImageMetadata | None,
    config: ClassicalPipelineConfig,
    variant: Variant,
    *,
    learned: LearnedStages | None = None,
    cache: StageCache | None = None,
) -> RunResult:
    """Run one variant, reusing cached shared stages when a cache is given."""

    if not document_id.strip():
        raise PipelineRunError("document_id must not be empty")
    try:
        validate_image_array(transmitted_image, allow_grayscale=False)
    except ImageContractError as exc:
        raise PipelineRunError(f"invalid transmitted image: {exc}") from exc
    learned = learned or LearnedStages()
    cache = cache if cache is not None else StageCache()
    image = transmitted_image.copy()
    stages: dict[str, StageResult] = {}

    if transmitted_metadata is not None:
        width, height = upright_size(
            transmitted_metadata.width,
            transmitted_metadata.height,
            transmitted_metadata.exif_orientation,
        )
        if (height, width) != image.shape[:2]:
            return _stop(
                document_id, variant, image, stages, None,
                "transmitted metadata dimensions do not match the decoded image: "
                f"metadata={(height, width)}, image={image.shape[:2]}",
            )

    enhancements = config.enhancements
    runner_version = "2" if enhancements is not None else RUNNER_VERSION

    # Stage 1: geometry
    choice = variant.geometry
    key = _chain(
        runner_version,
        array_key(image),
        "geometry",
        choice,
        asdict(config.geometry),
        (
            {
                "orientation": asdict(enhancements.orientation),
                "page_mask": asdict(enhancements.page_mask),
                "text_enhancement": (
                    asdict(enhancements.text_enhancement)
                    if enhancements.text_enhancement is not None
                    else None
                ),
            }
            if enhancements is not None
            else None
        ),
    )
    identity = np.eye(3).tolist()
    geometry, _ = cache.get_or_run(
        key,
        lambda: (
            (
                (
                    process_text_enhancement(
                        process_geometry_enhanced(
                            image,
                            config.geometry,
                            enhancements.orientation,
                            enhancements.page_mask,
                        ),
                        enhancements.text_enhancement,
                    )
                    if enhancements.text_enhancement is not None
                    else process_geometry_enhanced(
                        image,
                        config.geometry,
                        enhancements.orientation,
                        enhancements.page_mask,
                    )
                )
                if enhancements is not None
                else process_geometry(image, config.geometry)
            )
            if choice == StageChoice.CLASSICAL
            else _removed(image, source_to_canonical=identity),
            None,
        ),
    )
    stages["geometry"] = geometry
    reason = _stage_failure("geometry", geometry, image)
    if reason:
        return _stop(document_id, variant, image, stages, "geometry", reason)
    transform_value = geometry.diagnostics.get("source_to_canonical")
    if transform_value is None:
        return _stop(
            document_id, variant, image, stages, "geometry",
            "geometry did not record source_to_canonical",
        )
    source_to_canonical = np.asarray(transform_value, dtype=np.float64)
    current = geometry.image
    assert current is not None
    page_mask = geometry.diagnostic_images.get("page_mask")

    # Stage 2: illumination
    choice = variant.illumination
    key = _chain(
        key,
        "illumination",
        choice,
        asdict(config.illumination),
        (
            {
                "use_page_mask": enhancements.use_page_mask_for_illumination,
                "require_page_mask": enhancements.require_page_mask_for_illumination,
                "quality_gate": asdict(enhancements.quality_gate),
            }
            if enhancements is not None
            else None
        ),
    )
    previous = current

    def classical_illumination() -> tuple[StageResult, Any]:
        if (
            enhancements is not None
            and enhancements.require_page_mask_for_illumination
            and page_mask is None
        ):
            return (
                StageResult(
                    image=previous.copy(),
                    status=StageStatus.FALLBACK,
                    method=StageMethod.CLASSICAL,
                    warnings=["illumination skipped because a required page mask was unavailable"],
                    diagnostics={"fallback": "unchanged_input", "page_mask_required": True},
                ),
                None,
            )
        mask = (
            page_mask
            if enhancements is not None and enhancements.use_page_mask_for_illumination
            else None
        )
        candidate = process_illumination(previous, config.illumination, mask)
        if enhancements is not None:
            candidate = apply_quality_gate(
                "illumination", previous, candidate, mask, enhancements.quality_gate
            )
        return candidate, None

    illumination, _ = cache.get_or_run(
        key,
        classical_illumination
        if choice == StageChoice.CLASSICAL
        else lambda: (_removed(previous), None),
    )
    stages["illumination"] = illumination
    reason = _stage_failure("illumination", illumination, previous)
    if reason:
        return _stop(document_id, variant, image, stages, "illumination", reason)
    current = illumination.image
    assert current is not None

    # Stage 3: artifact repair
    choice = variant.artifact_repair
    previous = current
    if choice == StageChoice.CLASSICAL:
        key = _chain(
            key, "artifact_repair", choice,
            transmitted_metadata.sha256 if transmitted_metadata is not None else None,
            transmitted_metadata.exif_orientation if transmitted_metadata is not None else None,
            asdict(config.artifact_evidence), asdict(config.artifact_filter),
        )

        def classical_artifact() -> tuple[StageResult, Any]:
            evidence = prepare_artifact_evidence(
                transmitted_metadata, source_to_canonical, previous.shape[:2],
                config.artifact_evidence,
            )
            candidate = process_artifact_repair(previous, evidence, config.artifact_filter)
            if enhancements is not None:
                candidate = apply_quality_gate(
                    "artifact_repair",
                    previous,
                    candidate,
                    page_mask,
                    enhancements.quality_gate,
                )
            return candidate, evidence

        artifact, evidence = cache.get_or_run(key, classical_artifact)
    elif choice == StageChoice.LEARNED:
        adapter = learned.artifact_repair
        key = _chain(key, "artifact_repair", choice, adapter.identity if adapter else None)
        def learned_artifact() -> tuple[StageResult, Any]:
            candidate = _run_learned("artifact repair", adapter, previous)
            if enhancements is not None:
                candidate = apply_quality_gate(
                    "artifact_repair",
                    previous,
                    candidate,
                    page_mask,
                    enhancements.quality_gate,
                )
            return candidate, None

        artifact, evidence = cache.get_or_run(key, learned_artifact)
    else:
        key = _chain(key, "artifact_repair", choice)
        artifact, evidence = cache.get_or_run(key, lambda: (_removed(previous), None))
    stages["artifact_repair"] = artifact
    reason = _stage_failure("artifact_repair", artifact, previous)
    if reason:
        return _stop(document_id, variant, image, stages, "artifact_repair", reason, evidence)
    current = artifact.image
    assert current is not None

    # Stage 4: binarization
    choice = variant.binarization
    previous = current
    if choice == StageChoice.CLASSICAL:
        key = _chain(
            key,
            "binarization",
            choice,
            asdict(config.binarization),
            (
                asdict(enhancements.adaptive_binarization)
                if enhancements is not None
                else None
            ),
        )
        binarization, _ = cache.get_or_run(
            key,
            lambda: (
                (
                    process_binarization_adaptive(
                        previous,
                        config.binarization,
                        enhancements.adaptive_binarization,
                        page_mask,
                    )
                    if enhancements is not None
                    else process_binarization(previous, config.binarization)
                ),
                None,
            ),
        )
    elif choice == StageChoice.LEARNED:
        adapter = learned.binarization
        key = _chain(key, "binarization", choice, adapter.identity if adapter else None)
        binarization, _ = cache.get_or_run(
            key, lambda: (_run_learned("binarization", adapter, previous), None)
        )
    else:
        key = _chain(key, "binarization", choice)
        binarization, _ = cache.get_or_run(key, lambda: (_removed(previous), None))
    stages["binarization"] = binarization
    reason = _stage_failure("binarization", binarization, previous)
    if reason:
        return _stop(document_id, variant, image, stages, "binarization", reason, evidence)
    final = binarization.image
    assert final is not None
    if choice != StageChoice.REMOVED and (
        final.ndim != 2 or not np.isin(final, (0, 255)).all()
    ):
        return _stop(
            document_id, variant, image, stages, "binarization",
            "binarization output violates the shared 0/255 grayscale contract", evidence,
        )

    return RunResult(
        document_id=document_id,
        configuration=variant.name,
        variant=variant,
        input_image=image,
        stages=stages,
        artifact_evidence=evidence,
        succeeded=True,
        stopped_after=None,
        failure_reason=None,
    )


def run_variants(
    document_id: str,
    transmitted_image: np.ndarray,
    transmitted_metadata: ImageMetadata | None,
    config: ClassicalPipelineConfig,
    variants: list[Variant],
    *,
    learned: LearnedStages | None = None,
    cache: StageCache | None = None,
) -> dict[str, RunResult]:
    """Run several variants of one document through one shared stage cache."""

    names = [variant.name for variant in variants]
    if len(set(names)) != len(names):
        raise PipelineRunError("variant names must be unique")
    shared = cache if cache is not None else StageCache()
    return {
        variant.name: run_variant(
            document_id, transmitted_image, transmitted_metadata, config, variant,
            learned=learned, cache=shared,
        )
        for variant in variants
    }
