from pathlib import Path

import numpy as np
import pytest

from src.core.contracts import StageMethod, StageResult, StageStatus
from src.core.image_io import load_rgb_image
from src.dataset.jpeg_parser import extract_image_metadata
from src.pipeline.c0_configuration import load_c0_config
from src.pipeline.runner import (
    STANDARD_VARIANTS,
    LearnedStages,
    PipelineRunError,
    StageCache,
    StageChoice,
    Variant,
    run_variant,
    run_variants,
)
from src.stages.artifact_classical import EvidenceMode


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_IMAGE = PROJECT_ROOT / "data" / "fixtures" / "sample_01" / "transmitted.jpg"
SMOKE_CONFIG = PROJECT_ROOT / "configs" / "smoke_test_c0.yaml"


class FakeLearnedRepair:
    identity = "fake-repair-v1"

    def __call__(self, image: np.ndarray) -> StageResult:
        return StageResult(image=image.copy(), status=StageStatus.SUCCESS, method=StageMethod.LEARNED)


class FakeLearnedBinarization:
    identity = "fake-binarization-v1"

    def __call__(self, image: np.ndarray) -> StageResult:
        gray = image.mean(axis=2) if image.ndim == 3 else image
        binary = np.where(gray > 128, 255, 0).astype(np.uint8)
        return StageResult(image=binary, status=StageStatus.SUCCESS, method=StageMethod.LEARNED)


class BrokenLearnedBinarization:
    identity = "broken"

    def __call__(self, image: np.ndarray) -> StageResult:
        raise RuntimeError("checkpoint failed to load")


@pytest.fixture(scope="module")
def inputs():
    return (
        load_rgb_image(SAMPLE_IMAGE),
        extract_image_metadata(SAMPLE_IMAGE),
        load_c0_config(SMOKE_CONFIG),
    )


def test_standard_variants_match_the_blueprint_tables() -> None:
    expected = {
        "C0": ("classical", "classical", "classical", "classical"),
        "C3": ("classical", "classical", "learned", "classical"),
        "C4": ("classical", "classical", "classical", "learned"),
        "C34": ("classical", "classical", "learned", "learned"),
        "A1": ("removed", "classical", "classical", "classical"),
        "A2": ("classical", "removed", "classical", "classical"),
        "A3": ("classical", "classical", "removed", "classical"),
        "A4": ("classical", "classical", "classical", "removed"),
    }
    assert {name: tuple(v.to_dict().values()) for name, v in STANDARD_VARIANTS.items()} == expected


def test_learned_geometry_is_rejected() -> None:
    with pytest.raises(PipelineRunError):
        Variant("X", StageChoice.LEARNED, StageChoice.CLASSICAL, StageChoice.CLASSICAL, StageChoice.CLASSICAL)


def test_all_main_variants_share_identical_stage_one_and_two(inputs) -> None:
    image, metadata, config = inputs
    cache = StageCache()
    learned = LearnedStages(FakeLearnedRepair(), FakeLearnedBinarization())
    results = run_variants(
        "DOC", image, metadata, config,
        [STANDARD_VARIANTS[name] for name in ("C0", "C3", "C4", "C34")],
        learned=learned, cache=cache,
    )
    assert all(result.succeeded for result in results.values())
    for name in ("C3", "C4", "C34"):
        assert results[name].stages["geometry"] is results["C0"].stages["geometry"]
        assert results[name].stages["illumination"] is results["C0"].stages["illumination"]
    # C4 reuses C0's classical Stage 3; C34 reuses C3's learned Stage 3.
    assert results["C4"].stages["artifact_repair"] is results["C0"].stages["artifact_repair"]
    assert results["C34"].stages["artifact_repair"] is results["C3"].stages["artifact_repair"]
    assert results["C3"].stages["artifact_repair"].method == StageMethod.LEARNED
    assert results["C4"].stages["binarization"].method == StageMethod.LEARNED
    assert cache.misses == 2 + 2 + 4  # S1, S2, two S3 choices, four S3xS4 pairs


def test_changed_configuration_invalidates_dependent_stages(inputs) -> None:
    from dataclasses import replace

    image, metadata, config = inputs
    cache = StageCache()
    first = run_variant("DOC", image, metadata, config, STANDARD_VARIANTS["C0"], cache=cache)
    changed = replace(config, illumination=replace(config.illumination, smoothing_kernel_size=11))
    second = run_variant("DOC", image, metadata, changed, STANDARD_VARIANTS["C0"], cache=cache)
    assert second.stages["geometry"] is first.stages["geometry"]
    for stage in ("illumination", "artifact_repair", "binarization"):
        assert second.stages[stage] is not first.stages[stage]


def test_missing_learned_adapter_fails_without_substitution(inputs) -> None:
    image, metadata, config = inputs
    result = run_variant("DOC", image, metadata, config, STANDARD_VARIANTS["C4"])
    assert not result.succeeded
    assert result.stopped_after == "binarization"
    assert result.stages["binarization"].status == StageStatus.FAILED
    assert result.stages["binarization"].method == StageMethod.LEARNED
    assert "no verified adapter" in result.failure_reason
    assert result.final_image is None


def test_learned_exception_is_recorded_with_traceback(inputs) -> None:
    image, metadata, config = inputs
    result = run_variant(
        "DOC", image, metadata, config, STANDARD_VARIANTS["C4"],
        learned=LearnedStages(binarization=BrokenLearnedBinarization()),
    )
    assert not result.succeeded
    stage = result.stages["binarization"]
    assert "checkpoint failed to load" in stage.warnings[0]
    assert "Traceback" in stage.diagnostics["traceback"]


def test_geometry_ablation_uses_actual_coordinates_for_block_mask(inputs) -> None:
    image, metadata, config = inputs
    result = run_variant("DOC", image, metadata, config, STANDARD_VARIANTS["A1"])
    assert result.succeeded
    geometry = result.stages["geometry"]
    assert geometry.status == StageStatus.SKIPPED
    np.testing.assert_array_equal(geometry.image, image)
    assert result.artifact_evidence is not None
    assert result.artifact_evidence.mode == EvidenceMode.QUANTIZATION_AWARE
    mask = result.artifact_evidence.transformed_block_mask
    assert mask is not None and mask.shape == image.shape[:2]
    # With identity geometry, the grid sits on the received image's 8-pixel lattice.
    assert mask[:, 8].all() and mask[8, :].all()


def test_removed_stages_pass_input_forward_unchanged(inputs) -> None:
    image, metadata, config = inputs
    results = run_variants(
        "DOC", image, metadata, config,
        [STANDARD_VARIANTS[name] for name in ("A2", "A3", "A4")],
    )
    a2 = results["A2"].stages
    np.testing.assert_array_equal(a2["illumination"].image, a2["geometry"].image)
    a3 = results["A3"].stages
    np.testing.assert_array_equal(a3["artifact_repair"].image, a3["illumination"].image)
    assert results["A3"].artifact_evidence is None
    a4 = results["A4"]
    assert a4.succeeded
    assert a4.final_image is not None and a4.final_image.ndim == 3
    np.testing.assert_array_equal(a4.final_image, a4.stages["artifact_repair"].image)
