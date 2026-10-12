from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from src.dataset.jpeg_parser import ImageMetadata, extract_image_metadata
from src.stages.artifact_classical import (
    ArtifactEvidence,
    ArtifactEvidenceConfig,
    ArtifactFilterConfig,
    ArtifactRepairError,
    EvidenceMode,
    QuantizationSeverityConfig,
    SeverityMappingConfig,
    SeverityMappingMode,
    build_source_jpeg_block_mask,
    calculate_blending_map,
    calculate_edge_strength,
    estimate_quantization_severity,
    luminance_quantization_table,
    map_quantization_severity,
    prepare_artifact_evidence,
    process_artifact_repair,
    repair_artifacts_classical,
    transform_block_mask,
)
from src.core.contracts import StageStatus
from src.stages.homography import estimate_homography, project_points


POSITIONS = ((7, 7), (7, 6), (6, 7), (6, 6))


def _config(*, radius: int = 1) -> ArtifactEvidenceConfig:
    return ArtifactEvidenceConfig(
        severity=QuantizationSeverityConfig(high_frequency_positions=POSITIONS),
        jpeg_block_size=8,
        source_boundary_width=1,
        destination_neighborhood_radius=radius,
    )


def _filter_config(
    *,
    mapping_mode: SeverityMappingMode = SeverityMappingMode.LINEAR_CLIPPED,
    maximum_blend_strength: float = 0.8,
    metadata_free_strength: float = 0.1,
) -> ArtifactFilterConfig:
    mapping = (
        SeverityMappingConfig(
            mode=SeverityMappingMode.LINEAR_CLIPPED,
            lower_bound=10.0,
            upper_bound=110.0,
            fixed_strength=None,
        )
        if mapping_mode == SeverityMappingMode.LINEAR_CLIPPED
        else SeverityMappingConfig(
            mode=SeverityMappingMode.FIXED_BASELINE,
            lower_bound=None,
            upper_bound=None,
            fixed_strength=0.4,
        )
    )
    return ArtifactFilterConfig(
        severity_mapping=mapping,
        bilateral_diameter=5,
        bilateral_sigma_color=30.0,
        bilateral_sigma_space=3.0,
        sobel_kernel_size=3,
        edge_scale=500.0,
        edge_protection_power=2.0,
        maximum_blend_strength=maximum_blend_strength,
        metadata_free_strength=metadata_free_strength,
    )


def _evidence(
    shape: tuple[int, int],
    *,
    severity: float = 60.0,
    mask: np.ndarray | None = None,
) -> ArtifactEvidence:
    metadata = _metadata(
        tables={"0": [int(severity)] * 64},
        layers=[[1, 2, 2, 0], [2, 1, 1, 0], [3, 1, 1, 0]],
    )
    prepared = prepare_artifact_evidence(metadata, np.eye(3), shape, _config(radius=0))
    if mask is None:
        return prepared
    return ArtifactEvidence(
        mode=prepared.mode,
        raw_quantization_severity=prepared.raw_quantization_severity,
        luminance_table_id=prepared.luminance_table_id,
        transformed_block_mask=mask,
        diagnostics=prepared.diagnostics,
        warnings=prepared.warnings,
    )


def _metadata(
    *,
    image_format: str = "JPEG",
    tables: dict[str, list[int]] | None = None,
    layers: list[list[int]] | None = None,
) -> ImageMetadata:
    return ImageMetadata(
        path="synthetic",
        sha256="0" * 64,
        file_size_bytes=1,
        format=image_format,
        width=24,
        height=24,
        color_mode="RGB",
        exif_present=False,
        icc_profile_present=False,
        jpeg_quantization_tables=tables,
        jpeg_component_layers=layers,
        pillow_sampling_code=2 if image_format == "JPEG" else None,
    )


def test_luminance_table_uses_component_mapping_not_table_zero() -> None:
    table_zero = [3] * 64
    table_three = list(range(1, 65))
    metadata = _metadata(
        tables={"0": table_zero, "3": table_three},
        layers=[[1, 2, 2, 3], [2, 1, 1, 0], [3, 1, 1, 0]],
    )
    table_id, table = luminance_quantization_table(metadata)
    assert table_id == 3
    np.testing.assert_array_equal(table, np.asarray(table_three).reshape(8, 8))
    assert estimate_quantization_severity(table, _config().severity) == pytest.approx(
        np.mean([64, 63, 56, 55])
    )


def test_real_jpeg_quantization_statistic_increases_with_compression(
    tmp_path: Path,
) -> None:
    pixels = np.tile(np.arange(128, dtype=np.uint8), (96, 1))
    rgb = np.repeat(pixels[:, :, None], 3, axis=2)
    high_quality = tmp_path / "quality_90.jpg"
    low_quality = tmp_path / "quality_25.jpg"
    Image.fromarray(rgb).save(high_quality, quality=90)
    Image.fromarray(rgb).save(low_quality, quality=25)

    high_id, high_table = luminance_quantization_table(
        extract_image_metadata(high_quality)
    )
    low_id, low_table = luminance_quantization_table(
        extract_image_metadata(low_quality)
    )
    assert high_id == low_id == 0
    assert estimate_quantization_severity(
        low_table, _config().severity
    ) > estimate_quantization_severity(high_table, _config().severity)


def test_source_mask_marks_only_internal_eight_pixel_boundaries() -> None:
    mask = build_source_jpeg_block_mask(
        19, 18, block_size=8, boundary_width=1
    )
    assert mask.dtype == np.uint8
    assert np.all(mask[:, 8] == 255)
    assert np.all(mask[:, 16] == 255)
    assert np.all(mask[8, :] == 255)
    assert np.all(mask[16, :] == 255)
    assert mask[0, 0] == 0
    assert mask[7, 7] == 0


def test_identity_mask_transform_is_exact_without_neighborhood() -> None:
    source = build_source_jpeg_block_mask(
        24, 16, block_size=8, boundary_width=1
    )
    transformed = transform_block_mask(
        source, np.eye(3), source.shape, neighborhood_radius=0
    )
    np.testing.assert_array_equal(transformed, source)


def test_projective_mask_follows_source_to_canonical_coordinates() -> None:
    source = build_source_jpeg_block_mask(
        24, 24, block_size=8, boundary_width=1
    )
    source_corners = np.array(
        [[0, 0], [23, 0], [23, 23], [0, 23]], dtype=np.float64
    )
    destination_corners = np.array(
        [[3, 2], [29, 1], [27, 28], [1, 25]], dtype=np.float64
    )
    transform = estimate_homography(source_corners, destination_corners)
    transformed = transform_block_mask(
        source, transform, (30, 32), neighborhood_radius=2
    )

    boundary_points = np.array([[8, 8], [16, 8], [8, 16], [16, 16]], dtype=np.float64)
    projected = project_points(boundary_points, transform)
    for x, y in projected:
        rounded_x, rounded_y = int(round(x)), int(round(y))
        assert transformed[rounded_y, rounded_x] == 255
    assert transformed[29, 31] == 0


def test_preparation_is_quantization_aware_only_with_complete_evidence() -> None:
    metadata = _metadata(
        tables={"2": [10] * 64},
        layers=[[1, 2, 2, 2], [2, 1, 1, 2], [3, 1, 1, 2]],
    )
    evidence = prepare_artifact_evidence(metadata, np.eye(3), (24, 24), _config())
    assert evidence.mode == EvidenceMode.QUANTIZATION_AWARE
    assert evidence.raw_quantization_severity == 10.0
    assert evidence.luminance_table_id == 2
    assert evidence.transformed_block_mask is not None
    assert evidence.diagnostics["severity_mapping_applied"] is False


@pytest.mark.parametrize(
    ("metadata", "transform", "reason"),
    [
        (None, np.eye(3), "metadata is unavailable"),
        (_metadata(image_format="PNG"), np.eye(3), "not JPEG"),
        (_metadata(tables=None, layers=None), np.eye(3), "mapping is unavailable"),
        (
            _metadata(tables={"0": [10] * 64}, layers=[[1, 1, 1, 0]]),
            None,
            "transform is unavailable",
        ),
    ],
)
def test_missing_evidence_has_explicit_metadata_free_fallback(
    metadata: ImageMetadata | None,
    transform: np.ndarray | None,
    reason: str,
) -> None:
    evidence = prepare_artifact_evidence(metadata, transform, (24, 24), _config())
    assert evidence.mode == EvidenceMode.METADATA_FREE_FALLBACK
    assert evidence.raw_quantization_severity is None
    assert evidence.transformed_block_mask is None
    assert reason in evidence.warnings[0]
    assert evidence.diagnostics["quantization_aware_processing"] is False


def test_invalid_severity_positions_and_transform_are_rejected() -> None:
    with pytest.raises(ArtifactRepairError, match=r"\[0, 7\]"):
        QuantizationSeverityConfig(high_frequency_positions=((8, 0),))
    with pytest.raises(ArtifactRepairError, match="must be 8"):
        ArtifactEvidenceConfig(
            severity=QuantizationSeverityConfig(high_frequency_positions=POSITIONS),
            jpeg_block_size=16,
            source_boundary_width=1,
            destination_neighborhood_radius=0,
        )
    source = np.zeros((8, 8), dtype=np.uint8)
    with pytest.raises(ArtifactRepairError, match="invertible"):
        transform_block_mask(source, np.zeros((3, 3)), (8, 8), neighborhood_radius=0)


def test_severity_mapping_is_explicit_and_bounded() -> None:
    linear = _filter_config().severity_mapping
    assert map_quantization_severity(0.0, linear) == 0.0
    assert map_quantization_severity(60.0, linear) == pytest.approx(0.5)
    assert map_quantization_severity(200.0, linear) == 1.0

    fixed = _filter_config(
        mapping_mode=SeverityMappingMode.FIXED_BASELINE
    ).severity_mapping
    assert map_quantization_severity(1.0, fixed) == pytest.approx(0.4)
    assert map_quantization_severity(500.0, fixed) == pytest.approx(0.4)


def test_edge_protection_reduces_alpha_at_strong_text_like_edge() -> None:
    image = np.full((48, 64), 230, dtype=np.uint8)
    image[:, 32:] = 20
    mask = np.full(image.shape, 255, dtype=np.uint8)
    evidence = _evidence(image.shape, mask=mask)
    config = _filter_config()
    edges = calculate_edge_strength(image, config)
    alpha, strength = calculate_blending_map(evidence, edges, config)
    assert strength == pytest.approx(0.5)
    assert alpha.min() >= 0
    assert alpha.max() <= config.maximum_blend_strength
    assert alpha[24, 31] < alpha[24, 10]


def test_quantization_aware_repair_is_local_to_transformed_block_mask() -> None:
    rng = np.random.default_rng(7)
    image = np.clip(
        150 + rng.integers(-35, 36, size=(40, 56)), 0, 255
    ).astype(np.uint8)
    mask = np.zeros(image.shape, dtype=np.uint8)
    mask[:, 24:27] = 255
    evidence = _evidence(image.shape, mask=mask)
    repair = repair_artifacts_classical(image, evidence, _filter_config())
    assert repair.image.shape == image.shape
    assert repair.image.dtype == np.uint8
    np.testing.assert_array_equal(repair.image[:, :24], image[:, :24])
    np.testing.assert_array_equal(repair.image[:, 27:], image[:, 27:])
    assert repair.alpha.max() <= 0.8


def test_zero_maximum_strength_is_an_explicit_no_op() -> None:
    image = np.arange(48 * 48, dtype=np.uint8).reshape(48, 48)
    evidence = _evidence(image.shape, mask=np.full(image.shape, 255, dtype=np.uint8))
    repair = repair_artifacts_classical(
        image, evidence, _filter_config(maximum_blend_strength=0.0)
    )
    np.testing.assert_array_equal(repair.image, image)
    assert np.count_nonzero(repair.alpha) == 0


def test_metadata_free_processing_is_declared_fallback() -> None:
    image = np.tile(np.arange(64, dtype=np.uint8), (48, 1))
    evidence = prepare_artifact_evidence(None, np.eye(3), image.shape, _config())
    result = process_artifact_repair(image, evidence, _filter_config())
    assert result.status == StageStatus.FALLBACK
    assert result.image is not None
    assert result.image.shape == image.shape
    assert result.diagnostics["evidence_mode"] == "metadata_free_fallback"
    assert "artifact_blending_alpha" in result.diagnostic_images
    assert "jpeg_block_boundary_mask" not in result.diagnostic_images


def test_inconsistent_quantization_evidence_fails_without_hidden_repair() -> None:
    image = np.full((16, 16), 128, dtype=np.uint8)
    evidence = _evidence(image.shape, mask=np.zeros((8, 8), dtype=np.uint8))
    result = process_artifact_repair(image, evidence, _filter_config())
    assert result.status == StageStatus.FAILED
    assert result.image is None
    assert "must match" in result.warnings[0]


def test_filter_configuration_rejects_implicit_invalid_values() -> None:
    with pytest.raises(ArtifactRepairError, match="requires lower_bound"):
        SeverityMappingConfig(
            mode=SeverityMappingMode.LINEAR_CLIPPED,
            lower_bound=None,
            upper_bound=None,
            fixed_strength=None,
        )
    with pytest.raises(ArtifactRepairError, match="positive odd"):
        ArtifactFilterConfig(
            severity_mapping=_filter_config().severity_mapping,
            bilateral_diameter=4,
            bilateral_sigma_color=30.0,
            bilateral_sigma_space=3.0,
            sobel_kernel_size=3,
            edge_scale=500.0,
            edge_protection_power=2.0,
            maximum_blend_strength=0.8,
            metadata_free_strength=0.1,
        )


def _oriented_jpeg(path: Path, orientation: int) -> ImageMetadata:
    exif = Image.Exif()
    exif[0x0112] = orientation
    stored = np.random.default_rng(0).integers(0, 255, (12, 20, 3), dtype=np.uint8)
    Image.fromarray(stored).save(path, format="JPEG", quality=50, exif=exif)
    metadata = extract_image_metadata(path)
    assert metadata.exif_orientation == orientation
    return metadata


def test_block_mask_follows_exif_orientation_of_stored_grid(tmp_path: Path) -> None:
    metadata = _oriented_jpeg(tmp_path / "rotated_180.jpg", 3)
    evidence = prepare_artifact_evidence(metadata, np.eye(3), (12, 20), _config(radius=0))
    assert evidence.mode == EvidenceMode.QUANTIZATION_AWARE
    mask = evidence.transformed_block_mask
    assert mask is not None
    # Stored boundaries at x=8,16 and y=8 land at x=11,3 and y=3 after 180 degrees.
    assert set(np.flatnonzero(mask.all(axis=0))) == {3, 11}
    assert set(np.flatnonzero(mask.all(axis=1))) == {3}


def test_block_mask_is_transposed_for_quarter_turn_orientation(tmp_path: Path) -> None:
    metadata = _oriented_jpeg(tmp_path / "rotated_90.jpg", 6)
    evidence = prepare_artifact_evidence(metadata, np.eye(3), (20, 12), _config(radius=0))
    assert evidence.transformed_block_mask is not None
    assert evidence.transformed_block_mask.shape == (20, 12)
    assert evidence.diagnostics["exif_orientation"] == 6
