"""Strict construction of the classical C0 configuration from YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.core.config import ConfigError, load_yaml_config
from src.pipeline.runner import ClassicalPipelineConfig
from src.stages.artifact_classical import (
    ArtifactEvidenceConfig,
    ArtifactFilterConfig,
    QuantizationSeverityConfig,
    SeverityMappingConfig,
    SeverityMappingMode,
)
from src.stages.binarization import (
    BinarizationConfig,
    BinarizationMethod,
    CleanupConfig,
    PaddingMode,
    SMOOTH_RENDERING_DISABLED,
    SauvolaConfig,
    SmoothRenderingConfig,
)
from src.stages.geometry import GeometryConfig, PageDetectionConfig, SkewFallbackConfig
from src.stages.illumination import (
    BackgroundMethod,
    IlluminationConfig,
    KernelSelectionMode,
    PolarityMode,
    TargetMode,
)
from src.stages.enhanced import (
    AdaptiveBinarizationConfig,
    EnhancementConfig,
    OrientationConfig,
    PageMaskConfig,
    QualityGateConfig,
    TextEnhancementConfig,
)


def _value(mapping: dict[str, Any], key: str, path: str) -> Any:
    if key not in mapping:
        raise ConfigError(f"required configuration value is missing: {path}.{key}")
    return mapping[key]


def _section(mapping: dict[str, Any], key: str, path: str) -> dict[str, Any]:
    value = _value(mapping, key, path)
    if not isinstance(value, dict):
        raise ConfigError(f"configuration section must be a mapping: {path}.{key}")
    return value


def _enum(enum_type: type, value: Any, path: str) -> Any:
    try:
        return enum_type(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"invalid value for {path}: {value!r}") from exc


def load_c0_config(path: str | Path) -> ClassicalPipelineConfig:
    """Load every operative C0 parameter without supplying defaults."""

    root = load_yaml_config(path, supported_versions=(1, 2, 3))
    geometry = _section(root, "geometry", "root")
    page = _section(geometry, "page_detection", "geometry")
    skew = _section(geometry, "skew_fallback", "geometry")
    illumination = _section(root, "illumination", "root")
    evidence = _section(root, "artifact_evidence", "root")
    severity = _section(evidence, "severity", "artifact_evidence")
    artifact_filter = _section(root, "artifact_filter", "root")
    severity_mapping = _section(
        artifact_filter, "severity_mapping", "artifact_filter"
    )
    binarization = _section(root, "binarization", "root")
    cleanup = _section(binarization, "cleanup", "binarization")
    sauvola_value = _value(binarization, "sauvola", "binarization")
    if sauvola_value is not None and not isinstance(sauvola_value, dict):
        raise ConfigError("configuration section must be a mapping or null: binarization.sauvola")

    positions_value = _value(severity, "high_frequency_positions", "artifact_evidence.severity")
    if not isinstance(positions_value, list):
        raise ConfigError(
            "artifact_evidence.severity.high_frequency_positions must be a list"
        )
    try:
        positions = tuple(tuple(int(index) for index in item) for item in positions_value)
    except (TypeError, ValueError) as exc:
        raise ConfigError("high-frequency positions must be integer pairs") from exc

    sauvola = (
        SauvolaConfig(
            window_size=_value(sauvola_value, "window_size", "binarization.sauvola"),
            k=_value(sauvola_value, "k", "binarization.sauvola"),
            dynamic_range=_value(
                sauvola_value, "dynamic_range", "binarization.sauvola"
            ),
            padding_mode=_enum(
                PaddingMode,
                _value(sauvola_value, "padding_mode", "binarization.sauvola"),
                "binarization.sauvola.padding_mode",
            ),
        )
        if sauvola_value is not None
        else None
    )

    purpose = _value(root, "purpose", "root")
    if not isinstance(purpose, str) or not purpose.strip():
        raise ConfigError("required configuration value must be a non-empty string: root.purpose")

    schema_version = root.get("schema_version", 1)
    enhancements: EnhancementConfig | None = None
    if schema_version in (2, 3):
        enhancement_values = _section(root, "enhancements", "root")
        orientation = _section(enhancement_values, "orientation", "enhancements")
        page_mask = _section(enhancement_values, "page_mask", "enhancements")
        illumination_safety = _section(
            enhancement_values, "illumination_safety", "enhancements"
        )
        quality_gate = _section(enhancement_values, "quality_gate", "enhancements")
        adaptive = _section(
            enhancement_values, "adaptive_binarization", "enhancements"
        )
        text_enhancement = (
            _section(enhancement_values, "text_enhancement", "enhancements")
            if schema_version == 3
            else None
        )
        candidates = _value(
            orientation, "candidate_degrees", "enhancements.orientation"
        )
        if not isinstance(candidates, list):
            raise ConfigError("enhancements.orientation.candidate_degrees must be a list")
        try:
            enhancements = EnhancementConfig(
                orientation=OrientationConfig(
                    enabled=_value(orientation, "enabled", "enhancements.orientation"),
                    candidate_degrees=tuple(int(value) for value in candidates),
                    maximum_scoring_dimension=_value(
                        orientation,
                        "maximum_scoring_dimension",
                        "enhancements.orientation",
                    ),
                    minimum_confidence_margin=_value(
                        orientation,
                        "minimum_confidence_margin",
                        "enhancements.orientation",
                    ),
                    top_bias_weight=_value(
                        orientation, "top_bias_weight", "enhancements.orientation"
                    ),
                ),
                page_mask=PageMaskConfig(
                    enabled=_value(page_mask, "enabled", "enhancements.page_mask"),
                    blur_kernel_size=_value(
                        page_mask, "blur_kernel_size", "enhancements.page_mask"
                    ),
                    closing_kernel_ratio=_value(
                        page_mask, "closing_kernel_ratio", "enhancements.page_mask"
                    ),
                    opening_kernel_ratio=_value(
                        page_mask, "opening_kernel_ratio", "enhancements.page_mask"
                    ),
                    minimum_page_area_ratio=_value(
                        page_mask, "minimum_page_area_ratio", "enhancements.page_mask"
                    ),
                    maximum_page_area_ratio=_value(
                        page_mask, "maximum_page_area_ratio", "enhancements.page_mask"
                    ),
                    minimum_solidity=_value(
                        page_mask, "minimum_solidity", "enhancements.page_mask"
                    ),
                    minimum_brightness_delta=_value(
                        page_mask, "minimum_brightness_delta", "enhancements.page_mask"
                    ),
                    use_min_area_rectangle_fallback=_value(
                        page_mask,
                        "use_min_area_rectangle_fallback",
                        "enhancements.page_mask",
                    ),
                ),
                use_page_mask_for_illumination=_value(
                    illumination_safety,
                    "use_page_mask",
                    "enhancements.illumination_safety",
                ),
                require_page_mask_for_illumination=_value(
                    illumination_safety,
                    "require_page_mask",
                    "enhancements.illumination_safety",
                ),
                quality_gate=QualityGateConfig(
                    enabled=_value(quality_gate, "enabled", "enhancements.quality_gate"),
                    minimum_edge_retention=_value(
                        quality_gate,
                        "minimum_edge_retention",
                        "enhancements.quality_gate",
                    ),
                    maximum_edge_amplification=_value(
                        quality_gate,
                        "maximum_edge_amplification",
                        "enhancements.quality_gate",
                    ),
                    minimum_contrast_retention=_value(
                        quality_gate,
                        "minimum_contrast_retention",
                        "enhancements.quality_gate",
                    ),
                    minimum_foreground_fraction=_value(
                        quality_gate,
                        "minimum_foreground_fraction",
                        "enhancements.quality_gate",
                    ),
                    maximum_foreground_fraction=_value(
                        quality_gate,
                        "maximum_foreground_fraction",
                        "enhancements.quality_gate",
                    ),
                    maximum_foreground_fraction_delta=_value(
                        quality_gate,
                        "maximum_foreground_fraction_delta",
                        "enhancements.quality_gate",
                    ),
                ),
                adaptive_binarization=AdaptiveBinarizationConfig(
                    enabled=_value(adaptive, "enabled", "enhancements.adaptive_binarization"),
                    window_to_stroke_multiplier=_value(
                        adaptive,
                        "window_to_stroke_multiplier",
                        "enhancements.adaptive_binarization",
                    ),
                    minimum_window_size=_value(
                        adaptive, "minimum_window_size", "enhancements.adaptive_binarization"
                    ),
                    maximum_window_size=_value(
                        adaptive, "maximum_window_size", "enhancements.adaptive_binarization"
                    ),
                    fallback_to_otsu=_value(
                        adaptive, "fallback_to_otsu", "enhancements.adaptive_binarization"
                    ),
                    minimum_foreground_fraction=_value(
                        adaptive,
                        "minimum_foreground_fraction",
                        "enhancements.adaptive_binarization",
                    ),
                    maximum_foreground_fraction=_value(
                        adaptive,
                        "maximum_foreground_fraction",
                        "enhancements.adaptive_binarization",
                    ),
                ),
                text_enhancement=(
                    TextEnhancementConfig(
                        enabled=_value(
                            text_enhancement,
                            "enabled",
                            "enhancements.text_enhancement",
                        ),
                        upscale_factor=_value(
                            text_enhancement,
                            "upscale_factor",
                            "enhancements.text_enhancement",
                        ),
                        maximum_output_megapixels=_value(
                            text_enhancement,
                            "maximum_output_megapixels",
                            "enhancements.text_enhancement",
                        ),
                        interpolation=_value(
                            text_enhancement,
                            "interpolation",
                            "enhancements.text_enhancement",
                        ),
                        sharpen_sigma=_value(
                            text_enhancement,
                            "sharpen_sigma",
                            "enhancements.text_enhancement",
                        ),
                        sharpen_amount=_value(
                            text_enhancement,
                            "sharpen_amount",
                            "enhancements.text_enhancement",
                        ),
                        detail_threshold=_value(
                            text_enhancement,
                            "detail_threshold",
                            "enhancements.text_enhancement",
                        ),
                        minimum_roundtrip_psnr_db=_value(
                            text_enhancement,
                            "minimum_roundtrip_psnr_db",
                            "enhancements.text_enhancement",
                        ),
                        maximum_clipped_fraction=_value(
                            text_enhancement,
                            "maximum_clipped_fraction",
                            "enhancements.text_enhancement",
                        ),
                        minimum_edge_retention=_value(
                            text_enhancement,
                            "minimum_edge_retention",
                            "enhancements.text_enhancement",
                        ),
                        maximum_edge_amplification=_value(
                            text_enhancement,
                            "maximum_edge_amplification",
                            "enhancements.text_enhancement",
                        ),
                        minimum_contrast_retention=_value(
                            text_enhancement,
                            "minimum_contrast_retention",
                            "enhancements.text_enhancement",
                        ),
                        maximum_foreground_fraction_delta=_value(
                            text_enhancement,
                            "maximum_foreground_fraction_delta",
                            "enhancements.text_enhancement",
                        ),
                    )
                    if text_enhancement is not None
                    else None
                ),
            )
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"invalid enhancements configuration: {exc}") from exc
    elif schema_version != 1:
        raise ConfigError(f"unsupported C0 schema_version: {schema_version!r}")

    return ClassicalPipelineConfig(
        purpose=purpose,
        geometry=GeometryConfig(
            page=PageDetectionConfig(
                blur_kernel_size=_value(page, "blur_kernel_size", "geometry.page_detection"),
                canny_low=_value(page, "canny_low", "geometry.page_detection"),
                canny_high=_value(page, "canny_high", "geometry.page_detection"),
                polygon_epsilon_ratio=_value(
                    page, "polygon_epsilon_ratio", "geometry.page_detection"
                ),
                min_page_area_ratio=_value(
                    page, "min_page_area_ratio", "geometry.page_detection"
                ),
                max_page_area_ratio=_value(
                    page, "max_page_area_ratio", "geometry.page_detection"
                ),
            ),
            skew=SkewFallbackConfig(
                hough_threshold=_value(skew, "hough_threshold", "geometry.skew_fallback"),
                min_line_length_ratio=_value(
                    skew, "min_line_length_ratio", "geometry.skew_fallback"
                ),
                max_line_gap_ratio=_value(
                    skew, "max_line_gap_ratio", "geometry.skew_fallback"
                ),
                max_abs_angle_degrees=_value(
                    skew, "max_abs_angle_degrees", "geometry.skew_fallback"
                ),
            ),
            border_value=_value(geometry, "border_value", "geometry"),
            working_long_edge=geometry.get("working_long_edge"),
            identity_fallback=bool(geometry.get("identity_fallback", False)),
        ),
        illumination=IlluminationConfig(
            polarity_mode=_enum(
                PolarityMode,
                _value(illumination, "polarity_mode", "illumination"),
                "illumination.polarity_mode",
            ),
            background_method=_enum(
                BackgroundMethod,
                _value(illumination, "background_method", "illumination"),
                "illumination.background_method",
            ),
            kernel_selection_mode=_enum(
                KernelSelectionMode,
                _value(illumination, "kernel_selection_mode", "illumination"),
                "illumination.kernel_selection_mode",
            ),
            fixed_background_kernel_size=_value(
                illumination, "fixed_background_kernel_size", "illumination"
            ),
            text_scale_multiplier=_value(
                illumination, "text_scale_multiplier", "illumination"
            ),
            minimum_background_kernel_size=_value(
                illumination, "minimum_background_kernel_size", "illumination"
            ),
            maximum_background_kernel_size=_value(
                illumination, "maximum_background_kernel_size", "illumination"
            ),
            smoothing_kernel_size=_value(
                illumination, "smoothing_kernel_size", "illumination"
            ),
            minimum_background_value=_value(
                illumination, "minimum_background_value", "illumination"
            ),
            target_mode=_enum(
                TargetMode,
                _value(illumination, "target_mode", "illumination"),
                "illumination.target_mode",
            ),
            fixed_target_background=_value(
                illumination, "fixed_target_background", "illumination"
            ),
            maximum_clipping_fraction=_value(
                illumination, "maximum_clipping_fraction", "illumination"
            ),
            clahe_enabled=_value(illumination, "clahe_enabled", "illumination"),
            clahe_clip_limit=_value(
                illumination, "clahe_clip_limit", "illumination"
            ),
            clahe_tile_grid_size=(
                tuple(_value(illumination, "clahe_tile_grid_size", "illumination"))
                if _value(illumination, "clahe_tile_grid_size", "illumination")
                is not None
                else None
            ),
        ),
        artifact_evidence=ArtifactEvidenceConfig(
            severity=QuantizationSeverityConfig(positions),
            jpeg_block_size=_value(evidence, "jpeg_block_size", "artifact_evidence"),
            source_boundary_width=_value(
                evidence, "source_boundary_width", "artifact_evidence"
            ),
            destination_neighborhood_radius=_value(
                evidence, "destination_neighborhood_radius", "artifact_evidence"
            ),
        ),
        artifact_filter=ArtifactFilterConfig(
            severity_mapping=SeverityMappingConfig(
                mode=_enum(
                    SeverityMappingMode,
                    _value(severity_mapping, "mode", "artifact_filter.severity_mapping"),
                    "artifact_filter.severity_mapping.mode",
                ),
                lower_bound=_value(
                    severity_mapping, "lower_bound", "artifact_filter.severity_mapping"
                ),
                upper_bound=_value(
                    severity_mapping, "upper_bound", "artifact_filter.severity_mapping"
                ),
                fixed_strength=_value(
                    severity_mapping, "fixed_strength", "artifact_filter.severity_mapping"
                ),
            ),
            bilateral_diameter=_value(
                artifact_filter, "bilateral_diameter", "artifact_filter"
            ),
            bilateral_sigma_color=_value(
                artifact_filter, "bilateral_sigma_color", "artifact_filter"
            ),
            bilateral_sigma_space=_value(
                artifact_filter, "bilateral_sigma_space", "artifact_filter"
            ),
            sobel_kernel_size=_value(
                artifact_filter, "sobel_kernel_size", "artifact_filter"
            ),
            edge_scale=_value(artifact_filter, "edge_scale", "artifact_filter"),
            edge_protection_power=_value(
                artifact_filter, "edge_protection_power", "artifact_filter"
            ),
            maximum_blend_strength=_value(
                artifact_filter, "maximum_blend_strength", "artifact_filter"
            ),
            metadata_free_strength=_value(
                artifact_filter, "metadata_free_strength", "artifact_filter"
            ),
        ),
        binarization=BinarizationConfig(
            method=_enum(
                BinarizationMethod,
                _value(binarization, "method", "binarization"),
                "binarization.method",
            ),
            sauvola=sauvola,
            cleanup=CleanupConfig(
                enabled=_value(cleanup, "enabled", "binarization.cleanup"),
                maximum_noise_area=_value(
                    cleanup, "maximum_noise_area", "binarization.cleanup"
                ),
                maximum_noise_width=_value(
                    cleanup, "maximum_noise_width", "binarization.cleanup"
                ),
                maximum_noise_height=_value(
                    cleanup, "maximum_noise_height", "binarization.cleanup"
                ),
                context_radius=_value(
                    cleanup, "context_radius", "binarization.cleanup"
                ),
                minimum_context_area=_value(
                    cleanup, "minimum_context_area", "binarization.cleanup"
                ),
            ),
            smooth_rendering=_smooth_rendering(binarization),
        ),
        enhancements=enhancements,
    )


def _smooth_rendering(binarization: dict[str, Any]) -> SmoothRenderingConfig:
    """Optional section: absent means the display rendering is not produced."""

    if "smooth_rendering" not in binarization:
        return SMOOTH_RENDERING_DISABLED
    section = _section(binarization, "smooth_rendering", "binarization")
    path = "binarization.smooth_rendering"
    return SmoothRenderingConfig(
        enabled=_value(section, "enabled", path),
        upscale_factor=_value(section, "upscale_factor", path),
        edge_contrast=_value(section, "edge_contrast", path),
        background_margin=_value(section, "background_margin", path),
    )
