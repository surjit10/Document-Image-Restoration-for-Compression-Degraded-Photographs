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

    root = load_yaml_config(path)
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
