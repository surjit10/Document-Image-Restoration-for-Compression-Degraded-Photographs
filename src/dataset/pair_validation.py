"""File-level checks that a manifest row describes one genuine image pair."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.core.image_io import upright_size
from src.dataset.channel_metadata import compare_channel
from src.dataset.jpeg_parser import ImageMetadata, MetadataError, extract_image_metadata
from src.dataset.transcript_validator import validate_transcript


EXTENSION_FORMATS = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".png": "PNG",
    ".webp": "WEBP",
    ".tif": "TIFF",
    ".tiff": "TIFF",
}


class PairValidationError(ValueError):
    """Raised when pair-validation configuration is invalid."""


@dataclass(frozen=True, slots=True)
class PairValidationConfig:
    """Explicit tolerance for upright aspect-ratio agreement between the pair."""

    aspect_ratio_tolerance: float

    def __post_init__(self) -> None:
        if not 0 < self.aspect_ratio_tolerance < 1:
            raise PairValidationError("aspect_ratio_tolerance must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class PairIssue:
    field: str
    message: str
    severity: str

    def __post_init__(self) -> None:
        if self.severity not in {"error", "warning"}:
            raise PairValidationError("severity must be 'error' or 'warning'")


@dataclass(frozen=True, slots=True)
class PairValidationReport:
    document_id: str
    issues: tuple[PairIssue, ...]
    measurements: dict[str, Any] = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        return not any(issue.severity == "error" for issue in self.issues)


def _resolve(base_dir: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base_dir / path


def _check_extension(path: Path, metadata: ImageMetadata, field_name: str) -> list[PairIssue]:
    expected = EXTENSION_FORMATS.get(path.suffix.lower())
    if expected is None:
        return [
            PairIssue(
                field_name,
                f"extension {path.suffix!r} cannot be checked against the decoded format",
                "warning",
            )
        ]
    if expected != metadata.format.upper():
        return [
            PairIssue(
                field_name,
                f"extension {path.suffix!r} does not match decoded format {metadata.format}",
                "error",
            )
        ]
    return []


def _load_image(
    record: dict[str, str], field_name: str, base_dir: Path, issues: list[PairIssue]
) -> tuple[Path | None, ImageMetadata | None]:
    value = record.get(field_name, "").strip()
    if not value:
        issues.append(PairIssue(field_name, "path is empty", "error"))
        return None, None
    path = _resolve(base_dir, value)
    if not path.is_file():
        issues.append(PairIssue(field_name, f"file does not exist: {path}", "error"))
        return path, None
    try:
        metadata = extract_image_metadata(path)
    except MetadataError as exc:
        issues.append(PairIssue(field_name, f"image cannot be decoded: {exc}", "error"))
        return path, None
    issues.extend(_check_extension(path, metadata, field_name))
    return path, metadata


def _check_recorded_hash(
    record: dict[str, str], hash_field: str, metadata: ImageMetadata
) -> list[PairIssue]:
    recorded = record.get(hash_field, "").strip()
    if recorded and recorded != metadata.sha256:
        return [
            PairIssue(
                hash_field,
                "recorded SHA-256 does not match the file on disk",
                "error",
            )
        ]
    return []


def validate_pair(
    record: dict[str, str],
    config: PairValidationConfig,
    *,
    base_dir: str | Path,
) -> PairValidationReport:
    """Check files, formats, hashes, upright aspect ratio, and transcript."""

    root = Path(base_dir)
    document_id = record.get("document_id", "").strip()
    issues: list[PairIssue] = []
    measurements: dict[str, Any] = {}

    _, original = _load_image(record, "original_path", root, issues)
    _, transmitted = _load_image(record, "transmitted_path", root, issues)

    document_mode_value = record.get("document_mode_path", "").strip()
    if document_mode_value:
        _load_image(record, "document_mode_path", root, issues)

    if original is not None:
        issues.extend(_check_recorded_hash(record, "original_sha256", original))
    if transmitted is not None:
        issues.extend(_check_recorded_hash(record, "transmitted_sha256", transmitted))

    if original is not None and transmitted is not None:
        channel = compare_channel(original, transmitted)
        measurements["channel"] = channel.to_dict()
        if channel.bytes_identical:
            issues.append(
                PairIssue(
                    "transmitted_path",
                    "transmitted file is byte-identical to the original; "
                    "the channel did not process it",
                    "error",
                )
            )

        for field_name, metadata in (
            ("original_path", original),
            ("transmitted_path", transmitted),
        ):
            if metadata.exif_orientation not in {None, 1}:
                issues.append(
                    PairIssue(
                        field_name,
                        f"EXIF orientation is {metadata.exif_orientation}; stored pixels "
                        "are rotated and are made upright when loaded",
                        "warning",
                    )
                )

        original_width, original_height = upright_size(
            original.width, original.height, original.exif_orientation
        )
        transmitted_width, transmitted_height = upright_size(
            transmitted.width, transmitted.height, transmitted.exif_orientation
        )
        original_aspect = original_width / original_height
        transmitted_aspect = transmitted_width / transmitted_height
        relative_difference = abs(transmitted_aspect - original_aspect) / original_aspect
        measurements["original_upright_aspect_ratio"] = original_aspect
        measurements["transmitted_upright_aspect_ratio"] = transmitted_aspect
        measurements["aspect_ratio_relative_difference"] = relative_difference
        if relative_difference > config.aspect_ratio_tolerance:
            issues.append(
                PairIssue(
                    "transmitted_path",
                    "upright aspect ratio differs from the original by "
                    f"{relative_difference:.4f}; the file may be cropped or a screenshot",
                    "error",
                )
            )

    transcript_value = record.get("transcript_path", "").strip()
    if not transcript_value:
        issues.append(PairIssue("transcript_path", "path is empty", "error"))
    else:
        transcript = validate_transcript(_resolve(root, transcript_value))
        issues.extend(
            PairIssue("transcript_path", message, "error") for message in transcript.issues
        )

    return PairValidationReport(document_id, tuple(issues), measurements)


def validate_pairs(
    records: list[dict[str, str]],
    config: PairValidationConfig,
    *,
    base_dir: str | Path,
) -> list[PairValidationReport]:
    return [validate_pair(record, config, base_dir=base_dir) for record in records]
