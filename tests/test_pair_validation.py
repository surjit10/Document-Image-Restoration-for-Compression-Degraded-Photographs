from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import pytest

from src.dataset.channel_metadata import compare_channel
from src.dataset.jpeg_parser import extract_image_metadata
from src.core.image_io import EXIF_ORIENTATION_TAG
from src.dataset.pair_validation import (
    PairValidationConfig,
    PairValidationError,
    validate_pair,
)
from src.utils.hashing import sha256_file


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXTURE = PROJECT_ROOT / "data" / "fixtures" / "sample_01"
CONFIG = PairValidationConfig(aspect_ratio_tolerance=0.02)


def _record(**overrides: str) -> dict[str, str]:
    record = {
        "document_id": "DOC_TEST",
        "original_path": "original.jpg",
        "transmitted_path": "transmitted.jpg",
        "document_mode_path": "",
        "transcript_path": "transcript.txt",
        "original_sha256": "",
        "transmitted_sha256": "",
    }
    record.update(overrides)
    return record


def _copy_fixture(directory: Path) -> None:
    for name in ("original.jpg", "transmitted.jpg", "transcript.txt"):
        shutil.copy(FIXTURE / name, directory / name)


def _errors(report) -> list[str]:
    return [issue.message for issue in report.issues if issue.severity == "error"]


def test_fixture_pair_is_valid_and_measured(tmp_path: Path) -> None:
    _copy_fixture(tmp_path)
    report = validate_pair(
        _record(original_sha256=sha256_file(tmp_path / "original.jpg")),
        CONFIG,
        base_dir=tmp_path,
    )
    assert report.is_valid, report.issues
    channel = report.measurements["channel"]
    assert channel["dimensions_changed"]
    assert channel["resolution_ratio"] == pytest.approx(0.36)
    assert report.measurements["aspect_ratio_relative_difference"] == pytest.approx(0.0)


def test_missing_files_are_errors(tmp_path: Path) -> None:
    report = validate_pair(_record(), CONFIG, base_dir=tmp_path)
    assert not report.is_valid
    fields = {issue.field for issue in report.issues}
    assert {"original_path", "transmitted_path", "transcript_path"} <= fields


def test_identical_bytes_hash_mismatch_and_wrong_extension(tmp_path: Path) -> None:
    _copy_fixture(tmp_path)
    shutil.copy(tmp_path / "original.jpg", tmp_path / "copy.png")
    report = validate_pair(
        _record(transmitted_path="copy.png", original_sha256="0" * 64),
        CONFIG,
        base_dir=tmp_path,
    )
    errors = " ".join(_errors(report))
    assert "byte-identical" in errors
    assert "does not match decoded format" in errors
    assert "recorded SHA-256" in errors


def test_cropped_transmission_is_rejected(tmp_path: Path) -> None:
    _copy_fixture(tmp_path)
    with Image.open(tmp_path / "transmitted.jpg") as image:
        image.crop((0, 0, 540, 540)).save(tmp_path / "transmitted.jpg", quality=40)
    report = validate_pair(_record(), CONFIG, base_dir=tmp_path)
    assert any("aspect ratio" in message for message in _errors(report))


def test_exif_rotation_is_used_for_aspect_ratio_and_warned(tmp_path: Path) -> None:
    _copy_fixture(tmp_path)
    with Image.open(FIXTURE / "original.jpg") as image:
        rotated = image.transpose(Image.Transpose.ROTATE_90)
        exif = Image.Exif()
        exif[EXIF_ORIENTATION_TAG] = 6
        rotated.save(tmp_path / "original.jpg", exif=exif, quality=95)
    report = validate_pair(_record(), CONFIG, base_dir=tmp_path)
    assert report.is_valid, report.issues
    channel = report.measurements["channel"]
    assert channel["original_exif_orientation"] == 6
    assert channel["width_ratio"] == pytest.approx(0.6)
    assert any(
        issue.severity == "warning" and "EXIF orientation" in issue.message
        for issue in report.issues
    )


def test_invalid_transcript_is_error(tmp_path: Path) -> None:
    _copy_fixture(tmp_path)
    (tmp_path / "transcript.txt").write_text("   \n", encoding="utf-8")
    report = validate_pair(_record(), CONFIG, base_dir=tmp_path)
    assert "transcript is empty" in _errors(report)


def test_tolerance_must_be_explicit_and_bounded() -> None:
    with pytest.raises(PairValidationError):
        PairValidationConfig(aspect_ratio_tolerance=0.0)


def test_channel_comparison_reports_jpeg_changes() -> None:
    original = extract_image_metadata(FIXTURE / "original.jpg")
    transmitted = extract_image_metadata(FIXTURE / "transmitted.jpg")
    channel = compare_channel(original, transmitted)
    assert not channel.bytes_identical
    assert channel.size_ratio < 1
    assert channel.width_ratio == pytest.approx(0.6)
    assert channel.quantization_tables_changed is True
    assert channel.chroma_sampling_changed is False
    assert not channel.format_changed


def test_channel_comparison_leaves_non_jpeg_fields_unknown(tmp_path: Path) -> None:
    Image.fromarray(np.full((10, 20, 3), 200, dtype=np.uint8)).save(tmp_path / "a.png")
    Image.fromarray(np.full((5, 10, 3), 200, dtype=np.uint8)).save(tmp_path / "b.png")
    channel = compare_channel(
        extract_image_metadata(tmp_path / "a.png"),
        extract_image_metadata(tmp_path / "b.png"),
    )
    assert channel.quantization_tables_changed is None
    assert channel.chroma_sampling_changed is None
    assert channel.resolution_ratio == pytest.approx(0.25)
