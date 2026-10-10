from pathlib import Path

from src.dataset.manifest import REQUIRED_COLUMNS, validate_manifest


def _write_manifest(path: Path, rows: list[list[str]]) -> None:
    lines = [",".join(REQUIRED_COLUMNS)] + [",".join(row) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _valid_row(document_id: str = "DOC_0001") -> list[str]:
    values = {
        "document_id": document_id,
        "source_group_id": "SOURCE_0001",
        "category": "clean_laser_print",
        "original_path": f"data/raw/original/{document_id}.jpg",
        "transmitted_path": f"data/raw/transmitted/{document_id}.jpg",
        "document_mode_path": "",
        "transcript_path": f"data/ground_truth/transcripts/{document_id}.txt",
        "platform_name": "configured-platform",
        "platform_version": "recorded-version",
        "transmission_mode": "image",
        "transmission_date": "2026-10-11",
        "capture_device": "recorded-capture-device",
        "receiving_device": "recorded-receiving-device",
        "retrieval_method": "recorded-method",
        "original_sha256": "",
        "transmitted_sha256": "",
        "transcription_verified": "false",
        "pair_verified": "false",
        "channel_metadata_status": "pending",
        "split": "",
    }
    return [values[column] for column in REQUIRED_COLUMNS]


def test_header_only_manifest_is_valid_structure(tmp_path: Path) -> None:
    path = tmp_path / "documents.csv"
    _write_manifest(path, [])
    report = validate_manifest(path)
    assert report.is_valid
    assert report.record_count == 0


def test_valid_pending_record(tmp_path: Path) -> None:
    path = tmp_path / "documents.csv"
    _write_manifest(path, [_valid_row()])
    report = validate_manifest(path)
    assert report.is_valid
    assert report.record_count == 1


def test_duplicate_id_and_invalid_category_are_reported(tmp_path: Path) -> None:
    path = tmp_path / "documents.csv"
    first = _valid_row()
    second = _valid_row()
    second[REQUIRED_COLUMNS.index("category")] = "invented-category"
    _write_manifest(path, [first, second])
    report = validate_manifest(path)
    messages = [issue.message for issue in report.issues]
    assert "must be unique" in messages
    assert "must use one declared primary category" in messages


def test_missing_columns_are_reported(tmp_path: Path) -> None:
    path = tmp_path / "documents.csv"
    path.write_text("document_id,category\nDOC_0001,clean_laser_print\n", encoding="utf-8")
    report = validate_manifest(path)
    assert not report.is_valid
    assert "missing columns" in report.issues[0].message

