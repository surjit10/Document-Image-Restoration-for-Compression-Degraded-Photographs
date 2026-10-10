from pathlib import Path

from src.dataset.transcript_validator import validate_transcript


def test_valid_utf8_nfc_transcript(tmp_path: Path) -> None:
    path = tmp_path / "DOC_0001.txt"
    path.write_text("Café invoice\nTotal: 50\n", encoding="utf-8", newline="\n")
    assert validate_transcript(path).is_valid


def test_empty_transcript_is_invalid(tmp_path: Path) -> None:
    path = tmp_path / "empty.txt"
    path.write_text("  \n", encoding="utf-8")
    report = validate_transcript(path)
    assert not report.is_valid
    assert "transcript is empty" in report.issues


def test_missing_transcript_is_invalid(tmp_path: Path) -> None:
    report = validate_transcript(tmp_path / "missing.txt")
    assert not report.is_valid
    assert report.issues == ("file does not exist",)

