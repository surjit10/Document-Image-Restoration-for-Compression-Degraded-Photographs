"""Ground-truth transcript checks that do not alter source text."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import unicodedata


@dataclass(frozen=True, slots=True)
class TranscriptReport:
    path: Path
    is_valid: bool
    issues: tuple[str, ...]


def validate_transcript(path: str | Path) -> TranscriptReport:
    transcript_path = Path(path)
    issues: list[str] = []
    if not transcript_path.is_file():
        return TranscriptReport(transcript_path, False, ("file does not exist",))
    try:
        text = transcript_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        return TranscriptReport(transcript_path, False, (f"not readable UTF-8 text: {exc}",))

    if not text.strip():
        issues.append("transcript is empty")
    if unicodedata.normalize("NFC", text) != text:
        issues.append("transcript is not normalized to Unicode NFC")
    if "\r" in text:
        issues.append("transcript must use LF line endings")
    return TranscriptReport(transcript_path, not issues, tuple(issues))

