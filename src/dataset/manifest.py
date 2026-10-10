"""CSV manifest loading and validation without fabricated defaults."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import re


REQUIRED_COLUMNS = (
    "document_id", "source_group_id", "category", "original_path",
    "transmitted_path", "document_mode_path", "transcript_path",
    "platform_name", "platform_version", "transmission_mode",
    "transmission_date", "capture_device", "receiving_device",
    "retrieval_method", "original_sha256", "transmitted_sha256",
    "transcription_verified", "pair_verified", "channel_metadata_status", "split",
)

ALLOWED_CATEGORIES = {
    "clean_laser_print", "small_print", "low_contrast_photocopy",
    "ruled_tabular_form", "handwriting", "colored_stamp_or_signature",
}
ALLOWED_SPLITS = {"", "development", "final_test"}
ALLOWED_METADATA_STATUSES = {"pending", "complete", "failed"}
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True, slots=True)
class ManifestIssue:
    row_number: int | None
    field: str | None
    message: str


@dataclass(frozen=True, slots=True)
class ManifestReport:
    record_count: int
    issues: tuple[ManifestIssue, ...]

    @property
    def is_valid(self) -> bool:
        return not self.issues


def _validate_hash(value: str, field: str, row_number: int) -> list[ManifestIssue]:
    if not value:
        return []
    if SHA256_PATTERN.fullmatch(value) is None:
        return [ManifestIssue(row_number, field, "must be blank or a lowercase SHA-256 digest")]
    return []


def _validate_boolean(value: str, field: str, row_number: int) -> list[ManifestIssue]:
    if value not in {"true", "false"}:
        return [ManifestIssue(row_number, field, "must be 'true' or 'false'")]
    return []


def validate_manifest(path: str | Path) -> ManifestReport:
    """Validate manifest structure and values without requiring collected data."""

    manifest_path = Path(path)
    if not manifest_path.is_file():
        issue = ManifestIssue(None, None, f"manifest does not exist: {manifest_path}")
        return ManifestReport(0, (issue,))

    issues: list[ManifestIssue] = []
    try:
        with manifest_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            columns = tuple(reader.fieldnames or ())
            missing = [column for column in REQUIRED_COLUMNS if column not in columns]
            if missing:
                issue = ManifestIssue(1, None, "missing columns: " + ", ".join(missing))
                return ManifestReport(0, (issue,))
            records = list(reader)
    except (OSError, UnicodeError, csv.Error) as exc:
        return ManifestReport(0, (ManifestIssue(None, None, f"could not read manifest: {exc}"),))

    seen_ids: set[str] = set()
    for row_number, record in enumerate(records, start=2):
        document_id = record["document_id"].strip()
        if not document_id:
            issues.append(ManifestIssue(row_number, "document_id", "must not be empty"))
        elif document_id in seen_ids:
            issues.append(ManifestIssue(row_number, "document_id", "must be unique"))
        seen_ids.add(document_id)

        category = record["category"].strip()
        if category not in ALLOWED_CATEGORIES:
            issues.append(ManifestIssue(row_number, "category", "must use one declared primary category"))

        for field in ("source_group_id", "original_path", "transmitted_path", "transcript_path"):
            if not record[field].strip():
                issues.append(ManifestIssue(row_number, field, "must not be empty"))

        issues.extend(_validate_hash(record["original_sha256"].strip(), "original_sha256", row_number))
        issues.extend(_validate_hash(record["transmitted_sha256"].strip(), "transmitted_sha256", row_number))
        issues.extend(_validate_boolean(record["transcription_verified"].strip(), "transcription_verified", row_number))
        issues.extend(_validate_boolean(record["pair_verified"].strip(), "pair_verified", row_number))

        metadata_status = record["channel_metadata_status"].strip()
        if metadata_status not in ALLOWED_METADATA_STATUSES:
            issues.append(ManifestIssue(row_number, "channel_metadata_status", "must be pending, complete, or failed"))
        split = record["split"].strip()
        if split not in ALLOWED_SPLITS:
            issues.append(ManifestIssue(row_number, "split", "must be blank, development, or final_test"))

    return ManifestReport(len(records), tuple(issues))


def load_manifest_records(path: str | Path) -> list[dict[str, str]]:
    """Load rows only after the manifest passes structural validation."""

    manifest_path = Path(path)
    report = validate_manifest(manifest_path)
    if not report.is_valid:
        messages = "; ".join(issue.message for issue in report.issues)
        raise ValueError(f"manifest is invalid: {messages}")
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


