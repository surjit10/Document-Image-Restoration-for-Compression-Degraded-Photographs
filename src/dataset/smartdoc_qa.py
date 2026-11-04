"""Adapter for the SmartDoc-QA dataset (Nayef et al., CBDAR 2015; Zenodo 5293201).

SmartDoc-QA is *not* a transmission-channel dataset. It contains smartphone
photographs of 30 paper documents taken under controlled capture distortions
(lighting, viewing angle, motion blur, out-of-focus blur). There is no
"original photo / transmitted photo" pair: the only references are

* the manually keyed text transcription of each document (``Ground_truth``), and
* the digital original of each document (``Original_documents``), which is a
  different representation of the page and is **not** pixel-aligned with any
  capture.

This module therefore never fabricates original/transmitted pairs. It parses the
documented file-name convention into explicit fields, attaches the matching
transcription, and exposes capture records for an OCR-based evaluation in which
the unrestored capture is the baseline.

Everything is read-only with respect to the dataset directory.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, asdict
from pathlib import Path
import re
from typing import Iterable

from PIL import Image


class SmartDocError(ValueError):
    """Raised for malformed SmartDoc-QA files or manifests."""


# Documented in the dataset README ("Documents"): D1-10 contemporary documents,
# D11-20 old administrative documents (Tobacco dataset), D21-30 shop receipts.
CATEGORY_BY_DOCUMENT_RANGE = (
    (range(1, 11), "modern_document"),
    (range(11, 21), "old_administrative_letter"),
    (range(21, 31), "receipt"),
)
CATEGORIES = tuple(name for _, name in CATEGORY_BY_DOCUMENT_RANGE)

# Observed from the transcriptions (not stated in the README): documents 1-20
# are English and the receipts 21-30 are French (Carrefour, La Poste, motorway
# toll receipts). Used for reporting only; OCR language is configured elsewhere.
LANGUAGE_BY_CATEGORY = {
    "modern_document": "eng",
    "old_administrative_letter": "eng",
    "receipt": "fra",
}

PHONES = {
    "Android": ("Samsung_phone", "Samsung Galaxy S4"),
    "WP": ("Nokia_phone", "Nokia Lumia 920"),
}

# Every capture in the dataset shows an upright portrait page rotated by a
# quarter turn (the phone was held in landscape). The README does not state
# this; it was observed on one capture per document and phone (see
# docs/smartdoc_qa_integration.md). The value is the EXIF orientation code that
# would display the capture upright: 6 = rotate 90 degrees clockwise.
CAPTURE_EXIF_ORIENTATION = 6

_NAME = re.compile(
    r"^(?P<mode>[SM])_Img_(?P<os>Android|WP)_D(?P<doc>\d+)_L(?P<light>\d)"
    r"_r(?P<distance>\d+)_a(?P<a>-?\d+)_b(?P<b>-?\d+)"
    r"(?:_(?P<blur>Mb|Ob)(?P<blur_level>\d+))?$"
)

MANIFEST_COLUMNS = (
    "image_id", "phone", "phone_model", "document_id", "category", "language",
    "distortion_mode", "light", "distance_cm", "angle_a", "angle_b",
    "blur_kind", "blur_level", "distortion_type", "distortion_family",
    "image_path", "transcript_path", "original_document_path",
    "width", "height", "exif_orientation", "file_size_bytes",
)


@dataclass(frozen=True, slots=True)
class CaptureRecord:
    image_id: str
    phone: str
    phone_model: str
    document_id: int
    category: str
    language: str
    distortion_mode: str  # "S" single distortion, "M" multiple distortions
    light: int
    distance_cm: int
    angle_a: int
    angle_b: int
    blur_kind: str  # "none", "motion", "out_of_focus"
    blur_level: str  # blur suffix number, or "" when there is no blur
    distortion_type: str
    distortion_family: str
    image_path: str  # relative to the dataset root
    transcript_path: str
    original_document_path: str
    width: int
    height: int
    exif_orientation: str
    file_size_bytes: int

    def to_row(self) -> dict[str, str]:
        return {key: str(value) for key, value in asdict(self).items()}


def category_of(document_id: int) -> str:
    for numbers, name in CATEGORY_BY_DOCUMENT_RANGE:
        if document_id in numbers:
            return name
    raise SmartDocError(f"document number outside 1-30: {document_id}")


def classify_distortion(
    mode: str, light: int, angle_a: int, angle_b: int, blur_kind: str
) -> tuple[str, str]:
    """Return (fine distortion type, coarse family) from decoded file-name fields.

    The dataset's own S/M label (single vs multiple distortions) is kept as the
    authority and is not re-derived. Observed combinations (Samsung and Nokia):
    S = lighting L1-L5 on the parallel position, or motion/out-of-focus blur
    under L2 on the parallel position; M = lighting L2-L4 x five capture
    positions x {no blur, motion blur, out-of-focus blur}. The fine type spells
    out light, viewing geometry and blur; the family is the (S/M, blur) cell
    used for reporting.
    """

    geometry = "parallel" if (angle_a, angle_b) == (0, 0) else "tilted"
    fine = f"{mode}|L{light}|{geometry}|{blur_kind}"
    prefix = "single" if mode == "S" else "multi"
    if blur_kind == "none":
        family = "single_light_only" if mode == "S" else "multi_no_blur"
    else:
        family = f"{prefix}_{blur_kind}_blur"
    return fine, family


def parse_image_name(stem: str) -> dict[str, str | int]:
    """Decode a SmartDoc-QA image file stem; raise on any unexpected name."""

    match = _NAME.match(stem)
    if match is None:
        raise SmartDocError(f"file name does not follow the SmartDoc-QA convention: {stem}")
    fields = match.groupdict()
    document = int(fields["doc"])
    category_of(document)  # validates the range
    kind = {None: "none", "Mb": "motion", "Ob": "out_of_focus"}[fields["blur"]]
    return {
        "mode": fields["mode"],
        "os": fields["os"],
        "document_id": document,
        "light": int(fields["light"]),
        "distance_cm": int(fields["distance"]),
        "angle_a": int(fields["a"]),
        "angle_b": int(fields["b"]),
        "blur_kind": kind,
        "blur_level": fields["blur_level"] or "",
    }


def locate_dataset_root(path: str | Path) -> Path:
    """Accept either the extracted ``Dataset SmartDoc-QA`` folder or its parent."""

    root = Path(path)
    for candidate in (root, root / "Dataset SmartDoc-QA"):
        if (candidate / "Captured_Images").is_dir() and (candidate / "Ground_truth").is_dir():
            return candidate
    raise SmartDocError(f"not a SmartDoc-QA dataset root: {root}")


def original_document_path(root: Path, document_id: int) -> str:
    matches = sorted((root / "Original_documents").glob(f"page_{document_id}.*"))
    return matches[0].relative_to(root).as_posix() if matches else ""


def decode_transcript(data: bytes) -> str:
    """Decode a transcription exactly as keyed, minus the byte-order mark.

    Some files start with a UTF-8 BOM; a BOM is not text and would otherwise be
    scored as one inserted character. Line endings are left untouched (the
    evaluation's text normalisation collapses all whitespace).
    """

    return data.decode("utf-8-sig")


def load_transcript(root: str | Path, record_or_path: CaptureRecord | str) -> str:
    relative = (
        record_or_path.transcript_path
        if isinstance(record_or_path, CaptureRecord)
        else record_or_path
    )
    path = Path(root) / relative
    if not path.is_file():
        raise SmartDocError(f"transcription does not exist: {path}")
    return decode_transcript(path.read_bytes())


def scan_captures(
    dataset_root: str | Path, *, phones: Iterable[str] | None = None
) -> list[CaptureRecord]:
    """Enumerate every captured image and join it to its transcription.

    Raises when a transcription is missing; never invents or skips a mapping.
    """

    root = locate_dataset_root(dataset_root)
    wanted = set(phones) if phones is not None else None
    records: list[CaptureRecord] = []
    for operating_system, (folder, model) in PHONES.items():
        if wanted is not None and folder not in wanted:
            continue
        image_directory = root / "Captured_Images" / folder / "Images"
        if not image_directory.is_dir():
            raise SmartDocError(f"missing image directory: {image_directory}")
        for image_path in sorted(image_directory.glob("*.jpg")):
            fields = parse_image_name(image_path.stem)
            if fields["os"] != operating_system:
                raise SmartDocError(
                    f"{image_path.name} is in {folder} but names {fields['os']}"
                )
            document = int(fields["document_id"])
            transcript = f"Ground_truth/page_{document}.txt"
            if not (root / transcript).is_file():
                raise SmartDocError(f"missing transcription for document {document}")
            fine, family = classify_distortion(
                str(fields["mode"]), int(fields["light"]), int(fields["angle_a"]),
                int(fields["angle_b"]), str(fields["blur_kind"]),
            )
            with Image.open(image_path) as image:
                width, height = image.size
                orientation = image.getexif().get(274)
            category = category_of(document)
            records.append(
                CaptureRecord(
                    image_id=f"{folder.split('_')[0].lower()}__{image_path.stem}",
                    phone=folder,
                    phone_model=model,
                    document_id=document,
                    category=category,
                    language=LANGUAGE_BY_CATEGORY[category],
                    distortion_mode=str(fields["mode"]),
                    light=int(fields["light"]),
                    distance_cm=int(fields["distance_cm"]),
                    angle_a=int(fields["angle_a"]),
                    angle_b=int(fields["angle_b"]),
                    blur_kind=str(fields["blur_kind"]),
                    blur_level=str(fields["blur_level"]),
                    distortion_type=fine,
                    distortion_family=family,
                    image_path=image_path.relative_to(root).as_posix(),
                    transcript_path=transcript,
                    original_document_path=original_document_path(root, document),
                    width=width,
                    height=height,
                    exif_orientation="" if orientation is None else str(orientation),
                    file_size_bytes=image_path.stat().st_size,
                )
            )
    ids = [record.image_id for record in records]
    if len(ids) != len(set(ids)):
        raise SmartDocError("image identifiers are not unique")
    return records


def write_manifest(records: Iterable[CaptureRecord], path: str | Path) -> int:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for record in records:
            writer.writerow(record.to_row())
            count += 1
    return count


def read_manifest(path: str | Path) -> list[dict[str, str]]:
    manifest = Path(path)
    if not manifest.is_file():
        raise SmartDocError(f"manifest does not exist: {manifest}")
    with manifest.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = [c for c in MANIFEST_COLUMNS if c not in (reader.fieldnames or ())]
        if missing:
            raise SmartDocError("manifest is missing columns: " + ", ".join(missing))
        rows = [dict(row) for row in reader]
    ids = [row["image_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise SmartDocError("manifest image_id values are not unique")
    return rows
