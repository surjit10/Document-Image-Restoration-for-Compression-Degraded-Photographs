#!/usr/bin/env python3
"""Create one deterministic synthetic document pair for local smoke testing."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "fixtures" / "sample_01"


def _draw_source_page() -> np.ndarray:
    page = np.full((1000, 760, 3), 246, dtype=np.uint8)
    ink = (28, 28, 28)
    blue = (125, 65, 25)

    cv2.putText(
        page,
        "DOCUMENT RESTORATION TEST",
        (54, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.05,
        ink,
        2,
        cv2.LINE_AA,
    )
    cv2.line(page, (54, 116), (705, 116), ink, 2, cv2.LINE_AA)

    lines = (
        "Reference ID: SYNTHETIC_0001",
        "This page is a generated test fixture.",
        "It contains text, numbers, and a small table.",
        "Compression may soften edges and character strokes.",
        "The quick brown fox jumps over the lazy dog.",
        "Digits: 0123456789    Amount: 1,234.50",
    )
    for index, line in enumerate(lines):
        cv2.putText(
            page,
            line,
            (58, 180 + index * 66),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.67,
            ink,
            1,
            cv2.LINE_AA,
        )

    top, bottom = 625, 840
    left, right = 58, 702
    middle = 430
    cv2.rectangle(page, (left, top), (right, bottom), ink, 2)
    cv2.line(page, (middle, top), (middle, bottom), ink, 2)
    for row_y in (680, 735, 790):
        cv2.line(page, (left, row_y), (right, row_y), ink, 1)
    table_rows = (
        ("ITEM", "VALUE"),
        ("Page detection", "Enabled"),
        ("Illumination", "Gradient"),
        ("JPEG quality", "Degraded"),
    )
    for row_index, (label, value) in enumerate(table_rows):
        baseline = 663 + row_index * 55
        cv2.putText(page, label, (74, baseline), cv2.FONT_HERSHEY_SIMPLEX, 0.53, ink, 1, cv2.LINE_AA)
        cv2.putText(page, value, (450, baseline), cv2.FONT_HERSHEY_SIMPLEX, 0.53, ink, 1, cv2.LINE_AA)

    cv2.circle(page, (640, 925), 45, blue, 3, cv2.LINE_AA)
    cv2.putText(page, "TEST", (606, 932), cv2.FONT_HERSHEY_SIMPLEX, 0.47, blue, 1, cv2.LINE_AA)
    return page


def _make_document_photo(page: np.ndarray) -> np.ndarray:
    canvas_height, canvas_width = 900, 1200
    horizontal = np.linspace(82, 116, canvas_width, dtype=np.float32)
    background = np.tile(horizontal, (canvas_height, 1))
    canvas = np.repeat(background[:, :, None], 3, axis=2)

    source = np.float32(
        [[0, 0], [page.shape[1] - 1, 0], [page.shape[1] - 1, page.shape[0] - 1], [0, page.shape[0] - 1]]
    )
    destination = np.float32([[205, 55], [1015, 115], [1065, 845], [125, 790]])
    transform = cv2.getPerspectiveTransform(source, destination)

    mask = cv2.warpPerspective(
        np.full(page.shape[:2], 255, dtype=np.uint8),
        transform,
        (canvas_width, canvas_height),
    )
    shadow = cv2.GaussianBlur(mask, (0, 0), sigmaX=18, sigmaY=18)
    canvas -= (shadow[:, :, None].astype(np.float32) / 255.0) * 24.0

    warped_page = cv2.warpPerspective(page, transform, (canvas_width, canvas_height))
    page_region = mask > 0
    canvas[page_region] = warped_page[page_region]

    illumination = np.linspace(0.72, 1.08, canvas_width, dtype=np.float32)
    canvas *= illumination[None, :, None]
    return np.clip(np.rint(canvas), 0, 255).astype(np.uint8)


def create_fixture(output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    original = _make_document_photo(_draw_source_page())
    original_path = output_dir / "original.jpg"
    transmitted_path = output_dir / "transmitted.jpg"

    if not cv2.imwrite(str(original_path), original, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise RuntimeError(f"could not write {original_path}")

    transmitted = cv2.resize(original, (720, 540), interpolation=cv2.INTER_AREA)
    if not cv2.imwrite(
        str(transmitted_path),
        transmitted,
        [cv2.IMWRITE_JPEG_QUALITY, 35],
    ):
        raise RuntimeError(f"could not write {transmitted_path}")
    return original_path, transmitted_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    original_path, transmitted_path = create_fixture(args.output_dir)
    print(f"Created: {original_path}")
    print(f"Created: {transmitted_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
