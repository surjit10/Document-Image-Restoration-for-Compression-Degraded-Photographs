"""Integration checks on synthetic variants of the tracked fixture."""

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.evaluation.experiments import BootstrapSettings, run_experiment
from src.evaluation.ocr import TesseractConfig
from src.evaluation.ocr_config import OcrSettings
from src.evaluation.text_normalization import TextNormalizationPolicy
from src.pipeline.c0_configuration import load_c0_config
from src.pipeline.runner import STANDARD_VARIANTS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXTURE = PROJECT_ROOT / "data" / "fixtures" / "sample_01"
SMOKE_CONFIG = PROJECT_ROOT / "configs" / "smoke_test_c0.yaml"
OCR = OcrSettings(
    TesseractConfig("controlled-ocr", "configured", 6),
    TextNormalizationPolicy("NFC", True, True, True),
)


def _fake_ocr(text: str):
    def runner(command, **kwargs):
        return SimpleNamespace(returncode=0, stdout=text.encode(), stderr=b"")

    return runner


def _make_documents(directory: Path) -> list[dict[str, str]]:
    """Upright, perspective-distorted, shadowed, and blank synthetic documents."""

    original = cv2.imread(str(FIXTURE / "original.jpg"))
    height, width = original.shape[:2]
    corners = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    skewed = np.float32([[60, 30], [width - 20, 0], [width, height], [10, height - 40]])
    perspective = cv2.warpPerspective(
        original, cv2.getPerspectiveTransform(corners, skewed), (width, height),
        borderValue=(90, 90, 90),
    )
    gradient = np.linspace(0.55, 1.0, width, dtype=np.float32)[None, :, None]
    shadowed = np.clip(original.astype(np.float32) * gradient, 0, 255).astype(np.uint8)
    blank = np.full_like(original, 240)

    documents = {"UPRIGHT": original, "PERSPECTIVE": perspective, "SHADOW": shadowed, "BLANK": blank}
    transcript = (FIXTURE / "transcript.txt").read_text(encoding="utf-8")
    records = []
    for document_id, image in documents.items():
        cv2.imwrite(str(directory / f"{document_id}_original.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        small = cv2.resize(image, (width * 3 // 5, height * 3 // 5), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(directory / f"{document_id}_transmitted.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 35])
        (directory / f"{document_id}.txt").write_text(transcript, encoding="utf-8")
        records.append(
            {
                "document_id": document_id,
                "source_group_id": f"GROUP_{document_id}",
                "original_path": f"{document_id}_original.jpg",
                "transmitted_path": f"{document_id}_transmitted.jpg",
                "transcript_path": f"{document_id}.txt",
                "split": "development",
            }
        )
    return records


@pytest.fixture(scope="module")
def documents(tmp_path_factory) -> tuple[Path, list[dict[str, str]]]:
    directory = tmp_path_factory.mktemp("documents")
    return directory, _make_documents(directory)


def test_every_variant_and_ablation_is_recorded_for_every_document(documents, tmp_path: Path) -> None:
    directory, records = documents
    variants = list(STANDARD_VARIANTS.values())
    summary = run_experiment(
        records, load_c0_config(SMOKE_CONFIG), variants, tmp_path,
        base_dir=directory, ocr=None, bootstrap=None,
    )
    assert summary["document_errors"] == {}
    for name in ("C3", "C4", "C34"):
        assert summary["variant_failures"][name] == len(records)
    assert summary["stage_cache"]["hits"] > 0
    for record in records:
        metrics = json.loads((tmp_path / record["document_id"] / "metrics.json").read_text())
        assert set(metrics["variants"]) == set(STANDARD_VARIANTS)
        for name in ("C0", "A1", "A2", "A3", "A4"):
            report = json.loads(
                (tmp_path / record["document_id"] / name / "run_report.json").read_text()
            )
            assert report["configuration"] == name
            if report["succeeded"]:
                assert (tmp_path / record["document_id"] / name / "04_binarization.png").is_file()
            else:
                assert report["failure_reason"]


def test_ocr_scoring_builds_table_contrasts_and_interaction(documents, tmp_path: Path) -> None:
    directory, records = documents
    transcript = (FIXTURE / "transcript.txt").read_text(encoding="utf-8")
    summary = run_experiment(
        records[:2], load_c0_config(SMOKE_CONFIG),
        [STANDARD_VARIANTS[name] for name in ("C0", "C3", "A3")],
        tmp_path, base_dir=directory, ocr=OCR,
        bootstrap=BootstrapSettings(resamples=100, confidence=0.9, seed=0),
        runner=_fake_ocr(transcript),
    )
    rows = {row["configuration"]: row for row in summary["comparison_table"]}
    assert rows["original_reference"]["status"] == "available"
    assert rows["C3"]["status"] == "unavailable_no_valid_results"
    assert rows["C3"]["failed_count"] == 2
    contrast = summary["stage_contrasts"]["stage3_effect_with_classical_stage4"]
    assert contrast["status"] == "unavailable_no_paired_documents"
    assert summary["interaction"]["document_count"] == 0
    restored = tmp_path / records[0]["document_id"] / "C0" / "ocr_restored.txt"
    assert restored.read_text(encoding="utf-8") == transcript


def test_unreadable_document_error_does_not_stop_others(documents, tmp_path: Path) -> None:
    directory, records = documents
    broken = dict(records[0], document_id="BROKEN", transmitted_path="missing.jpg")
    summary = run_experiment(
        [broken, records[1]], load_c0_config(SMOKE_CONFIG), [STANDARD_VARIANTS["C0"]],
        tmp_path, base_dir=directory, ocr=None, bootstrap=None,
    )
    assert "BROKEN" in summary["document_errors"]
    assert (tmp_path / records[1]["document_id"] / "C0" / "run_report.json").is_file()
