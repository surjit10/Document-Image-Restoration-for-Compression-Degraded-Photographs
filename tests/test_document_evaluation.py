from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.core.config import ConfigError
from src.evaluation.document_evaluation import (
    compare_to_references,
    evaluate_image,
    evaluate_text,
)
from src.evaluation.metrics import character_error_rate
from src.evaluation.ocr import TesseractConfig
from src.evaluation.ocr_config import load_ocr_settings
from src.evaluation.text_normalization import TextNormalizationPolicy


PROJECT_ROOT = Path(__file__).resolve().parents[1]
POLICY = TextNormalizationPolicy(
    unicode_form="NFC",
    preserve_case=True,
    collapse_whitespace=True,
    strip_outer_whitespace=True,
)


def _rate(reference: str, hypothesis: str):
    return character_error_rate(reference, hypothesis)


def test_evaluate_text_normalizes_both_sides() -> None:
    result = evaluate_text("DOC", "C0", "Total:  10\n", " Total: 1O ", POLICY)
    assert result.reference_text == "Total: 10"
    assert result.predicted_text == "Total: 1O"
    assert result.cer.edit_distance == 1
    assert result.wer.value == pytest.approx(0.5)


def test_evaluate_image_uses_fixed_ocr_and_records_runtime() -> None:
    def runner(command, **kwargs):
        return SimpleNamespace(returncode=0, stdout=b"hello world\n", stderr=b"")

    config = TesseractConfig("configured-tesseract", "configured-language", 6)
    result = evaluate_image(
        "DOC", "transmission_baseline", np.zeros((4, 4), dtype=np.uint8),
        "hello world", config, POLICY, runner=runner,
    )
    assert result.cer.value == 0.0
    assert result.metadata["ocr_command"][0] == "configured-tesseract"
    assert result.metadata["raw_predicted_text"] == "hello world\n"


def test_reference_comparison_reports_all_quantities() -> None:
    comparison = compare_to_references(
        _rate("abcdefghijklmnopqrst", "abcdefghijklmnopqrsX"),   # 0.05
        _rate("abcdefghijklmnopqrst", "abcdeXXXXXklmnopqrst"),   # 0.25
        _rate("abcdefghijklmnopqrst", "abcdefghXXklmnopqrst"),   # 0.10
    )
    assert comparison.recovery.value == pytest.approx(0.75)
    assert comparison.absolute_cer_change == pytest.approx(-0.15)
    assert comparison.relative_cer_reduction == pytest.approx(0.6)


def test_reference_comparison_undefined_cases_keep_reasons() -> None:
    perfect = _rate("abcd", "abcd")
    empty = _rate("", "x")
    undefined = compare_to_references(perfect, empty, perfect)
    assert undefined.recovery.status == "undefined_error_rate"
    assert undefined.absolute_cer_change is None

    zero_baseline = compare_to_references(perfect, perfect, _rate("abcd", "abcX"))
    assert zero_baseline.relative_status == "undefined_zero_baseline"
    assert zero_baseline.recovery.status == "undefined_no_baseline_gap"
    assert zero_baseline.absolute_cer_change == pytest.approx(0.25)


def test_project_ocr_configuration_records_team_decision() -> None:
    settings = load_ocr_settings(PROJECT_ROOT / "configs" / "ocr.yaml")
    assert settings.tesseract.language == "eng"
    assert settings.tesseract.page_segmentation_mode == 11


def test_unresolved_ocr_configuration_fails_clearly(tmp_path: Path) -> None:
    path = tmp_path / "ocr.yaml"
    path.write_text(
        (PROJECT_ROOT / "configs" / "ocr.yaml").read_text().replace("language: eng", "language: null")
    )
    with pytest.raises(ConfigError, match="unresolved"):
        load_ocr_settings(path)


def test_resolved_ocr_configuration_loads(tmp_path: Path) -> None:
    path = tmp_path / "ocr.yaml"
    path.write_text(
        "schema_version: 1\nengine: tesseract\nexecutable: tesseract\n"
        "language: configured\npage_segmentation_mode: 6\n"
        "text_normalization:\n  unicode_form: NFC\n  preserve_case: true\n"
        "  preserve_meaningful_punctuation: true\n  collapse_whitespace: true\n"
        "  strip_outer_whitespace: true\n",
        encoding="utf-8",
    )
    settings = load_ocr_settings(path)
    assert settings.tesseract.page_segmentation_mode == 6
    assert settings.normalization.collapse_whitespace is True

    path.write_text(
        path.read_text(encoding="utf-8").replace("page_segmentation_mode: 6", "page_segmentation_mode: 99"),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="between 0 and 13"):
        load_ocr_settings(path)


def test_ocr_loader_resolves_optional_runtime_paths_relative_to_config(
    tmp_path: Path,
) -> None:
    tools = tmp_path / "tools"
    tools.mkdir()
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    path = config_dir / "ocr.yaml"
    path.write_text(
        "schema_version: 1\nengine: tesseract\nexecutable: ../tools/tesseract\n"
        "tessdata_directory: ../tools/tessdata\nlanguage: eng\nengine_mode: 1\n"
        "page_segmentation_mode: 3\ntext_normalization:\n  unicode_form: NFC\n"
        "  preserve_case: true\n  preserve_meaningful_punctuation: true\n"
        "  collapse_whitespace: true\n  strip_outer_whitespace: true\n",
        encoding="utf-8",
    )
    settings = load_ocr_settings(path)
    assert settings.tesseract.engine_mode == 1
    assert settings.tesseract.executable == str((tools / "tesseract").resolve())
    assert settings.tesseract.tessdata_directory == str((tools / "tessdata").resolve())
