import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.core.config import ConfigError
from src.evaluation.ocr_comparison import (
    ORIGINAL_REFERENCE,
    TRANSMISSION_BASELINE,
    OcrEvaluationConfig,
    load_ocr_evaluation_config,
    run_ocr_comparison,
    save_ocr_comparison,
)
from src.evaluation.ocr import TesseractConfig
from src.evaluation.text_normalization import TextNormalizationPolicy


def _config() -> OcrEvaluationConfig:
    return OcrEvaluationConfig(
        purpose="controlled_test",
        engine="tesseract",
        tesseract=TesseractConfig(
            executable="controlled-tesseract",
            language="eng",
            page_segmentation_mode=3,
            engine_mode=1,
        ),
        normalization=TextNormalizationPolicy(
            unicode_form="NFC",
            preserve_case=True,
            collapse_whitespace=True,
            strip_outer_whitespace=True,
        ),
    )


def _images() -> dict[str, np.ndarray]:
    image = np.full((12, 20), 255, dtype=np.uint8)
    return {
        ORIGINAL_REFERENCE: image,
        TRANSMISSION_BASELINE: image,
        "C0_binary": image,
    }


def test_fixed_ocr_configuration_metrics_and_recovery() -> None:
    predictions = iter((b"hello world\n", b"hello wurld\n", b"hello world\n"))
    commands = []

    def fake_runner(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0, stdout=next(predictions), stderr=b"")

    result = run_ocr_comparison(
        "DOC_TEST", _images(), "hello  world", _config(), runner=fake_runner
    )

    assert result.succeeded
    assert len(commands) == 3
    assert all(command == commands[0] for command in commands)
    assert result.evaluations[ORIGINAL_REFERENCE].cer.value == 0
    assert result.evaluations[TRANSMISSION_BASELINE].cer.value == pytest.approx(1 / 11)
    assert result.evaluations["C0_binary"].wer.value == 0
    assert result.recovery_by_restoration["C0_binary"].value == 1


def test_ocr_failure_is_recorded_not_scored_as_empty_text() -> None:
    def failing_runner(command, **kwargs):
        return SimpleNamespace(returncode=1, stdout=b"", stderr=b"missing data")

    result = run_ocr_comparison(
        "DOC_TEST", _images(), "reference", _config(), runner=failing_runner
    )

    assert not result.succeeded
    failed = result.evaluations[ORIGINAL_REFERENCE]
    assert failed.status == "failed"
    assert failed.predicted_text is None
    assert failed.cer is None
    assert "missing data" in failed.error


def test_comparison_requires_reference_baseline_restoration_and_text() -> None:
    image = np.zeros((2, 2), dtype=np.uint8)
    with pytest.raises(ValueError, match="original_reference"):
        run_ocr_comparison("DOC", {"restored": image}, "text", _config())
    with pytest.raises(ValueError, match="restored image"):
        run_ocr_comparison(
            "DOC",
            {ORIGINAL_REFERENCE: image, TRANSMISSION_BASELINE: image},
            "text",
            _config(),
        )
    with pytest.raises(ValueError, match="must not be empty"):
        run_ocr_comparison("DOC", _images(), "  \n", _config())


def test_loads_explicit_smoke_configuration() -> None:
    config = load_ocr_evaluation_config("configs/smoke_test_ocr.yaml")
    assert config.purpose == "unfrozen_smoke_test_only_not_research_parameters"
    assert config.tesseract.language == "eng"
    assert config.tesseract.engine_mode == 1
    assert config.tesseract.page_segmentation_mode == 3
    assert Path(config.tesseract.executable).is_absolute()
    assert Path(config.tesseract.tessdata_directory).is_absolute()
    assert config.normalization.collapse_whitespace is True


def test_loader_accepts_decided_and_rejects_unresolved_configuration(tmp_path: Path) -> None:
    config = load_ocr_evaluation_config("configs/ocr.yaml")
    assert config.tesseract.page_segmentation_mode == 11
    unresolved = tmp_path / "ocr.yaml"
    unresolved.write_text(
        Path("configs/ocr.yaml").read_text().replace("page_segmentation_mode: 11", "page_segmentation_mode: null")
    )
    with pytest.raises(ConfigError, match="unresolved"):
        load_ocr_evaluation_config(unresolved)


def test_saves_report_text_and_configuration_without_silent_overwrite(
    tmp_path: Path,
) -> None:
    predictions = iter((b"reference", b"baseline", b"restored"))

    def fake_runner(command, **kwargs):
        return SimpleNamespace(returncode=0, stdout=next(predictions), stderr=b"")

    config = _config()
    result = run_ocr_comparison(
        "DOC_TEST", _images(), "reference", config, runner=fake_runner
    )
    report_path, config_path = save_ocr_comparison(result, config, tmp_path)

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["document_id"] == "DOC_TEST"
    assert report["evaluations"]["C0_binary"]["predicted_text"] == "restored"
    assert config_path.is_file()
    assert (tmp_path / "C0_binary.txt").read_text(encoding="utf-8") == "restored"
    with pytest.raises(ValueError, match="already exists"):
        save_ocr_comparison(result, config, tmp_path)
