from types import SimpleNamespace

import numpy as np
import pytest

from src.evaluation.ocr import OcrError, TesseractConfig, run_tesseract


def test_tesseract_requires_explicit_configuration() -> None:
    with pytest.raises(ValueError, match="language"):
        TesseractConfig(executable="tesseract", language="", page_segmentation_mode=6)
    with pytest.raises(ValueError, match="between 0 and 13"):
        TesseractConfig(executable="tesseract", language="eng", page_segmentation_mode=14)


def test_tesseract_command_and_output_with_controlled_runner() -> None:
    captured = {}

    def fake_runner(command, **kwargs):
        captured["command"] = command
        captured["input"] = kwargs["input"]
        return SimpleNamespace(returncode=0, stdout=b"Recognized text\n", stderr=b"")

    config = TesseractConfig(
        executable="configured-tesseract",
        language="configured-language",
        page_segmentation_mode=6,
    )
    result = run_tesseract(np.zeros((8, 12), dtype=np.uint8), config, runner=fake_runner)
    assert captured["command"] == [
        "configured-tesseract", "stdin", "stdout", "-l",
        "configured-language", "--psm", "6",
    ]
    assert captured["input"].startswith(b"\x89PNG")
    assert result.text == "Recognized text\n"
    assert result.runtime_ms >= 0


def test_tesseract_failure_is_not_hidden() -> None:
    def failing_runner(command, **kwargs):
        return SimpleNamespace(returncode=1, stdout=b"", stderr=b"language data missing")

    config = TesseractConfig(
        executable="configured-tesseract",
        language="configured-language",
        page_segmentation_mode=6,
    )
    with pytest.raises(OcrError, match="language data missing"):
        run_tesseract(np.zeros((2, 2), dtype=np.uint8), config, runner=failing_runner)


def test_optional_engine_and_tessdata_are_passed_explicitly() -> None:
    captured = {}

    def fake_runner(command, **kwargs):
        captured["command"] = command
        return SimpleNamespace(returncode=0, stdout=b"text", stderr=b"")

    config = TesseractConfig(
        executable="configured-tesseract",
        language="eng",
        page_segmentation_mode=3,
        engine_mode=1,
        tessdata_directory="configured-tessdata",
    )
    run_tesseract(np.zeros((2, 2), dtype=np.uint8), config, runner=fake_runner)
    assert captured["command"][-4:] == ["--psm", "3", "--tessdata-dir", "configured-tessdata"]
    assert captured["command"][-6:-4] == ["--oem", "1"]

