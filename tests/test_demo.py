from io import BytesIO
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
import pytest

from src.demo import (
    UploadError,
    available_pipeline_configs,
    ocr_status,
    outputs_zip,
    read_upload,
    run_demo,
)
from src.pipeline.runner import STANDARD_VARIANTS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXTURE = PROJECT_ROOT / "data" / "fixtures" / "sample_01"


def test_jpeg_upload_keeps_quantization_evidence() -> None:
    document = read_upload("photo.jpg", (FIXTURE / "transmitted.jpg").read_bytes())
    assert document.has_jpeg_evidence
    assert document.image.shape == (540, 720, 3)


def test_png_upload_runs_with_declared_metadata_free_fallback() -> None:
    buffer = BytesIO()
    Image.open(FIXTURE / "transmitted.jpg").save(buffer, format="PNG")
    document = read_upload("photo.png", buffer.getvalue())
    assert not document.has_jpeg_evidence
    configs = available_pipeline_configs(PROJECT_ROOT / "configs")
    result = run_demo(document, configs["smoke_test_c0.yaml"], STANDARD_VARIANTS["C0"])
    assert result.succeeded
    assert result.stages["artifact_repair"].status.value == "fallback"
    with zipfile.ZipFile(BytesIO(outputs_zip(result, {"input": "text"}))) as archive:
        assert "04_binarization.png" in archive.namelist()
        assert archive.read("ocr_input.txt") == b"text"


@pytest.mark.parametrize(
    ("name", "data", "message"),
    [
        ("empty.jpg", b"", "empty"),
        ("notes.jpg", b"not an image", "could not be decoded"),
    ],
)
def test_invalid_uploads_are_rejected(name: str, data: bytes, message: str) -> None:
    with pytest.raises(UploadError, match=message):
        read_upload(name, data)


def test_unsupported_format_and_tiny_image_are_rejected() -> None:
    buffer = BytesIO()
    Image.fromarray(np.zeros((40, 40, 3), dtype=np.uint8)).save(buffer, format="BMP")
    with pytest.raises(UploadError, match="unsupported format"):
        read_upload("scan.bmp", buffer.getvalue())
    buffer = BytesIO()
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(buffer, format="PNG")
    with pytest.raises(UploadError, match="too small"):
        read_upload("tiny.png", buffer.getvalue())


def test_only_complete_pipeline_configs_are_offered_and_ocr_reports_reason(tmp_path: Path) -> None:
    configs = available_pipeline_configs(PROJECT_ROOT / "configs")
    assert list(configs) == [
        "c0.yaml",
        "smoke_test_c0.yaml",
        "smoke_test_c0_v2.yaml",
        "smoke_test_c0_v3.yaml",
    ]
    assert configs["smoke_test_c0.yaml"].enhancements is None
    assert configs["smoke_test_c0_v2.yaml"].enhancements is not None
    assert configs["smoke_test_c0_v2.yaml"].enhancements.text_enhancement is None
    assert configs["smoke_test_c0_v3.yaml"].enhancements is not None
    assert configs["smoke_test_c0_v3.yaml"].enhancements.text_enhancement is not None
    settings, reason = ocr_status(PROJECT_ROOT / "configs" / "ocr.yaml")
    assert settings is not None and reason == "available"
    unresolved = tmp_path / "ocr.yaml"
    unresolved.write_text(
        (PROJECT_ROOT / "configs" / "ocr.yaml").read_text().replace("language: eng", "language: null")
    )
    settings, reason = ocr_status(unresolved)
    assert settings is None and "unresolved" in reason


def test_streamlit_app_renders_without_upload() -> None:
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(PROJECT_ROOT / "app" / "streamlit_app.py"), default_timeout=30)
    app.run()
    assert not app.exception
    assert app.title[0].value == "Document Restoration Lab"
