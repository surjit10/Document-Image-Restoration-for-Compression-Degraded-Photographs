from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.core.image_io import load_rgb_image
from src.dataset.jpeg_parser import extract_image_metadata
from src.pipeline.c0_configuration import load_c0_config
from src.pipeline.classical import PipelineRunError, run_c0, run_report, save_c0_run
from src.stages.artifact_classical import EvidenceMode
from src.core.contracts import StageStatus


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_IMAGE = PROJECT_ROOT / "data" / "fixtures" / "sample_01" / "transmitted.jpg"
SMOKE_CONFIG = PROJECT_ROOT / "configs" / "smoke_test_c0.yaml"


def test_c0_runs_all_classical_stages_on_tracked_fixture() -> None:
    image = load_rgb_image(SAMPLE_IMAGE)
    metadata = extract_image_metadata(SAMPLE_IMAGE)
    config = load_c0_config(SMOKE_CONFIG)
    result = run_c0("SAMPLE_01", image, metadata, config)

    assert result.succeeded
    assert result.failure_reason is None
    assert list(result.stages) == [
        "geometry",
        "illumination",
        "artifact_repair",
        "binarization",
    ]
    assert all(stage.image is not None for stage in result.stages.values())
    assert result.artifact_evidence is not None
    assert result.artifact_evidence.mode == EvidenceMode.QUANTIZATION_AWARE
    assert result.final_image is not None
    assert result.final_image.ndim == 2
    assert set(np.unique(result.final_image)).issubset({0, 255})


def test_c0_stops_before_geometry_when_metadata_dimensions_do_not_match() -> None:
    image = load_rgb_image(SAMPLE_IMAGE)
    metadata = extract_image_metadata(SAMPLE_IMAGE)
    bad_metadata = replace(metadata, width=metadata.width + 1)
    result = run_c0(
        "BAD_DIMENSIONS", image, bad_metadata, load_c0_config(SMOKE_CONFIG)
    )
    assert not result.succeeded
    assert result.stages == {}
    assert result.stopped_after is None
    assert "do not match" in (result.failure_reason or "")


def test_c0_stops_after_failed_geometry_without_calling_later_stages() -> None:
    blank = np.full((120, 160, 3), 255, dtype=np.uint8)
    result = run_c0("BLANK", blank, None, load_c0_config(SMOKE_CONFIG))
    assert not result.succeeded
    assert result.stopped_after == "geometry"
    assert list(result.stages) == ["geometry"]
    assert result.stages["geometry"].status == StageStatus.FAILED
    assert result.final_image is None


def test_c0_declares_metadata_free_artifact_fallback() -> None:
    image = load_rgb_image(SAMPLE_IMAGE)
    result = run_c0("NO_METADATA", image, None, load_c0_config(SMOKE_CONFIG))
    assert result.succeeded
    assert result.artifact_evidence is not None
    assert result.artifact_evidence.mode == EvidenceMode.METADATA_FREE_FALLBACK
    assert result.stages["artifact_repair"].status == StageStatus.FALLBACK
    assert result.stages["binarization"].status == StageStatus.SUCCESS


def test_save_c0_run_writes_trace_and_refuses_implicit_overwrite(
    tmp_path: Path,
) -> None:
    image = load_rgb_image(SAMPLE_IMAGE)
    config = load_c0_config(SMOKE_CONFIG)
    result = run_c0("SAVED", image, extract_image_metadata(SAMPLE_IMAGE), config)
    report_path, config_path = save_c0_run(result, config, tmp_path)

    assert report_path.is_file()
    assert config_path.is_file()
    for filename in (
        "00_input.png",
        "01_geometry.png",
        "02_illumination.png",
        "03_artifact_repair.png",
        "04_binarization.png",
    ):
        assert (tmp_path / filename).is_file()
    report = run_report(result, config)
    assert report["configuration"] == "C0"
    assert report["succeeded"] is True
    assert report["stage_order"][-1] == "binarization"

    with pytest.raises(PipelineRunError, match="overwrite=True"):
        save_c0_run(result, config, tmp_path)


def test_c0_accepts_exif_rotated_input(tmp_path: Path) -> None:
    from PIL import Image

    rotated_path = tmp_path / "rotated.jpg"
    with Image.open(SAMPLE_IMAGE) as image:
        exif = Image.Exif()
        exif[0x0112] = 6
        image.transpose(Image.Transpose.ROTATE_90).save(
            rotated_path, format="JPEG", quality=35, exif=exif
        )
    image = load_rgb_image(rotated_path)
    metadata = extract_image_metadata(rotated_path)
    assert image.shape[:2] == (metadata.width, metadata.height)

    result = run_c0("ROTATED", image, metadata, load_c0_config(SMOKE_CONFIG))
    assert result.succeeded, result.failure_reason
    assert result.artifact_evidence is not None
    assert result.artifact_evidence.mode == EvidenceMode.QUANTIZATION_AWARE
