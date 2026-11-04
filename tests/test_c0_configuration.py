from pathlib import Path

import pytest
import yaml

from src.core.config import ConfigError
from src.pipeline.c0_configuration import load_c0_config
from src.stages.binarization import BinarizationMethod
from src.stages.illumination import KernelSelectionMode


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SMOKE_CONFIG = PROJECT_ROOT / "configs" / "smoke_test_c0.yaml"


def test_loads_every_explicit_smoke_configuration_section() -> None:
    config = load_c0_config(SMOKE_CONFIG)
    assert config.purpose == "smoke_test_only_not_for_research_results"
    assert config.illumination.kernel_selection_mode == KernelSelectionMode.TEXT_SCALE
    assert config.artifact_evidence.jpeg_block_size == 8
    assert config.binarization.method == BinarizationMethod.SAUVOLA
    assert config.binarization.cleanup.enabled is False


def test_missing_runner_section_fails_without_defaults(tmp_path: Path) -> None:
    content = yaml.safe_load(SMOKE_CONFIG.read_text(encoding="utf-8"))
    del content["artifact_filter"]
    path = tmp_path / "missing.yaml"
    path.write_text(yaml.safe_dump(content), encoding="utf-8")
    with pytest.raises(ConfigError, match="artifact_filter"):
        load_c0_config(path)


def test_invalid_enum_value_fails_clearly(tmp_path: Path) -> None:
    content = yaml.safe_load(SMOKE_CONFIG.read_text(encoding="utf-8"))
    content["binarization"]["method"] = "unknown"
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(content), encoding="utf-8")
    with pytest.raises(ConfigError, match="binarization.method"):
        load_c0_config(path)


def test_smooth_rendering_section_is_optional_and_loaded_when_present() -> None:
    assert not load_c0_config(SMOKE_CONFIG).binarization.smooth_rendering.enabled
    frozen = load_c0_config(PROJECT_ROOT / "configs" / "c0.yaml").binarization.smooth_rendering
    assert frozen.enabled and frozen.upscale_factor == 2


def test_enabled_smooth_rendering_requires_every_value(tmp_path: Path) -> None:
    data = yaml.safe_load(SMOKE_CONFIG.read_text())
    data["binarization"]["smooth_rendering"] = {"enabled": True, "upscale_factor": 2}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ConfigError, match="smooth_rendering.edge_contrast"):
        load_c0_config(path)
