from pathlib import Path

import pytest

from src.core.config import ConfigError, load_yaml_config, require_config_value


def test_load_mapping_config(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("schema_version: 1\nsection:\n  value: 7\n", encoding="utf-8")
    config = load_yaml_config(path)
    assert require_config_value(config, "section", "value") == 7


def test_null_value_is_explicitly_unresolved(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("schema_version: 1\nchoice: null\n", encoding="utf-8")
    config = load_yaml_config(path)
    with pytest.raises(ConfigError, match="unresolved"):
        require_config_value(config, "choice")


def test_missing_config_fails() -> None:
    with pytest.raises(ConfigError, match="does not exist"):
        load_yaml_config("definitely-not-present.yaml")

