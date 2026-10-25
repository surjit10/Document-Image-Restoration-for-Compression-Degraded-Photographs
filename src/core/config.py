"""Strict YAML configuration loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when a configuration file is missing or malformed."""


def load_yaml_config(
    path: str | Path, *, supported_versions: tuple[int, ...] = (1,)
) -> dict[str, Any]:
    """Load a YAML mapping without inventing defaults for missing values."""

    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigError(f"configuration file does not exist: {config_path}")

    try:
        content = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ConfigError(f"could not read configuration {config_path}: {exc}") from exc

    if not isinstance(content, dict):
        raise ConfigError(f"configuration root must be a mapping: {config_path}")
    if content.get("schema_version") not in supported_versions:
        raise ConfigError(f"unsupported or missing schema_version in {config_path}")
    return content


def require_config_value(config: dict[str, Any], *keys: str) -> Any:
    """Return a nested setting, failing clearly when it is absent or null."""

    current: Any = config
    dotted_key = ".".join(keys)
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            raise ConfigError(f"required configuration value is missing: {dotted_key}")
        current = current[key]
    if current is None:
        raise ConfigError(f"required configuration value is unresolved: {dotted_key}")
    return current

