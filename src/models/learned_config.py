"""Strict configuration and construction of the learned stage adapters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.core.config import ConfigError, load_yaml_config
from src.pipeline.runner import LearnedStages


SUPPORTED_DEVICES = ("cpu", "cuda")


def _section(mapping: dict[str, Any], key: str, path: str) -> dict[str, Any]:
    value = mapping.get(key)
    if not isinstance(value, dict):
        raise ConfigError(f"configuration section must be a mapping: {path}.{key}")
    return value


def _value(mapping: dict[str, Any], key: str, path: str) -> Any:
    if key not in mapping or mapping[key] is None:
        raise ConfigError(f"required configuration value is missing: {path}.{key}")
    return mapping[key]


def _path(value: Any, base_dir: Path, path: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"configuration value must be a non-empty path: {path}")
    candidate = Path(value)
    return candidate if candidate.is_absolute() else base_dir / candidate


def _sha256(value: Any, path: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ConfigError(f"configuration value must be a SHA-256 digest: {path}")
    try:
        int(value, 16)
    except ValueError as exc:
        raise ConfigError(f"configuration value must be a SHA-256 digest: {path}") from exc
    return value.lower()


@dataclass(frozen=True, slots=True)
class FBCNNSettings:
    checkpoint_path: Path
    checkpoint_sha256: str
    source_file: Path
    source_commit: str
    device: str
    tile_size: int
    tile_overlap: int

    def __post_init__(self) -> None:
        if self.device not in SUPPORTED_DEVICES:
            raise ConfigError(
                "stage3.inference.device must be 'cpu' (decided, reproducible target) "
                "or 'cuda' (GPU execution, configs/models_gpu.yaml)"
            )
        if self.tile_size < 8 or self.tile_size % 8:
            raise ConfigError("stage3.inference.tile_size must be a positive multiple of 8")
        if self.tile_overlap < 0 or self.tile_overlap * 2 >= self.tile_size:
            raise ConfigError("stage3.inference.tile_overlap must be non-negative and less than half the tile size")


@dataclass(frozen=True, slots=True)
class DeganSettings:
    checkpoint_path: Path
    checkpoint_sha256: str
    source_commit: str
    device: str
    tile_size: int
    padding_value: float
    threshold: float
    biggest_layer: int

    def __post_init__(self) -> None:
        if self.device not in SUPPORTED_DEVICES:
            raise ConfigError(
                "stage4.inference.device must be 'cpu' (decided, reproducible target) "
                "or 'cuda' (GPU execution, configs/models_gpu.yaml)"
            )
        if self.tile_size != 256:
            raise ConfigError("stage4.inference.tile_size must be 256 to match official DE-GAN inference")
        if self.padding_value != 1.0:
            raise ConfigError("stage4.inference.padding_value must be 1.0 to match official DE-GAN inference")
        if not 0.0 < self.threshold < 1.0:
            raise ConfigError("stage4.inference.threshold must be between 0 and 1")
        if self.biggest_layer != 1024:
            raise ConfigError("stage4.inference.biggest_layer must be 1024 for the binarization checkpoint")


@dataclass(frozen=True, slots=True)
class LearnedModelSettings:
    purpose: str
    fbcnn: FBCNNSettings
    degan: DeganSettings


def load_learned_model_settings(
    path: str | Path, *, base_dir: str | Path = "."
) -> LearnedModelSettings:
    """Load all model identities and operative inference parameters explicitly."""

    root = load_yaml_config(path)
    purpose = _value(root, "purpose", "root")
    if not isinstance(purpose, str) or not purpose.strip():
        raise ConfigError("root.purpose must be a non-empty string")
    stage3 = _section(root, "stage3", "root")
    stage4 = _section(root, "stage4", "root")
    inference3 = _section(stage3, "inference", "stage3")
    inference4 = _section(stage4, "inference", "stage4")
    project_root = Path(base_dir)

    return LearnedModelSettings(
        purpose=purpose,
        fbcnn=FBCNNSettings(
            checkpoint_path=_path(
                _value(stage3, "checkpoint_path", "stage3"), project_root,
                "stage3.checkpoint_path",
            ),
            checkpoint_sha256=_sha256(
                _value(stage3, "checkpoint_sha256", "stage3"),
                "stage3.checkpoint_sha256",
            ),
            source_file=_path(
                _value(stage3, "source_file", "stage3"), project_root,
                "stage3.source_file",
            ),
            source_commit=str(_value(stage3, "source_commit", "stage3")),
            device=str(_value(inference3, "device", "stage3.inference")),
            tile_size=int(_value(inference3, "tile_size", "stage3.inference")),
            tile_overlap=int(_value(inference3, "tile_overlap", "stage3.inference")),
        ),
        degan=DeganSettings(
            checkpoint_path=_path(
                _value(stage4, "checkpoint_path", "stage4"), project_root,
                "stage4.checkpoint_path",
            ),
            checkpoint_sha256=_sha256(
                _value(stage4, "checkpoint_sha256", "stage4"),
                "stage4.checkpoint_sha256",
            ),
            source_commit=str(_value(stage4, "source_commit", "stage4")),
            device=str(_value(inference4, "device", "stage4.inference")),
            tile_size=int(_value(inference4, "tile_size", "stage4.inference")),
            padding_value=float(_value(inference4, "padding_value", "stage4.inference")),
            threshold=float(_value(inference4, "threshold", "stage4.inference")),
            biggest_layer=int(_value(inference4, "biggest_layer", "stage4.inference")),
        ),
    )


def load_learned_stages(
    path: str | Path,
    *,
    base_dir: str | Path = ".",
    artifact_repair: bool = True,
    binarization: bool = True,
) -> LearnedStages:
    """Construct only the learned adapters required by the requested variants."""

    settings = load_learned_model_settings(path, base_dir=base_dir)
    repair_adapter = None
    binarization_adapter = None
    if artifact_repair:
        from src.models.fbcnn import FBCNNAdapter

        repair_adapter = FBCNNAdapter(settings.fbcnn)
    if binarization:
        from src.models.degan import DeganBinarizationAdapter

        binarization_adapter = DeganBinarizationAdapter(settings.degan)
    return LearnedStages(repair_adapter, binarization_adapter)
