from pathlib import Path

import pytest

from src.core.config import ConfigError
from src.models.checkpoints import ModelLoadError, verify_sha256
from src.models.degan import padded_size
from src.models.fbcnn import tile_starts
from src.models.learned_config import load_learned_model_settings


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_model_configuration_is_explicit_and_loadable() -> None:
    settings = load_learned_model_settings(
        PROJECT_ROOT / "configs" / "models.yaml", base_dir=PROJECT_ROOT
    )
    assert settings.fbcnn.tile_size == 512
    assert settings.fbcnn.tile_overlap == 32
    assert settings.degan.tile_size == 256
    assert settings.degan.threshold == 0.95
    assert settings.degan.biggest_layer == 1024


def test_fbcnn_tile_starts_cover_far_edge_without_duplicate() -> None:
    assert tile_starts(400, 512, 32) == [0]
    starts = tile_starts(1200, 512, 32)
    assert starts == [0, 480, 688]
    assert starts[-1] + 512 == 1200


def test_degan_padding_matches_official_extra_tile_rule() -> None:
    assert padded_size(1) == 256
    assert padded_size(255) == 256
    assert padded_size(256) == 512
    assert padded_size(257) == 512


def test_checkpoint_hash_mismatch_is_rejected(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.bin"
    checkpoint.write_bytes(b"not a model")
    with pytest.raises(ModelLoadError, match="SHA-256 mismatch"):
        verify_sha256(checkpoint, "0" * 64)


def test_invalid_model_inference_settings_fail_without_defaults(tmp_path: Path) -> None:
    config = tmp_path / "models.yaml"
    config.write_text(
        """schema_version: 1
purpose: test
stage3:
  checkpoint_path: a
  checkpoint_sha256: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
  source_file: b
  source_commit: c
  inference:
    device: cpu
    tile_size: 510
    tile_overlap: 32
stage4:
  checkpoint_path: d
  checkpoint_sha256: bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb
  source_commit: e
  inference:
    device: cpu
    tile_size: 256
    padding_value: 1.0
    threshold: 0.95
    biggest_layer: 1024
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="multiple of 8"):
        load_learned_model_settings(config, base_dir=tmp_path)
