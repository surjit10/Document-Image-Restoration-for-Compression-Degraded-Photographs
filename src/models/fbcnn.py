"""FBCNN adapter for learned JPEG-artifact repair (Stage 3)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from time import perf_counter
from types import ModuleType
from typing import Any

import numpy as np

from src.core.contracts import StageMethod, StageResult, StageStatus
from src.core.validation import validate_image_array
from src.models.checkpoints import ModelLoadError, verify_sha256
from src.models.learned_config import FBCNNSettings


def tile_starts(length: int, tile_size: int, overlap: int) -> list[int]:
    """Return deterministic starts that cover an axis, including its far edge."""

    if length <= tile_size:
        return [0]
    step = tile_size - overlap
    starts = list(range(0, length - tile_size + 1, step))
    final = length - tile_size
    if starts[-1] != final:
        starts.append(final)
    return starts


def _blend_axis(length: int, overlap: int, *, fade_start: bool, fade_end: bool) -> np.ndarray:
    weight = np.ones(length, dtype=np.float32)
    ramp_length = min(overlap, length)
    if ramp_length:
        ramp = np.linspace(1.0 / (ramp_length + 1), 1.0, ramp_length, dtype=np.float32)
        if fade_start:
            weight[:ramp_length] = ramp
        if fade_end:
            weight[-ramp_length:] = ramp[::-1]
    return weight


def _load_source(source_file: Path) -> ModuleType:
    if not source_file.is_file():
        raise ModelLoadError(f"FBCNN source file does not exist: {source_file}")
    spec = importlib.util.spec_from_file_location("_official_fbcnn_network", source_file)
    if spec is None or spec.loader is None:
        raise ModelLoadError(f"could not import FBCNN source file: {source_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FBCNNAdapter:
    """Load the official color checkpoint and preserve RGB size and dtype."""

    def __init__(self, settings: FBCNNSettings) -> None:
        verify_sha256(settings.checkpoint_path, settings.checkpoint_sha256)
        try:
            import torch
        except ImportError as exc:
            raise ModelLoadError("PyTorch is required for FBCNN inference") from exc

        module = _load_source(settings.source_file)
        model_type = getattr(module, "FBCNN", None)
        if model_type is None:
            raise ModelLoadError(f"FBCNN class is missing from {settings.source_file}")
        model = model_type(
            in_nc=3, out_nc=3, nc=[64, 128, 256, 512], nb=4, act_mode="R"
        )
        state = torch.load(
            settings.checkpoint_path, map_location=settings.device, weights_only=True
        )
        model.load_state_dict(state, strict=True)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        self._torch = torch
        self._model = model.to(torch.device(settings.device))
        self.settings = settings
        identity_payload = {
            "model": "FBCNN-color",
            "checkpoint_sha256": settings.checkpoint_sha256,
            "source_commit": settings.source_commit,
            "device": settings.device,
            "tile_size": settings.tile_size,
            "tile_overlap": settings.tile_overlap,
        }
        self.identity = json.dumps(identity_payload, sort_keys=True, separators=(",", ":"))

    def _infer_tile(self, tile: np.ndarray) -> tuple[np.ndarray, float]:
        torch = self._torch
        tensor = torch.from_numpy(
            np.ascontiguousarray(tile.transpose(2, 0, 1)).astype(np.float32) / 255.0
        ).unsqueeze(0).to(torch.device(self.settings.device))
        with torch.inference_mode():
            restored, encoded_quality = self._model(tensor)
        output = restored.detach().float().cpu().numpy()[0].transpose(1, 2, 0)
        output = np.clip(output, 0.0, 1.0)
        predicted_quality = float((1.0 - encoded_quality.detach().cpu().item()) * 100.0)
        return output, predicted_quality

    def __call__(self, image: np.ndarray) -> StageResult:
        validate_image_array(image, allow_grayscale=False)
        started = perf_counter()
        height, width = image.shape[:2]
        size = self.settings.tile_size
        overlap = self.settings.tile_overlap
        y_starts = tile_starts(height, size, overlap)
        x_starts = tile_starts(width, size, overlap)
        accumulated = np.zeros((height, width, 3), dtype=np.float32)
        weights = np.zeros((height, width, 1), dtype=np.float32)
        qualities: list[float] = []

        for y in y_starts:
            for x in x_starts:
                tile = image[y:min(y + size, height), x:min(x + size, width)]
                restored, quality = self._infer_tile(tile)
                tile_height, tile_width = tile.shape[:2]
                wy = _blend_axis(
                    tile_height, overlap, fade_start=y > 0,
                    fade_end=y + tile_height < height,
                )
                wx = _blend_axis(
                    tile_width, overlap, fade_start=x > 0,
                    fade_end=x + tile_width < width,
                )
                weight = (wy[:, None] * wx[None, :])[:, :, None]
                accumulated[y:y + tile_height, x:x + tile_width] += restored * weight
                weights[y:y + tile_height, x:x + tile_width] += weight
                qualities.append(quality)

        restored_uint8 = np.rint(np.clip(accumulated / weights, 0.0, 1.0) * 255.0).astype(np.uint8)
        runtime_ms = (perf_counter() - started) * 1000.0
        return StageResult(
            image=restored_uint8,
            status=StageStatus.SUCCESS,
            method=StageMethod.LEARNED,
            parameters={
                "model": "FBCNN-color",
                "device": self.settings.device,
                "tile_size": size,
                "tile_overlap": overlap,
                "quality_control": "model_predicted",
            },
            runtime_ms=runtime_ms,
            diagnostics={
                "checkpoint_sha256": self.settings.checkpoint_sha256,
                "source_commit": self.settings.source_commit,
                "tile_count": len(qualities),
                "predicted_jpeg_quality_mean": float(np.mean(qualities)),
                "predicted_jpeg_quality_min": float(np.min(qualities)),
                "predicted_jpeg_quality_max": float(np.max(qualities)),
            },
        )
