"""DE-GAN adapter for learned document binarization (Stage 4)."""

from __future__ import annotations

import json
from time import perf_counter
from typing import Any

import numpy as np
from PIL import Image

from src.core.contracts import StageMethod, StageResult, StageStatus
from src.core.validation import validate_image_array
from src.models.checkpoints import ModelLoadError, verify_sha256
from src.models.learned_config import DeganSettings


def _tf_device(device: str) -> str:
    """Map the project device name to a TensorFlow device string."""

    return "/GPU:0" if device == "cuda" else "/CPU:0"


def padded_size(length: int, tile_size: int = 256) -> int:
    """Match the official DE-GAN padding rule, including an extra exact-size tile."""

    return ((length // tile_size) + 1) * tile_size


def build_degan_generator(tf: Any, *, biggest_layer: int) -> Any:
    """Recreate the official generator topology without its obsolete training stack."""

    layers = tf.keras.layers
    inputs = layers.Input((256, 256, 1))
    conv1 = layers.Conv2D(64, 3, activation="relu", padding="same", kernel_initializer="he_normal")(inputs)
    conv1 = layers.Conv2D(64, 3, activation="relu", padding="same", kernel_initializer="he_normal")(conv1)
    pool1 = layers.MaxPooling2D(pool_size=(2, 2))(conv1)
    conv2 = layers.Conv2D(128, 3, activation="relu", padding="same", kernel_initializer="he_normal")(pool1)
    conv2 = layers.Conv2D(128, 3, activation="relu", padding="same", kernel_initializer="he_normal")(conv2)
    pool2 = layers.MaxPooling2D(pool_size=(2, 2))(conv2)
    conv3 = layers.Conv2D(256, 3, activation="relu", padding="same", kernel_initializer="he_normal")(pool2)
    conv3 = layers.Conv2D(256, 3, activation="relu", padding="same", kernel_initializer="he_normal")(conv3)
    pool3 = layers.MaxPooling2D(pool_size=(2, 2))(conv3)
    conv4 = layers.Conv2D(biggest_layer // 2, 3, activation="relu", padding="same", kernel_initializer="he_normal")(pool3)
    conv4 = layers.Conv2D(biggest_layer // 2, 3, activation="relu", padding="same", kernel_initializer="he_normal")(conv4)
    drop4 = layers.Dropout(0.5)(conv4)
    pool4 = layers.MaxPooling2D(pool_size=(2, 2))(drop4)
    conv5 = layers.Conv2D(biggest_layer, 3, activation="relu", padding="same", kernel_initializer="he_normal")(pool4)
    conv5 = layers.Conv2D(biggest_layer, 3, activation="relu", padding="same", kernel_initializer="he_normal")(conv5)
    drop5 = layers.Dropout(0.5)(conv5)

    up6 = layers.Conv2D(512, 2, activation="relu", padding="same", kernel_initializer="he_normal")(
        layers.UpSampling2D(size=(2, 2))(drop5)
    )
    conv6 = layers.concatenate([drop4, up6])
    conv6 = layers.Conv2D(512, 3, activation="relu", padding="same", kernel_initializer="he_normal")(conv6)
    conv6 = layers.Conv2D(512, 3, activation="relu", padding="same", kernel_initializer="he_normal")(conv6)
    up7 = layers.Conv2D(256, 2, activation="relu", padding="same", kernel_initializer="he_normal")(
        layers.UpSampling2D(size=(2, 2))(conv6)
    )
    conv7 = layers.concatenate([conv3, up7])
    conv7 = layers.Conv2D(256, 3, activation="relu", padding="same", kernel_initializer="he_normal")(conv7)
    conv7 = layers.Conv2D(256, 3, activation="relu", padding="same", kernel_initializer="he_normal")(conv7)
    up8 = layers.Conv2D(128, 2, activation="relu", padding="same", kernel_initializer="he_normal")(
        layers.UpSampling2D(size=(2, 2))(conv7)
    )
    conv8 = layers.concatenate([conv2, up8])
    conv8 = layers.Conv2D(128, 3, activation="relu", padding="same", kernel_initializer="he_normal")(conv8)
    conv8 = layers.Conv2D(128, 3, activation="relu", padding="same", kernel_initializer="he_normal")(conv8)
    up9 = layers.Conv2D(64, 2, activation="relu", padding="same", kernel_initializer="he_normal")(
        layers.UpSampling2D(size=(2, 2))(conv8)
    )
    conv9 = layers.concatenate([conv1, up9])
    conv9 = layers.Conv2D(64, 3, activation="relu", padding="same", kernel_initializer="he_normal")(conv9)
    conv9 = layers.Conv2D(64, 3, activation="relu", padding="same", kernel_initializer="he_normal")(conv9)
    conv9 = layers.Conv2D(2, 3, activation="relu", padding="same", kernel_initializer="he_normal")(conv9)
    output = layers.Conv2D(1, 1, activation="sigmoid")(conv9)
    return tf.keras.Model(inputs=inputs, outputs=output)


class DeganBinarizationAdapter:
    """Load the official binarization generator and return 0/255 grayscale."""

    def __init__(self, settings: DeganSettings) -> None:
        verify_sha256(settings.checkpoint_path, settings.checkpoint_sha256)
        try:
            import tensorflow as tf
        except ImportError as exc:
            raise ModelLoadError("TensorFlow is required for DE-GAN inference") from exc
        with tf.device(_tf_device(settings.device)):
            model = build_degan_generator(tf, biggest_layer=settings.biggest_layer)
            try:
                model.load_weights(settings.checkpoint_path)
            except Exception as exc:
                raise ModelLoadError(
                    f"could not load the official DE-GAN HDF5 weights: {exc}"
                ) from exc
        self._tf = tf
        self._model = model
        self.settings = settings
        identity_payload = {
            "model": "DE-GAN-binarization",
            "checkpoint_sha256": settings.checkpoint_sha256,
            "source_commit": settings.source_commit,
            "device": settings.device,
            "tile_size": settings.tile_size,
            "padding_value": settings.padding_value,
            "threshold": settings.threshold,
            "biggest_layer": settings.biggest_layer,
        }
        self.identity = json.dumps(identity_payload, sort_keys=True, separators=(",", ":"))

    def __call__(self, image: np.ndarray) -> StageResult:
        validate_image_array(image)
        started = perf_counter()
        if image.ndim == 3:
            gray = np.asarray(Image.fromarray(image, mode="RGB").convert("L"), dtype=np.uint8)
        else:
            gray = image
        normalized = gray.astype(np.float32) / 255.0
        height, width = normalized.shape
        size = self.settings.tile_size
        padded_height = padded_size(height, size)
        padded_width = padded_size(width, size)
        padded = np.full(
            (padded_height, padded_width), self.settings.padding_value, dtype=np.float32
        )
        padded[:height, :width] = normalized
        prediction = np.empty((padded_height, padded_width), dtype=np.float32)
        tile_count = 0
        with self._tf.device(_tf_device(self.settings.device)):
            for y in range(0, padded_height, size):
                for x in range(0, padded_width, size):
                    tile = padded[y:y + size, x:x + size, None][None, ...]
                    predicted = self._model(tile, training=False).numpy()[0, :, :, 0]
                    prediction[y:y + size, x:x + size] = predicted
                    tile_count += 1
        binary = np.where(
            prediction[:height, :width] > self.settings.threshold, 255, 0
        ).astype(np.uint8)
        runtime_ms = (perf_counter() - started) * 1000.0
        return StageResult(
            image=binary,
            status=StageStatus.SUCCESS,
            method=StageMethod.LEARNED,
            parameters={
                "model": "DE-GAN-binarization",
                "device": self.settings.device,
                "tile_size": size,
                "padding_value": self.settings.padding_value,
                "threshold": self.settings.threshold,
                "tile_overlap": 0,
            },
            runtime_ms=runtime_ms,
            diagnostics={
                "checkpoint_sha256": self.settings.checkpoint_sha256,
                "source_commit": self.settings.source_commit,
                "tile_count": tile_count,
                "padded_shape": [padded_height, padded_width],
                "foreground_fraction": float(np.mean(binary == 0)),
            },
        )
