"""Simulated messaging-platform transmission channels.

Real platforms change their processing over time, so a simulated channel lets
the degradation be set explicitly and reproduced exactly. Each pass mirrors
image-mode sharing: downscale the long edge, re-encode as JPEG with a given
quantization (quality or explicit tables) and chroma subsampling, and drop
all metadata. Several passes model an image being forwarded repeatedly.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from src.core.image_io import load_rgb_image
from src.core.validation import validate_image_array


class ChannelError(ValueError):
    """Raised when a simulated channel is misconfigured."""


class ChromaSubsampling(StrEnum):
    FULL = "4:4:4"
    HALF_HORIZONTAL = "4:2:2"
    QUARTER = "4:2:0"


_PILLOW_SUBSAMPLING = {
    ChromaSubsampling.FULL: 0,
    ChromaSubsampling.HALF_HORIZONTAL: 1,
    ChromaSubsampling.QUARTER: 2,
}

# Quantization table found in all 24 WhatsApp image-mode files received on
# 2026-10-26 (identical for luminance and chrominance; Pillow table order).
WHATSAPP_2026_TABLE = (
    6, 6, 6, 7, 10, 15, 22, 34, 6, 7, 8, 11, 14, 16, 21, 30,
    6, 8, 10, 12, 17, 25, 36, 54, 7, 11, 12, 16, 21, 30, 42, 62,
    10, 14, 17, 21, 28, 38, 52, 76, 15, 16, 25, 30, 38, 50, 68, 95,
    22, 21, 36, 42, 52, 68, 90, 124, 34, 30, 54, 62, 76, 95, 124, 167,
)


@dataclass(frozen=True, slots=True)
class ChannelConfig:
    """One transmission pass, repeated ``generations`` times.

    Exactly one of ``jpeg_quality`` (standard IJG tables) or
    ``quantization_table`` (an explicit 64-entry table) must be set.
    """

    name: str
    max_long_edge: int
    jpeg_quality: int | None
    quantization_table: tuple[int, ...] | None
    chroma_subsampling: ChromaSubsampling
    generations: int = 1
    # WhatsApp halves the image exactly when the halved long edge falls in
    # [halving_min_long_edge, max_long_edge]; otherwise it scales to max_long_edge.
    halving_min_long_edge: int | None = None
    # Progressive encoding changes only file size, not the decoded pixels.
    progressive: bool = False

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ChannelError("channel name must not be empty")
        if self.max_long_edge < 64:
            raise ChannelError("max_long_edge must be at least 64 pixels")
        if (self.jpeg_quality is None) == (self.quantization_table is None):
            raise ChannelError("set exactly one of jpeg_quality or quantization_table")
        if self.jpeg_quality is not None and not 1 <= self.jpeg_quality <= 95:
            raise ChannelError("jpeg_quality must be between 1 and 95")
        if self.quantization_table is not None:
            if len(self.quantization_table) != 64:
                raise ChannelError("quantization_table must have 64 entries")
            if not all(1 <= value <= 255 for value in self.quantization_table):
                raise ChannelError("quantization_table entries must be between 1 and 255")
        if not 1 <= self.generations <= 10:
            raise ChannelError("generations must be between 1 and 10")
        if self.halving_min_long_edge is not None and not (
            0 < self.halving_min_long_edge <= self.max_long_edge
        ):
            raise ChannelError("halving_min_long_edge must be in (0, max_long_edge]")


PRESETS: dict[str, ChannelConfig] = {
    # Replicates the measured 2026 WhatsApp channel (long edge, tables, 4:2:0).
    "whatsapp_2026": ChannelConfig(
        "whatsapp_2026", 1600, None, WHATSAPP_2026_TABLE, ChromaSubsampling.QUARTER,
        halving_min_long_edge=1280, progressive=True,
    ),
    # Typical lower-bandwidth image sharing: smaller and more compressed.
    "moderate": ChannelConfig("moderate", 1280, 60, None, ChromaSubsampling.QUARTER),
    # Heavy compression, as on slow connections or older apps.
    "harsh": ChannelConfig("harsh", 1024, 35, None, ChromaSubsampling.QUARTER),
    # Very low quality: strong blocking and ringing on text.
    "severe": ChannelConfig("severe", 800, 20, None, ChromaSubsampling.QUARTER),
    # The measured WhatsApp channel applied three times (forwarded twice).
    "whatsapp_forwarded_3x": ChannelConfig(
        "whatsapp_forwarded_3x", 1600, None, WHATSAPP_2026_TABLE,
        ChromaSubsampling.QUARTER, generations=3, halving_min_long_edge=1280,
        progressive=True,
    ),
}


def _encode(image: Image.Image, config: ChannelConfig) -> bytes:
    """Downscale if needed and JPEG-encode once; metadata is not written."""

    width, height = image.size
    long_edge = max(width, height)
    scale = config.max_long_edge / long_edge
    if (
        config.halving_min_long_edge is not None
        and config.halving_min_long_edge <= long_edge / 2 <= config.max_long_edge
    ):
        scale = 0.5
    if scale < 1.0:
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        image = image.resize(size, Image.Resampling.LANCZOS)
    options: dict = {
        "format": "JPEG",
        "subsampling": _PILLOW_SUBSAMPLING[config.chroma_subsampling],
        "progressive": config.progressive,
        "optimize": config.progressive,
    }
    if config.quantization_table is not None:
        table = list(config.quantization_table)
        options["qtables"] = [table, table]
    else:
        options["quality"] = config.jpeg_quality
    buffer = BytesIO()
    image.save(buffer, **options)
    return buffer.getvalue()


def transmit_bytes(image: np.ndarray, config: ChannelConfig) -> bytes:
    """Send an upright RGB array through the channel; return the received JPEG file.

    Each generation decodes the previous file and encodes it again, so loss
    compounds exactly as when a received image is forwarded.
    """

    validate_image_array(image, allow_grayscale=False)
    current = Image.fromarray(image, mode="RGB")
    encoded = b""
    for _ in range(config.generations):
        encoded = _encode(current, config)
        current = Image.open(BytesIO(encoded)).convert("RGB")
    return encoded


def transmit_file(source: str | Path, destination: str | Path, config: ChannelConfig) -> None:
    """Read an original photograph, transmit it, and write the received JPEG."""

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(transmit_bytes(load_rgb_image(source), config))
