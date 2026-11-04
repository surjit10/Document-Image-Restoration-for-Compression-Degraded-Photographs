from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from src.dataset.channel_simulator import (
    PRESETS,
    WHATSAPP_2026_TABLE,
    ChannelConfig,
    ChannelError,
    ChromaSubsampling,
    transmit_bytes,
)


def _page(height: int, width: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    image = np.full((height, width, 3), 235, dtype=np.uint8)
    for row in range(40, height - 40, 30):
        image[row : row + 6, 30 : width - 30] = rng.integers(0, 60, size=(6, width - 60, 1))
    return image


def _decode(data: bytes) -> Image.Image:
    image = Image.open(BytesIO(data))
    image.load()
    return image


def test_whatsapp_preset_halves_or_caps_like_the_measured_channel() -> None:
    config = PRESETS["whatsapp_2026"]
    halved = _decode(transmit_bytes(_page(2900, 2000), config))
    assert halved.size == (1000, 1450)
    capped = _decode(transmit_bytes(_page(2500, 1990), config))
    assert max(capped.size) == 1600
    small = _decode(transmit_bytes(_page(900, 700), config))
    assert small.size == (700, 900)


def test_whatsapp_preset_reproduces_measured_tables_and_strips_metadata() -> None:
    received = _decode(transmit_bytes(_page(2900, 2000), PRESETS["whatsapp_2026"]))
    assert list(received.quantization[0]) == list(WHATSAPP_2026_TABLE)
    assert list(received.quantization[1]) == list(WHATSAPP_2026_TABLE)
    assert len(received.getexif()) == 0
    assert received.info.get("progressive")


def test_harsher_presets_produce_smaller_files() -> None:
    page = _page(2400, 1800)
    sizes = [len(transmit_bytes(page, PRESETS[name])) for name in ("moderate", "harsh", "severe")]
    assert sizes[0] > sizes[1] > sizes[2]


def test_generations_compound_loss_only_when_requested() -> None:
    page = _page(1200, 900)
    single = ChannelConfig("q", 1600, 40, None, ChromaSubsampling.QUARTER)
    triple = ChannelConfig("q3", 1600, 40, None, ChromaSubsampling.QUARTER, generations=3)
    once = np.asarray(_decode(transmit_bytes(page, single)).convert("RGB"), dtype=np.int16)
    thrice = np.asarray(_decode(transmit_bytes(page, triple)).convert("RGB"), dtype=np.int16)
    assert once.shape == thrice.shape
    assert not np.array_equal(once, thrice)


def test_invalid_channel_configuration_fails_clearly() -> None:
    with pytest.raises(ChannelError, match="exactly one"):
        ChannelConfig("x", 1600, 70, WHATSAPP_2026_TABLE, ChromaSubsampling.QUARTER)
    with pytest.raises(ChannelError, match="exactly one"):
        ChannelConfig("x", 1600, None, None, ChromaSubsampling.QUARTER)
    with pytest.raises(ChannelError, match="64 entries"):
        ChannelConfig("x", 1600, None, (8,) * 10, ChromaSubsampling.QUARTER)
    with pytest.raises(ChannelError, match="between 1 and 95"):
        ChannelConfig("x", 1600, 0, None, ChromaSubsampling.QUARTER)
    with pytest.raises(ChannelError, match="halving_min_long_edge"):
        ChannelConfig("x", 1600, 70, None, ChromaSubsampling.QUARTER, halving_min_long_edge=2000)
