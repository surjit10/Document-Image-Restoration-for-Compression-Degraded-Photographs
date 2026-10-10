"""Explicit text normalization for reproducible OCR comparison."""

from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata


@dataclass(frozen=True, slots=True)
class TextNormalizationPolicy:
    """Every normalization choice must be supplied by the experiment config."""

    unicode_form: str
    preserve_case: bool
    collapse_whitespace: bool
    strip_outer_whitespace: bool

    def __post_init__(self) -> None:
        if self.unicode_form not in {"NFC", "NFD", "NFKC", "NFKD"}:
            raise ValueError(f"unsupported Unicode normalization form: {self.unicode_form}")


def normalize_text(text: str, policy: TextNormalizationPolicy) -> str:
    """Normalize OCR or reference text using an explicit policy."""

    if not isinstance(text, str):
        raise TypeError("text must be a string")
    normalized = unicodedata.normalize(policy.unicode_form, text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    if not policy.preserve_case:
        normalized = normalized.casefold()
    if policy.collapse_whitespace:
        normalized = re.sub(r"\s+", " ", normalized)
    if policy.strip_outer_whitespace:
        normalized = normalized.strip()
    return normalized

