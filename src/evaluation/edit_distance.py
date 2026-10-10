"""Dependency-free Levenshtein edit distance."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar


Item = TypeVar("Item")


def levenshtein_distance(reference: Sequence[Item], hypothesis: Sequence[Item]) -> int:
    """Return insertion, deletion, and substitution distance.

    Memory usage is linear in the length of the shorter sequence.
    """

    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference
    previous = list(range(len(hypothesis) + 1))
    for row, reference_item in enumerate(reference, start=1):
        current = [row]
        for column, hypothesis_item in enumerate(hypothesis, start=1):
            insertion = current[column - 1] + 1
            deletion = previous[column] + 1
            substitution = previous[column - 1] + (reference_item != hypothesis_item)
            current.append(min(insertion, deletion, substitution))
        previous = current
    return previous[-1]

