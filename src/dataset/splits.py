"""Document-level stratified splits that never divide a source group."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from src.dataset.manifest import ALLOWED_CATEGORIES


DEVELOPMENT = "development"
FINAL_TEST = "final_test"


class SplitError(ValueError):
    """Raised when split configuration or input records are invalid."""


@dataclass(frozen=True, slots=True)
class SplitRecord:
    document_id: str
    source_group_id: str
    category: str


@dataclass(frozen=True, slots=True)
class SplitConfig:
    """Seed and per-category development targets must both be explicit."""

    seed: int
    development_counts: dict[str, int]

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise SplitError("seed must be a non-negative integer")
        unknown = set(self.development_counts) - ALLOWED_CATEGORIES
        if unknown:
            raise SplitError("unknown categories: " + ", ".join(sorted(unknown)))
        for category, count in self.development_counts.items():
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise SplitError(f"development count for {category} must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class SplitAssignment:
    assignments: dict[str, str]
    counts: dict[str, dict[str, int]]
    notes: tuple[str, ...] = field(default_factory=tuple)


def _validate_records(records: list[SplitRecord]) -> None:
    seen: set[str] = set()
    for record in records:
        if not record.document_id.strip():
            raise SplitError("document_id must not be empty")
        if not record.source_group_id.strip():
            raise SplitError(f"{record.document_id}: source_group_id must not be empty")
        if record.category not in ALLOWED_CATEGORIES:
            raise SplitError(f"{record.document_id}: unknown category {record.category!r}")
        if record.document_id in seen:
            raise SplitError(f"duplicate document_id: {record.document_id}")
        seen.add(record.document_id)


def _group_category(members: list[SplitRecord]) -> tuple[str, bool]:
    """Return the majority category, breaking ties by name, and whether it was mixed."""

    counts = Counter(member.category for member in members)
    best = max(sorted(counts), key=lambda category: counts[category])
    return best, len(counts) > 1


def assign_splits(records: list[SplitRecord], config: SplitConfig) -> SplitAssignment:
    """Assign whole source groups so each category approaches its development target.

    Groups are visited in a seeded random order. A group joins development only
    while it does not push the category past its target. When grouping prevents
    the exact target, group integrity wins and the shortfall is reported.
    """

    _validate_records(records)
    groups: dict[str, list[SplitRecord]] = defaultdict(list)
    for record in records:
        groups[record.source_group_id].append(record)

    notes: list[str] = []
    groups_by_category: dict[str, list[str]] = defaultdict(list)
    for group_id in sorted(groups):
        category, mixed = _group_category(groups[group_id])
        if mixed:
            notes.append(
                f"source group {group_id} has mixed categories; stratified as {category}"
            )
        groups_by_category[category].append(group_id)

    missing_targets = sorted(set(groups_by_category) - set(config.development_counts))
    if missing_targets:
        raise SplitError(
            "development counts are required for categories present in the data: "
            + ", ".join(missing_targets)
        )

    rng = np.random.default_rng(config.seed)
    assignments: dict[str, str] = {}
    for category in sorted(groups_by_category):
        group_ids = groups_by_category[category]
        order = rng.permutation(len(group_ids))
        target = config.development_counts[category]
        selected = 0
        for index in order:
            group_id = group_ids[int(index)]
            size = len(groups[group_id])
            split = DEVELOPMENT if selected + size <= target else FINAL_TEST
            if split == DEVELOPMENT:
                selected += size
            for member in groups[group_id]:
                assignments[member.document_id] = split
        if selected != target:
            notes.append(
                f"{category}: development target {target}, assigned {selected} "
                "(group integrity or available documents prevented the exact target)"
            )

    counts: dict[str, dict[str, int]] = {}
    for record in records:
        split = assignments[record.document_id]
        category_counts = counts.setdefault(record.category, {DEVELOPMENT: 0, FINAL_TEST: 0})
        category_counts[split] += 1
    return SplitAssignment(assignments, counts, tuple(notes))


def find_split_leakage(records: list[SplitRecord], splits: dict[str, str]) -> list[str]:
    """Return source groups whose documents appear in more than one non-blank split."""

    seen: dict[str, set[str]] = defaultdict(set)
    for record in records:
        split = splits.get(record.document_id, "").strip()
        if split:
            seen[record.source_group_id].add(split)
    return sorted(group for group, values in seen.items() if len(values) > 1)
