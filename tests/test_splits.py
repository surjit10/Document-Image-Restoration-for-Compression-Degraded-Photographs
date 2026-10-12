import pytest

from src.dataset.splits import (
    DEVELOPMENT,
    FINAL_TEST,
    SplitConfig,
    SplitError,
    SplitRecord,
    assign_splits,
    find_split_leakage,
)


def _records() -> list[SplitRecord]:
    records = [
        SplitRecord(f"PRINT_{index:02d}", f"PRINT_GROUP_{index:02d}", "clean_laser_print")
        for index in range(10)
    ]
    records += [
        SplitRecord(f"FORM_{index:02d}", "FORM_TEMPLATE", "ruled_tabular_form")
        for index in range(3)
    ]
    records += [
        SplitRecord(f"FORM_SOLO_{index:02d}", f"FORM_SOLO_{index:02d}", "ruled_tabular_form")
        for index in range(3)
    ]
    return records


CONFIG = SplitConfig(
    seed=7, development_counts={"clean_laser_print": 3, "ruled_tabular_form": 2}
)


def test_split_is_deterministic_and_meets_reachable_targets() -> None:
    first = assign_splits(_records(), CONFIG)
    second = assign_splits(_records(), CONFIG)
    assert first.assignments == second.assignments
    assert first.counts["clean_laser_print"] == {DEVELOPMENT: 3, FINAL_TEST: 7}
    assert set(first.assignments) == {record.document_id for record in _records()}


def test_source_groups_are_never_divided() -> None:
    records = _records()
    for seed in range(20):
        result = assign_splits(
            records,
            SplitConfig(seed, {"clean_laser_print": 3, "ruled_tabular_form": 2}),
        )
        assert find_split_leakage(records, result.assignments) == []
        template_splits = {
            result.assignments[f"FORM_{index:02d}"] for index in range(3)
        }
        assert len(template_splits) == 1


def test_unreachable_target_is_reported_not_forced() -> None:
    records = [SplitRecord(f"D{index}", "ONE_GROUP", "handwriting") for index in range(3)]
    result = assign_splits(records, SplitConfig(0, {"handwriting": 2}))
    assert result.counts["handwriting"] == {DEVELOPMENT: 0, FINAL_TEST: 3}
    assert any("assigned 0" in note for note in result.notes)


def test_every_present_category_needs_an_explicit_target() -> None:
    with pytest.raises(SplitError, match="ruled_tabular_form"):
        assign_splits(_records(), SplitConfig(0, {"clean_laser_print": 3}))


def test_invalid_configuration_and_records_are_rejected() -> None:
    with pytest.raises(SplitError, match="unknown categories"):
        SplitConfig(0, {"invented": 1})
    with pytest.raises(SplitError, match="seed"):
        SplitConfig(-1, {})
    with pytest.raises(SplitError, match="duplicate"):
        assign_splits(
            [SplitRecord("A", "G1", "handwriting"), SplitRecord("A", "G2", "handwriting")],
            SplitConfig(0, {"handwriting": 1}),
        )


def test_leakage_detection_ignores_blank_splits() -> None:
    records = [
        SplitRecord("A", "G", "handwriting"),
        SplitRecord("B", "G", "handwriting"),
        SplitRecord("C", "H", "handwriting"),
    ]
    assert find_split_leakage(records, {"A": DEVELOPMENT, "B": FINAL_TEST}) == ["G"]
    assert find_split_leakage(records, {"A": DEVELOPMENT, "B": ""}) == []
