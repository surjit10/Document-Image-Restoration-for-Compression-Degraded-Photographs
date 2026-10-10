from src.evaluation.metrics import character_error_rate, word_error_rate


def test_character_error_rate_counts_substitution() -> None:
    result = character_error_rate("abcd", "abxd")
    assert result.edit_distance == 1
    assert result.reference_length == 4
    assert result.value == 0.25


def test_word_error_rate_counts_insertion() -> None:
    result = word_error_rate("one two", "one small two")
    assert result.edit_distance == 1
    assert result.reference_length == 2
    assert result.value == 0.5


def test_empty_reference_is_explicitly_undefined() -> None:
    result = character_error_rate("", "unexpected")
    assert result.value is None
    assert result.edit_distance == len("unexpected")
    assert result.status == "undefined_empty_reference"

