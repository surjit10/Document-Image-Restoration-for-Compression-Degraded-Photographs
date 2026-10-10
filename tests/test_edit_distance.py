from src.evaluation.edit_distance import levenshtein_distance


def test_known_character_distance() -> None:
    assert levenshtein_distance("kitten", "sitting") == 3


def test_distance_is_symmetric() -> None:
    assert levenshtein_distance("document", "documents") == levenshtein_distance(
        "documents", "document"
    )


def test_empty_sequences() -> None:
    assert levenshtein_distance("", "abc") == 3
    assert levenshtein_distance([], []) == 0

