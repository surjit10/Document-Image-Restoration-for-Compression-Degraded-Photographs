from src.evaluation.metrics import character_error_rate, word_error_rate
from src.evaluation.result import TextEvaluationResult


def test_result_is_json_compatible_dictionary() -> None:
    result = TextEvaluationResult(
        document_id="DOC_TEST",
        configuration="C0",
        reference_text="hello",
        predicted_text="hallo",
        cer=character_error_rate("hello", "hallo"),
        wer=word_error_rate("hello", "hallo"),
    )
    serialized = result.to_dict()
    assert serialized["document_id"] == "DOC_TEST"
    assert serialized["cer"]["value"] == 0.2
    assert serialized["recovery"] is None

