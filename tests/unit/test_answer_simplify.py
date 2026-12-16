from types import SimpleNamespace

import pytest

from ragbench.metrics.answer_simplify import AnswerSimplifier


@pytest.mark.parametrize(
    ("content", "error", "expected", "status"),
    [
        ('"Paris"', None, '"Paris"', "simplified"),
        ("  ", None, "original", "fallback_empty"),
        (None, RuntimeError("offline"), "original", "fallback_error"),
    ],
)
def test_simplification_records_fallback(content, error, expected, status):
    def create(**kwargs):
        if error:
            raise error
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    simplifier = AnswerSimplifier()
    simplifier._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    assert simplifier.simplify_with_status("question", "original") == (expected, status)
    assert simplifier.simplify("question", "original") == expected


def test_empty_original_does_not_call_model():
    simplifier = AnswerSimplifier()
    assert simplifier.simplify_with_status("question", "") == ("", "original_empty")
