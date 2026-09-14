"""Small helpers aligned with the upstream IRCoT implementation."""

from __future__ import annotations

import difflib
import re

try:
    from rapidfuzz import fuzz
except ImportError:  # pragma: no cover - exercised only in minimal environments
    fuzz = None


def is_reasoning_sentence(sentence: str) -> bool:
    starters = ("thus ", "thus,", "so ", "so,", "that is,", "therefore", "hence")
    if any(sentence.lower().startswith(starter) for starter in starters):
        return True
    return bool(
        re.match(
            r"(.*)(\d[\d,]*\.?\d+|\d+) ([+-]) (\d[\d,]*\.?\d+|\d+) = "
            r"(\d[\d,]*\.?\d+|\d+)(.*)",
            sentence,
        )
    )


def remove_reasoning_sentences(sentences: list[str]) -> list[str]:
    return [sentence for sentence in sentences if not is_reasoning_sentence(sentence)]


def remove_wh_words(text: str) -> str:
    wh_words = {"who", "what", "when", "where", "why", "which", "how", "does", "is"}
    return " ".join(word for word in text.split(" ") if word.strip().lower() not in wh_words)


def _ratio(left: str, right: str) -> float:
    if fuzz is not None:
        return float(fuzz.ratio(left, right))
    return difflib.SequenceMatcher(a=left, b=right).ratio() * 100.0


def is_para_closely_matching(
    existing_titles: list[str],
    existing_paras: list[str],
    new_title: str,
    new_para: str,
    match_threshold: float = 90,
) -> bool:
    if new_title in existing_titles and new_para in existing_paras:
        return True
    if len(existing_titles) != len(existing_paras):
        raise ValueError("Existing title/paragraph lists must have equal length")
    for existing_title, existing_para in zip(existing_titles, existing_paras, strict=True):
        if _ratio(existing_title, new_title) >= match_threshold and _ratio(
            existing_para, new_para
        ) >= match_threshold:
            return True
    return False
