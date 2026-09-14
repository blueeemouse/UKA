"""Helpers copied from the upstream IRCoT retrieval flow."""

from __future__ import annotations

import re

from rapidfuzz import fuzz


def is_reasoning_sentence(sentence: str) -> bool:
    starters = ["thus ", "thus,", "so ", "so,", "that is,", "therefore", "hence"]
    for starter in starters:
        if sentence.lower().startswith(starter):
            return True
    regex = re.compile(
        r"(.*)(\d[\d,]*\.?\d+|\d+) ([+-]) (\d[\d,]*\.?\d+|\d+) = "
        r"(\d[\d,]*\.?\d+|\d+)(.*)"
    )
    match = bool(re.match(regex, sentence))
    return bool(match)


def remove_reasoning_sentences(sentences: list[str]) -> list[str]:
    return [sentence for sentence in sentences if not is_reasoning_sentence(sentence)]


def remove_wh_words(text: str) -> str:
    wh_words = {"who", "what", "when", "where", "why", "which", "how", "does", "is"}
    words = [word for word in text.split(" ") if word.strip().lower() not in wh_words]
    return " ".join(words)


def is_para_closely_matching(
    existing_titles: list[str],
    existing_paras: list[str],
    new_title: str,
    new_para: str,
    match_threshold: float = 90,
) -> bool:
    if new_title in existing_titles and new_para in existing_paras:
        return True
    assert match_threshold > 1.0, "The threshold is 0-100 scaled."
    assert len(existing_titles) == len(existing_paras)
    for existing_title, existing_para in zip(existing_titles, existing_paras, strict=True):
        condition_1 = fuzz.ratio(existing_title, new_title) >= match_threshold
        condition_2 = fuzz.ratio(existing_para, new_para) >= match_threshold
        if condition_1 and condition_2:
            return True
    return False
