"""The brief must be about 200 words. Citation tags like [n3] are not counted."""

import re

from app.guardrails.base import GuardResult, guardrail

MIN_WORDS, MAX_WORDS = 120, 260
TAG = re.compile(r"\[[a-z]\d+\]")


def count_words(text: str) -> int:
    return len(TAG.sub("", text).split())


@guardrail("output")
def word_count(text: str) -> GuardResult:
    n = count_words(text)
    if MIN_WORDS <= n <= MAX_WORDS:
        return GuardResult.ok(text)
    return GuardResult(action="block", text=text,
                       reason=f"brief is {n} words; it must be {MIN_WORDS}-{MAX_WORDS} (target ~200)")
