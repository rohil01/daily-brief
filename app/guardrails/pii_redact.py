"""Masks emails, phone numbers and card-like numbers."""

import re

from app.guardrails.base import GuardResult, guardrail

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
CARD = re.compile(r"\b(?:\d[ -]?){13,16}\b")
PHONE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[ .-]?)?\(?\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}(?!\w)")


@guardrail("input", "output", "output_stream", "answer")
def pii_redact(text: str) -> GuardResult:
    cleaned = EMAIL.sub("[email]", text)
    cleaned = CARD.sub("[card]", cleaned)
    cleaned = PHONE.sub("[phone]", cleaned)
    if cleaned == text:
        return GuardResult.ok(text)
    return GuardResult(action="fix", text=cleaned, reason="redacted personal data")
