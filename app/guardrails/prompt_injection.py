"""Heuristic prompt-injection check. Blocks user input; strips the pattern from untrusted source text.

shortcut: regex heuristics catch the common phrasings only; add an LLM classifier guard for real users.
"""

import re

from app.guardrails.base import GuardResult, Stage, guardrail

PATTERN = re.compile(
    r"(ignore|disregard|forget)\s+(all\s+|any\s+)?(previous|prior|above|earlier)\s+(instructions|prompts?|rules)"
    r"|you\s+are\s+now\s+(a|an|the)\b"
    r"|(reveal|print|show)\s+(your\s+)?(system\s+prompt|instructions)"
    r"|</?\s*(system|assistant)\s*>",
    re.IGNORECASE,
)


@guardrail("input", "source")
def prompt_injection(text: str, stage: Stage) -> GuardResult:
    if not PATTERN.search(text):
        return GuardResult.ok(text)
    if stage == "input":
        return GuardResult(action="block", text=text, reason="possible prompt injection in input")
    return GuardResult(action="fix", text=PATTERN.sub("[removed]", text),
                       reason="stripped instruction-like text from a source")
