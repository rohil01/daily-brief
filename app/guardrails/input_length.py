from app.guardrails.base import GuardResult, guardrail

MAX_CHARS = 2000


@guardrail("input")
def input_length(text: str) -> GuardResult:
    if len(text) > MAX_CHARS:
        return GuardResult(action="block", text=text, reason=f"input longer than {MAX_CHARS} characters")
    return GuardResult.ok(text)
