"""Estimated cost per brief. Prices are USD per 1M tokens (input, output): editable estimates, not billing."""

PRICES: dict[str, tuple[float, float]] = {
    "claude-sonnet-5-5": (3.00, 15.00),
    "claude-haiku-5-5": (1.00, 5.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-5.4-mini": (0.75, 4.50),
    "gemini-2.5-flash": (0.30, 2.50),
    "meta/llama-3.3-70b-instruct": (0.0, 0.0),  # NVIDIA API catalog free tier
}


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    for name, (p_in, p_out) in PRICES.items():
        if model.startswith(name):
            return round((input_tokens * p_in + output_tokens * p_out) / 1_000_000, 6)
    return None  # unknown model: shown as "n/a" rather than a wrong number
