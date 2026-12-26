"""
Bedrock on-demand prices in USD per million tokens.

Checked against public price pages on 26 December 2026. Confirm at
https://aws.amazon.com/bedrock/pricing/ before quoting a figure; prices change.
"""
import re
from dataclasses import dataclass
from typing import Optional

_GEO_PREFIX = re.compile(r"^(us|eu|apac|au|jp|global|us-gov)\.")


@dataclass(frozen=True)
class Price:
    input: float
    output: float
    # Haiku 5.5 charges five times more for the whole request once the prompt passes 100K tokens.
    long_prompt_over: Optional[int] = None
    long_input: float = 0.0
    long_output: float = 0.0
    # Newer Claude models cost 10% more through a us./eu./jp./au. profile than through global.
    geo_premium: float = 1.0


PRICES = {
    "anthropic.claude-haiku-5-5": Price(0.10, 0.50, 100_000, 0.50, 2.50, geo_premium=1.1),
    "anthropic.claude-sonnet-5-5": Price(2.00, 10.00, geo_premium=1.1),
    "anthropic.claude-haiku-4-5-20251001-v1:0": Price(1.00, 5.00, geo_premium=1.1),
    "anthropic.claude-sonnet-4-6": Price(3.00, 15.00, geo_premium=1.1),
    "amazon.titan-embed-text-v2:0": Price(0.02, 0.0),
    # Kept so that old recorded runs still price correctly.
    "anthropic.claude-3-5-haiku-20241022-v1:0": Price(0.80, 4.00),
    "anthropic.claude-3-5-sonnet-20241022-v2:0": Price(3.00, 15.00),
}


def normalize_model_id(model_id: str) -> str:
    """'us.anthropic.claude-sonnet-4-6' -> 'anthropic.claude-sonnet-4-6'."""
    return _GEO_PREFIX.sub("", model_id)


def cost_usd(model_id: str, input_tokens: int, output_tokens: int) -> Optional[float]:
    """Cost of one call, or None when the model has no listed price (unknown, not free)."""
    price = PRICES.get(normalize_model_id(model_id))
    if price is None:
        return None
    is_long = price.long_prompt_over is not None and input_tokens > price.long_prompt_over
    rate_in, rate_out = (price.long_input, price.long_output) if is_long else (price.input, price.output)
    prefix = _GEO_PREFIX.match(model_id)
    premium = price.geo_premium if prefix and prefix.group(1) != "global" else 1.0
    return (input_tokens * rate_in + output_tokens * rate_out) * premium / 1_000_000
