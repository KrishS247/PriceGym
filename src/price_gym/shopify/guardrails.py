"""Production pricing safety guardrails and circuit breakers."""

from __future__ import annotations

from dataclasses import dataclass, field

from price_gym.api.schemas import GuardrailConfig

from typing import Literal



@dataclass(frozen=True)
class GuardrailDecision:
    """Result of applying production safety guardrails to a raw RL price."""

    raw_price: float
    final_price: float
    clamped: bool
    status_if_applied: Literal["APPLIED", "SHADOW_LOGGED"]
    notes: list[str] = field(default_factory=list)


def apply_guardrails(
    raw_price: float,
    current_price: float,
    unit_cost: float,
    config: GuardrailConfig,
    min_price: float = 20.0,
    max_price: float = 100.0,
) -> GuardrailDecision:
    """Apply hard margin floor, price bounds, and max daily swing circuit breaker.

    Order of enforcement:
    1. Clip raw RL recommendation to global catalog bounds [min_price, max_price].
    2. Clamp day-over-day change to +/- `config.max_daily_change_pct` of `current_price`.
    3. Enforce hard margin floor: `max(min_price, unit_cost * (1 + config.min_margin_pct))`.
       The margin floor takes precedence over downward swings so we never sell below margin target.
    """
    notes: list[str] = []
    candidate = float(raw_price)
    clamped = False

    # 1. Global catalog bounds
    if candidate < min_price:
        candidate = min_price
        clamped = True
        notes.append(f"Clamped up to catalog min_price (${min_price:.2f}).")
    elif candidate > max_price:
        candidate = max_price
        clamped = True
        notes.append(f"Clamped down to catalog max_price (${max_price:.2f}).")

    # 2. Max daily price swing circuit breaker (+/- max_daily_change_pct)
    max_down = current_price * (1.0 - config.max_daily_change_pct)
    max_up = current_price * (1.0 + config.max_daily_change_pct)
    if candidate < max_down:
        candidate = max_down
        clamped = True
        notes.append(
            f"Clamped downward swing to -{config.max_daily_change_pct * 100:.0f}% "
            f"(${max_down:.2f})."
        )
    elif candidate > max_up:
        candidate = max_up
        clamped = True
        notes.append(
            f"Clamped upward swing to +{config.max_daily_change_pct * 100:.0f}% "
            f"(${max_up:.2f})."
        )

    # 3. Hard minimum-margin floor (takes precedence over downward swing)
    margin_floor = min(max_price, max(min_price, unit_cost * (1.0 + config.min_margin_pct)))
    if candidate < margin_floor:
        candidate = margin_floor
        clamped = True
        notes.append(
            f"Enforced min-margin floor ({config.min_margin_pct * 100:.0f}% above "
            f"${unit_cost:.2f} cost -> ${margin_floor:.2f})."
        )

    final_price = round(float(candidate), 2)
    status: Literal["APPLIED", "SHADOW_LOGGED"] = (
        "SHADOW_LOGGED" if config.shadow_mode else "APPLIED"
    )
    if config.shadow_mode:
        notes.append("Shadow mode active: recommendation logged without mutating Shopify.")

    return GuardrailDecision(
        raw_price=round(float(raw_price), 2),
        final_price=final_price,
        clamped=clamped,
        status_if_applied=status,
        notes=notes,
    )
