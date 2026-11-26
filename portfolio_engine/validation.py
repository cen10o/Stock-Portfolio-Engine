"""Validation of the two user inputs."""

from __future__ import annotations

import math

RISK_PROFILES = ("conservative", "balanced", "growth")

MIN_INVESTMENT = 1.00
MAX_INVESTMENT = 1_000_000_000.00


class InputError(ValueError):
    """Raised with a message that can be shown to the user as-is."""


def parse_investment_amount(raw: object) -> float:
    """Turn the text the user typed into a dollar amount, or raise InputError.

    Accepts values such as ``"10000"``, ``"10,000.50"`` and ``"$2500"``. Rejects
    blank, non-numeric, negative, zero, NaN/infinite and out-of-range values.
    The result is rounded to whole cents.
    """
    if raw is None:
        raise InputError("Please enter an investment amount.")
    if isinstance(raw, bool):
        raise InputError("The investment amount must be a number.")
    if isinstance(raw, (int, float)):
        value = float(raw)
    else:
        text = str(raw).strip()
        if not text:
            raise InputError("Please enter an investment amount.")
        cleaned = text.replace(",", "").replace(" ", "")
        if cleaned.startswith("$"):
            cleaned = cleaned[1:]
        elif cleaned.startswith("-$"):
            cleaned = "-" + cleaned[2:]
        try:
            value = float(cleaned)
        except ValueError:
            raise InputError(f'"{text}" is not a number. Enter an amount such as 10000.') from None

    if math.isnan(value) or math.isinf(value):
        raise InputError("The investment amount must be a finite number.")
    if value < 0:
        raise InputError("The investment amount cannot be negative.")
    if value == 0:
        raise InputError("The investment amount must be greater than zero.")
    value = round(value, 2)
    if value < MIN_INVESTMENT:
        raise InputError(f"The minimum investment is ${MIN_INVESTMENT:,.2f}.")
    if value > MAX_INVESTMENT:
        raise InputError(f"The maximum investment is ${MAX_INVESTMENT:,.0f}.")
    return value


def validate_risk_profile(raw: object) -> str:
    """Return the risk profile in lowercase, or raise InputError."""
    if raw is None or not str(raw).strip():
        raise InputError("Please select a risk profile.")
    profile = str(raw).strip().lower()
    if profile not in RISK_PROFILES:
        raise InputError(f"Risk profile must be one of: {', '.join(p.title() for p in RISK_PROFILES)}.")
    return profile
