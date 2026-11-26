import pytest

from portfolio_engine.validation import InputError, parse_investment_amount, validate_risk_profile


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("10000", 10000.0),
        ("10,000", 10000.0),
        ("$2,500.50", 2500.50),
        ("  750  ", 750.0),
        ("1e4", 10000.0),
        ("100.456", 100.46),
        (5000, 5000.0),
        (1234.5, 1234.5),
        ("1", 1.0),
    ],
)
def test_valid_amounts(raw, expected):
    assert parse_investment_amount(raw) == pytest.approx(expected)


@pytest.mark.parametrize("raw", ["", "   ", None])
def test_blank_amount_rejected(raw):
    with pytest.raises(InputError, match="enter an investment amount"):
        parse_investment_amount(raw)


@pytest.mark.parametrize("raw", ["abc", "ten thousand", "12a", "$", "1.2.3", "--5"])
def test_non_numeric_amount_rejected(raw):
    with pytest.raises(InputError, match="not a number"):
        parse_investment_amount(raw)


@pytest.mark.parametrize("raw", ["-100", "-$50", -1, "-0.01"])
def test_negative_amount_rejected(raw):
    with pytest.raises(InputError, match="negative"):
        parse_investment_amount(raw)


@pytest.mark.parametrize("raw", ["0", 0, "0.00"])
def test_zero_amount_rejected(raw):
    with pytest.raises(InputError, match="greater than zero"):
        parse_investment_amount(raw)


@pytest.mark.parametrize("raw", ["nan", "inf", "-inf", float("nan")])
def test_non_finite_amount_rejected(raw):
    with pytest.raises(InputError):
        parse_investment_amount(raw)


def test_below_minimum_rejected():
    with pytest.raises(InputError, match="minimum"):
        parse_investment_amount("0.50")


def test_above_maximum_rejected():
    with pytest.raises(InputError, match="maximum"):
        parse_investment_amount("2000000000")


def test_boolean_rejected():
    with pytest.raises(InputError):
        parse_investment_amount(True)


@pytest.mark.parametrize("raw, expected", [("conservative", "conservative"), ("Balanced", "balanced"), (" GROWTH ", "growth")])
def test_valid_profiles(raw, expected):
    assert validate_risk_profile(raw) == expected


@pytest.mark.parametrize("raw", ["", None, "aggressive", "risky"])
def test_invalid_profiles(raw):
    with pytest.raises(InputError):
        validate_risk_profile(raw)
