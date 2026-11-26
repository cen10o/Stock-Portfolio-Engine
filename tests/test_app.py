"""End-to-end checks of the Streamlit page, run headlessly with AppTest."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def run_app(amount: str | None = None, profile: str | None = None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60).run()
    if amount is not None or profile is not None:
        if amount is not None:
            at.text_input[0].input(amount)
        if profile is not None:
            at.radio[0].set_value(profile)
        at.button[0].click().run()
    return at


def test_default_run_has_no_errors():
    at = run_app()
    assert not at.exception
    assert not at.error
    assert any("portfolio for $10,000.00" in s.value for s in at.subheader)


@pytest.mark.parametrize("profile", ["conservative", "balanced", "growth"])
def test_each_profile_renders(profile):
    at = run_app("25000", profile)
    assert not at.exception
    assert not at.error
    labels = {m.label: m.value for m in at.metric}
    assert labels["Stocks"] == "4"
    assert int(labels["Sectors"]) >= 3
    assert labels["Invested"] == "$25,000.00"
    assert labels["Estimated loss"] == "-$2,500.00"
    assert labels["Remaining value"] == "$22,500.00"


@pytest.mark.parametrize(
    "bad, message",
    [("", "enter an investment amount"), ("abc", "not a number"), ("-500", "negative"), ("0", "greater than zero")],
)
def test_invalid_amount_shows_error(bad, message):
    at = run_app(bad)
    assert not at.exception
    assert at.error, "expected an error message"
    assert message in at.error[0].value
    assert not at.tabs  # no results are shown for invalid input
