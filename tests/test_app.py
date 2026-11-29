"""Smoke tests for the Streamlit dashboard (``app.py``)."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest

from solar_wind.constants import REPO_ROOT


def test_streamlit_app_renders_without_exceptions() -> None:
    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    assert len(at.title) == 1
    assert "Solar & Wind Climate Analytics" in at.title[0].value
    assert len(at.tabs) == 4
