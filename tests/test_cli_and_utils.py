"""End-to-end tests for CLI commands, legacy entrypoints, and utils.py compatibility."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")

import Berlin_germany  # noqa: E402
import cli  # noqa: E402
import compare_cities  # noqa: E402
import Honolulu_USA  # noqa: E402
import utils  # noqa: E402
from solar_wind.constants import REPO_ROOT  # noqa: E402


def test_utils_backwards_compatible_api() -> None:
    df = utils.clean_dataset(REPO_ROOT / "Berlin_Germany.csv")
    assert len(df) == 165

    arima_df = utils.arima_forecast(
        df, parameter="T2M", city="Berlin", forecast_periods=3, show=False
    )
    assert list(arima_df["Year"]) == [2023, 2024, 2025]

    sarima_df = utils.sarima_forecast(
        df, parameter="T2M", city="Berlin", forecast_periods=2, show=False
    )
    assert len(sarima_df) == 24


def test_cli_analyze_compare_resource_forecast_and_report(tmp_path: Path) -> None:
    out_analyze = tmp_path / "berlin"
    rc = cli.main(
        [
            "analyze",
            "--csv",
            str(REPO_ROOT / "Berlin_Germany.csv"),
            "--city",
            "Berlin, Germany",
            "--parameters",
            "T2M",
            "WS50M",
            "--output-dir",
            str(out_analyze),
            "--skip-forecasts",
        ]
    )
    assert rc == 0
    saved_analyze = {p.name for p in out_analyze.glob("*.png")}
    assert len(saved_analyze) == 10  # 2*(annual+monthly+climatology+anomalies) + corr + raw_vs_deseas

    out_compare = tmp_path / "compare"
    rc = cli.main(
        [
            "compare",
            "--parameters",
            "T2M",
            "WS50M_MAX",
            "--output-dir",
            str(out_compare),
        ]
    )
    assert rc == 0
    saved_compare = list(out_compare.glob("*.png"))
    assert len(saved_compare) == 5

    out_resource = tmp_path / "resource"
    rc = cli.main(
        [
            "resource",
            "--csv",
            str(REPO_ROOT / "Berlin_Germany.csv"),
            "--city",
            "Berlin, Germany",
            "--output-dir",
            str(out_resource),
        ]
    )
    assert rc == 0
    assert len(list(out_resource.glob("*.png"))) == 3

    out_fc = tmp_path / "fc"
    rc = cli.main(
        [
            "forecast",
            "--csv",
            str(REPO_ROOT / "Berlin_Germany.csv"),
            "--city",
            "Berlin, Germany",
            "--parameter",
            "T2M",
            "--frequency",
            "annual",
            "--origins",
            "4",
            "--output-dir",
            str(out_fc),
        ]
    )
    assert rc == 0
    assert len(list(out_fc.glob("*.png"))) == 2

    out_rep = tmp_path / "report"
    rc = cli.main(
        [
            "report",
            "--csv",
            str(REPO_ROOT / "Berlin_Germany.csv"),
            "--city",
            "Berlin, Germany",
            "--output-dir",
            str(out_rep),
            "--skip-tournaments",
        ]
    )
    assert rc == 0
    assert (out_rep / "summary.json").exists()
    assert (out_rep / "report.md").exists()


def test_legacy_entrypoints_work_outside_repo_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    assert Berlin_germany.main(["--output-dir", str(tmp_path / "b"), "--skip-forecasts"]) == 0
    assert Honolulu_USA.main(["--output-dir", str(tmp_path / "h"), "--skip-forecasts"]) == 0
    assert compare_cities.main(["--output-dir", str(tmp_path / "c"), "--parameters", "T2M"]) == 0

    assert any((tmp_path / "b").glob("*.png"))
    assert any((tmp_path / "h").glob("*.png"))
    assert any((tmp_path / "c").glob("*.png"))
