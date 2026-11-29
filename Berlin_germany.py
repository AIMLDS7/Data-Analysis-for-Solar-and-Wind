"""Berlin, Germany solar and wind climate analysis entrypoint."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from solar_wind.constants import DEFAULT_FORECAST_YEARS
from solar_wind.pipeline import run_city_analysis

BASE_DIR = Path(__file__).resolve().parent
CSV_FILE = BASE_DIR / "Berlin_Germany.csv"
CITY = "Berlin, Germany"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=f"Run solar & wind analysis for {CITY}.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to save output PNG charts (headless-safe).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display interactive Matplotlib windows.",
    )
    parser.add_argument(
        "--forecast-years",
        type=int,
        default=DEFAULT_FORECAST_YEARS,
        help="Forecast horizon in years.",
    )
    parser.add_argument(
        "--skip-forecasts",
        action="store_true",
        help="Skip ARIMA and SARIMA forecasting.",
    )
    args = parser.parse_args(argv)

    run_city_analysis(
        csv_path=CSV_FILE,
        city=CITY,
        output_dir=args.output_dir,
        show=args.show,
        forecast_years=args.forecast_years,
        run_forecasts=not args.skip_forecasts,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
