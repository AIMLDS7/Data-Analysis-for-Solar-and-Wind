"""Unified command-line interface for solar and wind climate data analysis."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from solar_wind.constants import DEFAULT_FORECAST_YEARS, REPO_ROOT
from solar_wind.pipeline import run_city_analysis, run_city_comparison


def _configure_logging(verbose: bool) -> None:
    level = logging.INFO if verbose else logging.WARNING
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for ``analyze`` and ``compare`` subcommands."""
    parser = argparse.ArgumentParser(
        prog="solar-wind",
        description="Solar & wind climate analysis, city benchmarking, and forecasting.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable informational logging.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze_parser = subparsers.add_parser(
        "analyze",
        help="Run cleaning, EDA, ARIMA, and monthly SARIMA analysis for one city.",
    )
    analyze_parser.add_argument(
        "--csv",
        type=Path,
        required=True,
        help="Path to a NASA POWER monthly CSV or Downloader CSV/XLSX export.",
    )
    analyze_parser.add_argument(
        "--city",
        type=str,
        required=True,
        help="Display name for the city (used in chart titles and filenames).",
    )
    analyze_parser.add_argument(
        "--parameters",
        nargs="+",
        default=None,
        help="Optional subset of NASA POWER parameters to analyse.",
    )
    analyze_parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory where PNG plots will be saved (headless-safe).",
    )
    analyze_parser.add_argument(
        "--show",
        action="store_true",
        help="Display interactive Matplotlib windows.",
    )
    analyze_parser.add_argument(
        "--forecast-years",
        type=int,
        default=DEFAULT_FORECAST_YEARS,
        help=f"Number of years to forecast ahead (default: {DEFAULT_FORECAST_YEARS}).",
    )
    analyze_parser.add_argument(
        "--skip-forecasts",
        action="store_true",
        help="Skip ARIMA and SARIMA model fitting.",
    )
    analyze_parser.add_argument(
        "--drop-outliers",
        action="store_true",
        help="Drop per-parameter Z-score outlier rows instead of flagging only.",
    )

    compare_parser = subparsers.add_parser(
        "compare",
        help="Compare two cities side-by-side across all available parameters.",
    )
    compare_parser.add_argument(
        "--city-a-csv",
        type=Path,
        default=REPO_ROOT / "Berlin_Germany.csv",
        help="Path to the first city's CSV/XLSX dataset (default: Berlin_Germany.csv).",
    )
    compare_parser.add_argument(
        "--city-a",
        type=str,
        default="Berlin, Germany",
        help="Display name for the first city.",
    )
    compare_parser.add_argument(
        "--city-b-csv",
        type=Path,
        default=REPO_ROOT / "Honolulu_USA.csv",
        help="Path to the second city's CSV/XLSX dataset (default: Honolulu_USA.csv).",
    )
    compare_parser.add_argument(
        "--city-b",
        type=str,
        default="Honolulu, USA",
        help="Display name for the second city.",
    )
    compare_parser.add_argument(
        "--parameters",
        nargs="+",
        default=None,
        help="Optional subset of parameters to compare.",
    )
    compare_parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory where comparison PNG plots will be saved.",
    )
    compare_parser.add_argument(
        "--show",
        action="store_true",
        help="Display interactive Matplotlib windows.",
    )
    compare_parser.add_argument(
        "--drop-outliers",
        action="store_true",
        help="Drop per-parameter Z-score outlier rows instead of flagging only.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``solar-wind`` CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)

    if args.command == "analyze":
        run_city_analysis(
            csv_path=args.csv,
            city=args.city,
            parameters=args.parameters,
            output_dir=args.output_dir,
            show=args.show,
            forecast_years=args.forecast_years,
            remove_outlier_rows=args.drop_outliers,
            run_forecasts=not args.skip_forecasts,
        )
        return 0

    if args.command == "compare":
        run_city_comparison(
            city_a_path=args.city_a_csv,
            city_a_name=args.city_a,
            city_b_path=args.city_b_csv,
            city_b_name=args.city_b,
            parameters=args.parameters,
            output_dir=args.output_dir,
            show=args.show,
            remove_outlier_rows=args.drop_outliers,
        )
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
