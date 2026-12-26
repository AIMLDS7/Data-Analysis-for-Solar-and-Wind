"""Unified command-line interface for solar and wind research analytics."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from solar_wind.constants import DEFAULT_FORECAST_YEARS, REPO_ROOT
from solar_wind.evals import run_evaluation_suite, save_eval_report
from solar_wind.pipeline import (
    run_city_analysis,
    run_city_comparison,
    run_forecast_tournament,
    run_resource_assessment,
)
from solar_wind.reporting import generate_research_report
from solar_wind.wind import REFERENCE_TURBINES


def _configure_logging(verbose: bool) -> None:
    level = logging.INFO if verbose else logging.WARNING
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for all ``solar-wind`` CLI subcommands."""
    parser = argparse.ArgumentParser(
        prog="solar-wind",
        description="Research-grade solar & wind climate analysis, resource physics, benchmarking, and forecasting.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable informational logging.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # analyze
    p_an = subparsers.add_parser("analyze", help="Run QA/QC, trend tests, EDA, ARIMA & SARIMA for one city.")
    p_an.add_argument("--csv", type=Path, required=True)
    p_an.add_argument("--city", type=str, required=True)
    p_an.add_argument("--parameters", nargs="+", default=None)
    p_an.add_argument("--output-dir", type=Path, default=None)
    p_an.add_argument("--show", action="store_true")
    p_an.add_argument("--forecast-years", type=int, default=DEFAULT_FORECAST_YEARS)
    p_an.add_argument("--skip-forecasts", action="store_true")
    p_an.add_argument("--drop-outliers", action="store_true")

    # compare
    p_cmp = subparsers.add_parser("compare", help="Period-aligned statistical comparison of two cities.")
    p_cmp.add_argument("--city-a-csv", type=Path, default=REPO_ROOT / "Berlin_Germany.csv")
    p_cmp.add_argument("--city-a", type=str, default="Berlin, Germany")
    p_cmp.add_argument("--city-b-csv", type=Path, default=REPO_ROOT / "Honolulu_USA.csv")
    p_cmp.add_argument("--city-b", type=str, default="Honolulu, USA")
    p_cmp.add_argument("--parameters", nargs="+", default=None)
    p_cmp.add_argument("--output-dir", type=Path, default=None)
    p_cmp.add_argument("--show", action="store_true")
    p_cmp.add_argument("--drop-outliers", action="store_true")

    # resource
    p_res = subparsers.add_parser("resource", help="Assess wind (Weibull/AEP/Gumbel), solar PV, and hybrid complementarity.")
    p_res.add_argument("--csv", type=Path, required=True)
    p_res.add_argument("--city", type=str, required=True)
    p_res.add_argument("--turbine", type=str, default="IEC_Class_II_3MW", choices=list(REFERENCE_TURBINES.keys()))
    p_res.add_argument("--output-dir", type=Path, default=None)
    p_res.add_argument("--show", action="store_true")

    # forecast
    p_fc = subparsers.add_parser("forecast", help="Run rolling-origin CV forecasting tournament with DM tests.")
    p_fc.add_argument("--csv", type=Path, required=True)
    p_fc.add_argument("--city", type=str, required=True)
    p_fc.add_argument("--parameter", type=str, required=True)
    p_fc.add_argument("--frequency", choices=["monthly", "annual"], default="monthly")
    p_fc.add_argument("--horizon", type=int, default=None)
    p_fc.add_argument("--origins", type=int, default=6)
    p_fc.add_argument("--forecast-years", type=int, default=5)
    p_fc.add_argument("--output-dir", type=Path, default=None)
    p_fc.add_argument("--show", action="store_true")

    # report
    p_rep = subparsers.add_parser("report", help="Export full JSON/Markdown/CSV reproducible research bundle.")
    p_rep.add_argument("--csv", type=Path, required=True)
    p_rep.add_argument("--city", type=str, required=True)
    p_rep.add_argument("--output-dir", type=Path, required=True)
    p_rep.add_argument("--skip-tournaments", action="store_true")
    p_rep.add_argument("--forecast-years", type=int, default=5)
    p_rep.add_argument("--origins", type=int, default=6)

    # eval
    p_ev = subparsers.add_parser("eval", help="Run the 5-dimension evaluation suite & strict gate check.")
    p_ev.add_argument("--output-dir", type=Path, default=REPO_ROOT / "evals")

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

    if args.command == "resource":
        run_resource_assessment(
            csv_path=args.csv,
            city=args.city,
            turbine=args.turbine,
            output_dir=args.output_dir,
            show=args.show,
        )
        return 0

    if args.command == "forecast":
        run_forecast_tournament(
            csv_path=args.csv,
            city=args.city,
            parameter=args.parameter,
            frequency=args.frequency,
            horizon=args.horizon,
            n_origins=args.origins,
            forecast_years=args.forecast_years,
            output_dir=args.output_dir,
            show=args.show,
        )
        return 0

    if args.command == "report":
        generate_research_report(
            csv_path=args.csv,
            city=args.city,
            output_dir=args.output_dir,
            run_tournaments=not args.skip_tournaments,
            forecast_years=args.forecast_years,
            n_origins=args.origins,
        )
        print(f"Research report bundle written to {args.output_dir}")
        return 0

    if args.command == "eval":
        report = run_evaluation_suite()
        save_eval_report(report, args.output_dir)
        print(report.to_markdown())
        return 0 if report.all_passed else 1

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
