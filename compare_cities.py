"""Side-by-side comparison of Berlin and Honolulu solar and wind climate data."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from solar_wind.constants import DEFAULT_PARAMETERS
from solar_wind.pipeline import run_city_comparison

BASE_DIR = Path(__file__).resolve().parent
BERLIN_FILE = BASE_DIR / "Berlin_Germany.csv"
HONOLULU_FILE = BASE_DIR / "Honolulu_USA.csv"
CITY_BERLIN = "Berlin, Germany"
CITY_HONOLULU = "Honolulu, USA"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=f"Compare {CITY_BERLIN} and {CITY_HONOLULU} across all parameters."
    )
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
        "--parameters",
        nargs="+",
        default=DEFAULT_PARAMETERS,
        help="Subset of parameters to compare.",
    )
    args = parser.parse_args(argv)

    run_city_comparison(
        city_a_path=BERLIN_FILE,
        city_a_name=CITY_BERLIN,
        city_b_path=HONOLULU_FILE,
        city_b_name=CITY_HONOLULU,
        parameters=args.parameters,
        output_dir=args.output_dir,
        show=args.show,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
