"""Run the 5-dimension Solar & Wind evaluation suite and write scorecard reports."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from solar_wind.evals import run_evaluation_suite, save_eval_report  # noqa: E402


def main() -> int:
    report = run_evaluation_suite()
    json_path, md_path = save_eval_report(report, ROOT / "evals")
    print(report.to_markdown())
    print(f"Saved: {json_path}")
    print(f"Saved: {md_path}")
    return 0 if report.all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
