"""Convenience CLI runner forwarding to ``solar_wind.cli.main``."""

from __future__ import annotations

from solar_wind.cli import build_parser, main

__all__ = ["build_parser", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
