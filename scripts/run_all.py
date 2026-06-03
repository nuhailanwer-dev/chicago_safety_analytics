#!/usr/bin/env python3
"""Run the whole blueprint pipeline without the Click entry point.

Useful when ``pip install -e .`` isn't possible (e.g. quick container runs).
"""
from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly: add ../src to path if package isn't installed
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


def main() -> None:
    from chicago_safety.orchestration import run_all
    run_all()


if __name__ == "__main__":
    main()
