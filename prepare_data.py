#!/usr/bin/env python3
"""Prepare paired images and semantic annotations for GAST."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from gast_attack.cli.prepare_data import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
