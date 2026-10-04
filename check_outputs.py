#!/usr/bin/env python3
"""Check generated outputs and export an image manifest."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from gast_attack.cli.check import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
