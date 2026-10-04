#!/usr/bin/env python3
"""Generate targeted adversarial samples with GAST."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from gast_attack.cli.run import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
