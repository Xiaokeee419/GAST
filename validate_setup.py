#!/usr/bin/env python3
"""检查数据、配置和本地模型文件。"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from gast_attack.cli.validate import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
