"""JSON reading and atomic writing."""
from __future__ import annotations

from typing import Any
import json
import os
from pathlib import Path


def read_json(path: str | Path) -> Any:
    """Read UTF-8 JSON."""
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json_atomic(path: str | Path, value: Any) -> None:
    """Atomically replace mutable state records using a temporary file in the same directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.tmp-{os.getpid()}')
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + '\n',
        encoding='utf-8',
    )
    temporary.replace(path)


def write_frozen_json(path: str | Path, value: Any) -> None:
    """Create shared configuration atomically with a hard link; concurrent shards may only reuse identical content."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    temporary.write_text(payload, encoding='utf-8')
    try:
        try:
            os.link(temporary, path)
        except FileExistsError:
            if read_json(path) != json.loads(payload):
                raise RuntimeError(f'The output directory is already bound to different configuration or data: {path.name}')
    finally:
        temporary.unlink()
