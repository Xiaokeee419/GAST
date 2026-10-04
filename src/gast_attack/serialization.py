"""JSON 读取与原子写入。"""
from __future__ import annotations

from typing import Any
import json
import os
from pathlib import Path


def read_json(path: str | Path) -> Any:
    """读取 UTF-8 JSON。"""
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json_atomic(path: str | Path, value: Any) -> None:
    """通过同目录临时文件原子替换可更新的状态记录。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.tmp-{os.getpid()}')
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + '\n',
        encoding='utf-8',
    )
    temporary.replace(path)


def write_frozen_json(path: str | Path, value: Any) -> None:
    """以硬链接原子建立共享配置；并发 shard 只能复用完全相同的内容。"""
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
                raise RuntimeError(f'输出目录已绑定不同配置或数据：{path.name}')
    finally:
        temporary.unlink()
