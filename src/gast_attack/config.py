"""读取并验证五模型 GAST 配置。"""
from __future__ import annotations

from importlib.resources import files
import os
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """读取配置；算法和模型固定，路径以配置文件所在目录为基准。"""
    path = Path(path).resolve()
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    frozen = yaml.safe_load(files("gast_attack").joinpath("_defaults.yaml").read_text())
    if not isinstance(config, dict) or set(config) != set(frozen):
        raise ValueError("配置顶层字段不符")
    for field in ("method", "attack", "loss", "optimization", "views"):
        if config[field] != frozen[field]:
            raise ValueError(f"冻结算法配置发生变化：{field}")
    if not isinstance(config["models"], list) or len(config["models"]) != 5:
        raise ValueError("主线配置必须包含五个 surrogate")
    for spec, reference in zip(config["models"], frozen["models"]):
        if not isinstance(spec, dict) or set(spec) != set(reference):
            raise ValueError("模型配置字段不符")
        if {k: v for k, v in spec.items() if k != "path"} != {
            k: v for k, v in reference.items() if k != "path"
        }:
            raise ValueError("模型配置与冻结 registry 不一致")
        if spec["path"] is not None:
            if not isinstance(spec["path"], str) or not spec["path"].strip():
                raise ValueError("模型 path 必须为非空字符串或 null")
            model_path = Path(os.path.expandvars(spec["path"])).expanduser()
            if not model_path.is_absolute():
                model_path = path.parent / model_path
            spec["path"] = str(model_path.resolve())
    for group in ("runtime", "data"):
        if not isinstance(config[group], dict) or set(config[group]) != set(frozen[group]):
            raise ValueError(f"配置字段不符：{group}")
    for seed in ("seed", "semantic_seed"):
        if type(config[seed]) is not int or not 0 <= config[seed] < 2**32:
            raise ValueError(f"{seed} 必须为 [0, 2**32) 内的整数")
    for key in ("hungarian_workers", "torch_threads"):
        if type(config["runtime"][key]) is not int or config["runtime"][key] <= 0:
            raise ValueError(f"{key} 必须为正整数")
    checkpoints = config["runtime"]["checkpoint_steps"]
    if not isinstance(checkpoints, list) or any(
        type(step) is not int or not 0 <= step < config["attack"]["steps"]
        for step in checkpoints
    ):
        raise ValueError("checkpoint_steps 必须为有效步号列表")
    if len(set(checkpoints)) != len(checkpoints):
        raise ValueError("checkpoint_steps 不能重复")
    data = config["data"]
    if type(data["expected_pairs"]) is not int or data["expected_pairs"] <= 0:
        raise ValueError("expected_pairs 必须为正整数")
    for key in ("pairs", "semantic_scopes", "source_dir", "target_dir"):
        value = data[key]
        if not isinstance(value, str) or not value or chr(92) in value:
            raise ValueError(f"data.{key} 必须为相对路径")
        relative = Path(value)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"data.{key} 必须位于数据目录内")
    return config
