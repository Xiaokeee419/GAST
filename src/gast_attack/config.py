"""Read and validate the five-model GAST configuration."""
from __future__ import annotations

from importlib.resources import files
import os
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Read the config with fixed algorithm and model settings; resolve paths relative to the config directory."""
    path = Path(path).resolve()
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    frozen = yaml.safe_load(files("gast_attack").joinpath("_defaults.yaml").read_text())
    if not isinstance(config, dict) or set(config) != set(frozen):
        raise ValueError("Top-level configuration fields do not match")
    for field in ("method", "attack", "loss", "optimization", "views"):
        if config[field] != frozen[field]:
            raise ValueError(f"Fixed algorithm configuration has changed: {field}")
    if not isinstance(config["models"], list) or len(config["models"]) != 5:
        raise ValueError("The main configuration must include five surrogate models")
    for spec, reference in zip(config["models"], frozen["models"]):
        if not isinstance(spec, dict) or set(spec) != set(reference):
            raise ValueError("Model configuration fields do not match")
        if {k: v for k, v in spec.items() if k != "path"} != {
            k: v for k, v in reference.items() if k != "path"
        }:
            raise ValueError("Model configuration does not match the fixed registry")
        if spec["path"] is not None:
            if not isinstance(spec["path"], str) or not spec["path"].strip():
                raise ValueError("Model path must be a nonempty string or null")
            model_path = Path(os.path.expandvars(spec["path"])).expanduser()
            if not model_path.is_absolute():
                model_path = path.parent / model_path
            spec["path"] = str(model_path.resolve())
    for group in ("runtime", "data"):
        if not isinstance(config[group], dict) or set(config[group]) != set(frozen[group]):
            raise ValueError(f"Configuration fields do not match: {group}")
    for seed in ("seed", "semantic_seed"):
        if type(config[seed]) is not int or not 0 <= config[seed] < 2**32:
            raise ValueError(f"{seed} must be an integer in [0, 2**32)")
    for key in ("hungarian_workers", "torch_threads"):
        if type(config["runtime"][key]) is not int or config["runtime"][key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    checkpoints = config["runtime"]["checkpoint_steps"]
    if not isinstance(checkpoints, list) or any(
        type(step) is not int or not 0 <= step < config["attack"]["steps"]
        for step in checkpoints
    ):
        raise ValueError("checkpoint_steps must be a list of valid step indices")
    if len(set(checkpoints)) != len(checkpoints):
        raise ValueError("checkpoint_steps must not contain duplicates")
    data = config["data"]
    if type(data["expected_pairs"]) is not int or data["expected_pairs"] <= 0:
        raise ValueError("expected_pairs must be a positive integer")
    for key in ("pairs", "semantic_scopes", "source_dir", "target_dir"):
        value = data[key]
        if not isinstance(value, str) or not value or chr(92) in value:
            raise ValueError(f"data.{key} must be a relative path")
        relative = Path(value)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"data.{key} must remain within the data directory")
    return config
