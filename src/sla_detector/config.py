"""Typed view of the YAML config. Missing or unknown keys raise a TypeError on load."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PathsConfig:
    raw_dir: Path
    leaky_dir: Path
    artifacts_dir: Path
    reports_dir: Path


@dataclass(frozen=True)
class GeneratorConfig:
    n_shipments: int
    start_date: datetime
    n_days: int


@dataclass(frozen=True)
class SplitConfig:
    train_end: datetime
    valid_end: datetime
    embargo_hours: float
    group_columns: list[str]
    n_group_folds: int


@dataclass(frozen=True)
class AuditConfig:
    auc_threshold: float
    warn_auc_threshold: float
    group_overlap_rate: float
    cold_start_rate: float


@dataclass(frozen=True)
class EvaluationConfig:
    min_route_rows: int
    n_worst_routes: int


@dataclass(frozen=True)
class ModelConfig:
    num_boost_round: int
    early_stopping_rounds: int
    params: dict[str, Any]


@dataclass(frozen=True)
class Config:
    random_seed: int
    prediction_horizon_hours: float
    paths: PathsConfig
    generator: GeneratorConfig
    split: SplitConfig
    audit: AuditConfig
    evaluation: EvaluationConfig
    model: ModelConfig


def load_config(path: Path) -> Config:
    raw = yaml.safe_load(path.read_text())
    return Config(
        **{
            **raw,
            "paths": PathsConfig(**{k: Path(v) for k, v in raw["paths"].items()}),
            "generator": GeneratorConfig(**raw["generator"]),
            "split": SplitConfig(**raw["split"]),
            "audit": AuditConfig(**raw["audit"]),
            "evaluation": EvaluationConfig(**raw["evaluation"]),
            "model": ModelConfig(**raw["model"]),
        }
    )
