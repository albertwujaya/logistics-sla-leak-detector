"""Temporal and grouped splitters."""

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import timedelta

import polars as pl
from sklearn.model_selection import GroupKFold

from sla_detector.config import SplitConfig


@dataclass(frozen=True)
class TemporalSplit:
    train: pl.DataFrame
    valid: pl.DataFrame
    test: pl.DataFrame


def temporal_split(matrix: pl.DataFrame, cfg: SplitConfig) -> TemporalSplit:
    """Split on `created_at`, dropping an embargo window before each boundary."""
    created = pl.col("created_at")
    embargo = timedelta(hours=cfg.embargo_hours)
    split = TemporalSplit(
        train=matrix.filter(created < cfg.train_end - embargo),
        valid=matrix.filter(created >= cfg.train_end, created < cfg.valid_end - embargo),
        test=matrix.filter(created >= cfg.valid_end),
    )
    for name, part in vars(split).items():
        if part.is_empty():
            raise ValueError(f"Temporal split left the {name} set empty; check the split dates")
    return split


def group_kfold_split(
    matrix: pl.DataFrame, group_column: str, n_folds: int, random_seed: int
) -> Iterator[tuple[pl.DataFrame, pl.DataFrame]]:
    """Yield (train, valid) folds that never share a value of `group_column`."""
    folds = GroupKFold(n_folds, shuffle=True, random_state=random_seed)
    for train_idx, valid_idx in folds.split(matrix, groups=matrix[group_column].to_numpy()):
        yield matrix[train_idx], matrix[valid_idx]
