"""LightGBM baseline. Everything learned (levels, threshold) comes from train/valid only."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import precision_recall_curve

from sla_detector.config import Config
from sla_detector.data.schema import TARGET
from sla_detector.features.pipeline import CATEGORICAL_FEATURES, FEATURES
from sla_detector.models.evaluate import compute_metrics
from sla_detector.models.split import TemporalSplit, group_kfold_split


def training_settings(cfg: Config) -> dict[str, Any]:
    """Every setting that shapes the data or the model, in the form JSON gives back."""
    keys = ("random_seed", "prediction_horizon_hours", "generator", "split", "model", "features")
    settings = asdict(cfg) | {"features": FEATURES}
    return json.loads(json.dumps({key: settings[key] for key in keys}, default=str))


@dataclass(frozen=True)
class TrainedModel:
    booster: lgb.Booster
    levels: dict[str, list[str]]
    threshold: float
    valid_metrics: dict[str, float | None]
    group_cv: dict[str, list[float]]  # group column -> ROC-AUC per fold
    settings: dict[str, Any]

    def predict(self, matrix: pl.DataFrame) -> np.ndarray:
        return self.booster.predict(encode(matrix, self.levels))

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(out_dir / "model.txt")
        meta = {k: v for k, v in vars(self).items() if k != "booster"}
        (out_dir / "model_meta.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, model_dir: Path, cfg: Config) -> "TrainedModel":
        path = model_dir / "model.txt"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run the `train` command first")
        meta = json.loads((model_dir / "model_meta.json").read_text())
        current, saved = training_settings(cfg), meta.get("settings", {})
        changed = [key for key in current if current[key] != saved.get(key)]
        if changed:
            raise ValueError(
                f"{path} was trained with different settings ({', '.join(changed)}); "
                "run `generate` and `train` again"
            )
        return cls(booster=lgb.Booster(model_file=path), **meta)


def fit_levels(train: pl.DataFrame) -> dict[str, list[str]]:
    return {c: train[c].drop_nulls().unique().sort().to_list() for c in CATEGORICAL_FEATURES}


def encode(matrix: pl.DataFrame, levels: dict[str, list[str]]) -> np.ndarray:
    """Numeric model input. Levels unseen in training become missing."""
    columns = [
        pl.col(c).replace_strict(
            levels[c], list(range(len(levels[c]))), default=None, return_dtype=pl.Float64
        )
        if c in levels
        else pl.col(c).cast(pl.Float64)
        for c in FEATURES
    ]
    return matrix.select(columns).to_numpy()


def _fit(
    train: pl.DataFrame, cfg: Config, num_rounds: int, valid: pl.DataFrame | None = None
) -> tuple[lgb.Booster, dict[str, list[str]]]:
    levels = fit_levels(train)
    dataset = lgb.Dataset(
        encode(train, levels),
        train[TARGET].to_numpy(),
        feature_name=FEATURES,
        categorical_feature=CATEGORICAL_FEATURES,
    )
    valid_sets, callbacks = [], []
    if valid is not None:
        valid_sets = [dataset.create_valid(encode(valid, levels), valid[TARGET].to_numpy())]
        callbacks = [lgb.early_stopping(cfg.model.early_stopping_rounds, verbose=False)]
    params = {**cfg.model.params, "seed": cfg.random_seed}
    booster = lgb.train(params, dataset, num_rounds, valid_sets=valid_sets, callbacks=callbacks)
    return booster, levels


def best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def train_model(split: TemporalSplit, cfg: Config) -> TrainedModel:
    """Fit on train, choose rounds and threshold on valid, then run GroupKFold on train."""
    booster, levels = _fit(split.train, cfg, cfg.model.num_boost_round, split.valid)
    y_valid = split.valid[TARGET].to_numpy()
    p_valid = booster.predict(encode(split.valid, levels))
    threshold = best_f1_threshold(y_valid, p_valid)

    group_cv: dict[str, list[float]] = {}
    for column in cfg.split.group_columns:
        folds = group_kfold_split(split.train, column, cfg.split.n_group_folds, cfg.random_seed)
        group_cv[column] = []
        for fold_train, fold_valid in folds:
            fold_model, fold_levels = _fit(fold_train, cfg, booster.best_iteration)
            fold_prob = fold_model.predict(encode(fold_valid, fold_levels))
            metrics = compute_metrics(fold_valid[TARGET].to_numpy(), fold_prob, threshold)
            group_cv[column].append(metrics["roc_auc"])
    return TrainedModel(
        booster=booster,
        levels=levels,
        threshold=threshold,
        valid_metrics=compute_metrics(y_valid, p_valid, threshold),
        group_cv=group_cv,
        settings=training_settings(cfg),
    )
