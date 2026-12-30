"""Global and sliced metrics, and the evaluation report."""

from __future__ import annotations

from statistics import mean, stdev
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)

from sla_detector.config import Config
from sla_detector.data.schema import TARGET
from sla_detector.reporting import md_table

if TYPE_CHECKING:
    from sla_detector.models.train import TrainedModel

METRICS = ["accuracy", "roc_auc", "pr_auc", "f1", "brier"]
_HEADERS = ["Rows", "Breach rate", "Accuracy", "ROC-AUC", "PR-AUC", "F1", "Brier"]


def compute_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float
) -> dict[str, float | None]:
    """Ranking metrics are None when only one class is present.

    F1 uses the tuned `threshold`; accuracy uses 0.5, where it peaks for calibrated scores.
    """
    both_classes = 0 < y_true.sum() < len(y_true)
    return {
        "accuracy": float(accuracy_score(y_true, y_prob >= 0.5)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if both_classes else None,
        "pr_auc": float(average_precision_score(y_true, y_prob)) if both_classes else None,
        "f1": float(f1_score(y_true, y_prob >= threshold, zero_division=0)),
        "brier": float(brier_score_loss(y_true, y_prob, pos_label=1)),
    }


def slice_metrics(scored: pl.DataFrame, by: list[str], threshold: float) -> pl.DataFrame:
    """Metrics per value of `by`, worst Brier score first. `scored` needs a `y_prob` column."""
    rows = []
    for key, part in scored.partition_by(by, as_dict=True).items():
        y_true = part[TARGET].to_numpy()
        rows.append(
            {
                "slice": " → ".join(map(str, key)),
                "rows": part.height,
                "breach_rate": float(y_true.mean()),
                **compute_metrics(y_true, part["y_prob"].to_numpy(), threshold),
            }
        )
    schema_overrides = dict.fromkeys(METRICS, pl.Float64)
    return pl.DataFrame(rows, schema_overrides=schema_overrides, infer_schema_length=None).sort(
        ["brier", "slice"], descending=[True, False]
    )


def _slice_table(label: str, slices: pl.DataFrame) -> str:
    return md_table([label, *_HEADERS], slices.rows())


def render_evaluation(model: TrainedModel, test: pl.DataFrame, cfg: Config) -> str:
    scored = test.with_columns(y_prob=pl.Series(model.predict(test)))
    y_true = test[TARGET].to_numpy()
    base_rate = float(y_true.mean())
    overall = compute_metrics(y_true, scored["y_prob"].to_numpy(), model.threshold)
    # No-skill reference: predict the test base rate for every shipment.
    no_skill = [
        max(base_rate, 1 - base_rate),
        0.5,
        base_rate,
        2 * base_rate / (1 + base_rate),
        base_rate * (1 - base_rate),
    ]

    routes = slice_metrics(scored, ["origin_hub_id", "dest_hub_id"], model.threshold)
    ranked = routes.filter(pl.col("rows") >= cfg.evaluation.min_route_rows)
    cv_rows = [
        (f"`{column}`", len(aucs), mean(aucs), stdev(aucs), min(aucs))
        for column, aucs in model.group_cv.items()
    ]
    return f"""# Baseline Evaluation (LightGBM)

- Test period: {test["created_at"].min():%Y-%m-%d} to {test["created_at"].max():%Y-%m-%d},
  {test.height:,} shipments, {base_rate:.1%} breached
- Trees: {model.booster.num_trees()}, decision threshold: {model.threshold:.3f}
  (both chosen on the validation period)

## Global metrics

Accuracy counts a shipment as late from a probability of 0.5. F1 uses the decision threshold.

{
        md_table(
            ["Set", "Accuracy", "ROC-AUC", "PR-AUC", "F1", "Brier"],
            [
                ("**Test**", *(overall[m] for m in METRICS)),
                ("Validation (used for tuning)", *(model.valid_metrics[m] for m in METRICS)),
                ("No-skill reference on test", *no_skill),
            ],
        )
    }

## Unseen entities (GroupKFold on the training period)

{md_table(["Held-out group", "Folds", "Mean ROC-AUC", "Std", "Worst fold"], cv_rows)}

## By origin region

{_slice_table("Region", slice_metrics(scored, ["origin_region"], model.threshold))}

## By courier

Worst Brier score first. Slices are small, so expect noise.

{_slice_table("Courier", slice_metrics(scored, ["courier_id"], model.threshold))}

## {cfg.evaluation.n_worst_routes} worst-performing routes

Highest Brier score among the {ranked.height} of {routes.height} routes with at least
{
        cfg.evaluation.min_route_rows
    } test shipments. Brier rises with the breach rate, so read them together.

{_slice_table("Route", ranked.head(cfg.evaluation.n_worst_routes))}
"""
