"""Detect temporal and target leakage in the source tables and in the feature matrix."""

import re
from dataclasses import dataclass

import polars as pl
import polars.selectors as cs
from sklearn.metrics import roc_auc_score

from sla_detector.config import AuditConfig
from sla_detector.data.schema import TARGET
from sla_detector.features.pipeline import with_cutoff

LEAK = "LEAK"
UNCHECKED = "UNCHECKED"  # a check had nothing to work on, which must not read as a pass
WARN = "WARN"
INFO = "INFO"
BLOCKING = (LEAK, UNCHECKED)
# Column names that describe something only known at or after delivery.
POST_OUTCOME_NAME = re.compile(r"delivered|penalty|breach|refund|claim|actual_|total_amount")


@dataclass(frozen=True)
class Finding:
    severity: str
    check: str
    column: str
    detail: str


def single_feature_auc(frame: pl.DataFrame, column: str) -> float:
    """Direction-free AUC of one column against the target.

    Nulls and NaN rank below every value, so a leak through missingness is caught too. Strings are
    replaced by their in-sample breach rate.
    shortcut: that rate overfits with many levels, use out-of-fold rates past ~100 levels.
    """
    values = pl.col(column)
    if frame.schema[column] == pl.String:
        values = pl.col(TARGET).mean().over(column)
    scores = frame.select(values.cast(pl.Float64).fill_nan(None).alias("x")).to_series()
    lowest = scores.min()
    auc = roc_auc_score(frame[TARGET], scores.fill_null(0.0 if lowest is None else lowest - 1))
    return float(max(auc, 1 - auc))


def _missing(missing: int, total: int, check: str, column: str, what: str) -> list[Finding]:
    """UNCHECKED when every row is affected (or there are none), WARN when only some are."""
    if total and not missing:
        return []
    severity = UNCHECKED if missing == total else WARN
    return [Finding(severity, check, column, f"{missing:,} of {total:,} rows {what}")]


def _unusable_labels(frame: pl.DataFrame, table: str) -> list[Finding]:
    """Without both outcomes no AUC exists; without a cutoff no timestamp can be compared."""
    findings = []
    if frame[TARGET].drop_nulls().n_unique() < 2:
        detail = "only one outcome present, so no AUC can be computed"
        findings.append(Finding(UNCHECKED, "single_class_target", f"{table}.{TARGET}", detail))
    if no_cutoff := frame["cutoff_ts"].null_count():
        detail = f"{no_cutoff:,} of {frame.height:,} rows have no cutoff"
        findings.append(Finding(UNCHECKED, "missing_cutoff", f"{table}.cutoff_ts", detail))
    return findings


def _late_rows(frame: pl.DataFrame, table: str) -> list[Finding]:
    """Flag every timestamp column holding values at or after `cutoff_ts`."""
    findings = []
    for column in frame.select(cs.datetime() - cs.by_name("cutoff_ts")).columns:
        late = frame.filter(pl.col(column) >= pl.col("cutoff_ts"))
        if late.height:
            worst = (late[column] - late["cutoff_ts"]).max().total_seconds() / 3600
            detail = (
                f"{late.height:,} of {frame.height:,} rows ({late.height / frame.height:.1%}) "
                f"are at or after cutoff_ts, by up to {worst:.1f}h"
            )
            findings.append(Finding(LEAK, "timestamp_after_cutoff", f"{table}.{column}", detail))
    return findings


def _high_auc(auc: float, column: str, cfg: AuditConfig) -> list[Finding]:
    for severity, threshold in ((LEAK, cfg.auc_threshold), (WARN, cfg.warn_auc_threshold)):
        if auc >= threshold:
            detail = f"single-feature AUC {auc:.3f} >= {threshold:.2f}"
            return [Finding(severity, "suspicious_auc", column, detail)]
    return []


def audit_sources(
    tables: dict[str, pl.LazyFrame], horizon_hours: float, cfg: AuditConfig
) -> list[Finding]:
    """Audit the raw tables for what a naive join onto shipments would leak."""
    shipments = with_cutoff(tables["shipments"], horizon_hours).select(
        "shipment_id", "cutoff_ts", TARGET
    )
    labels = shipments.collect()
    findings = _unusable_labels(labels, "shipments")
    has_auc = labels[TARGET].drop_nulls().n_unique() == 2
    for name in ("scan_events", "route_segments", "invoices"):
        table = (
            tables[name].join(shipments.drop(TARGET), on="shipment_id", validate="m:1").collect()
        )
        n_rows = tables[name].select(pl.len()).collect().item()
        orphans = n_rows - table.height
        findings += _missing(orphans, n_rows, "orphan_rows", name, "match no shipment")
        if table.is_empty():
            continue
        for column in tables[name].select(cs.datetime()).collect_schema().names():
            nulls = table[column].null_count()
            findings += _missing(
                nulls, table.height, "missing_timestamp", f"{name}.{column}", "have no timestamp"
            )
        findings += _late_rows(table, name)
        if not has_auc:
            continue
        numeric = table.select(cs.numeric()).columns
        totals = labels.join(
            table.group_by("shipment_id").agg(pl.col(numeric).sum()),
            on="shipment_id",
            how="left",
            validate="1:1",
        )
        for column in numeric:
            auc = single_feature_auc(totals, column)
            findings += _high_auc(auc, f"{name}.{column}", cfg)
    for name, table in tables.items():
        findings += [
            Finding(INFO, "post_outcome_name", f"{name}.{c}", "must stay out of the features")
            for c in table.collect_schema().names()
            if POST_OUTCOME_NAME.search(c)
        ]
    return findings


def audit_features(
    matrix: pl.DataFrame, features: list[str], cfg: AuditConfig
) -> tuple[list[Finding], dict[str, float]]:
    """Audit what the model actually sees. Returns the findings and each feature's AUC."""
    findings = _unusable_labels(matrix, "features") + _late_rows(matrix, "features")
    for column in ("last_event_ts", "last_billed_at"):
        # Single nulls are shipments without records; all nulls means nothing was joined.
        if matrix[column].null_count() == matrix.height:
            detail = "no shipment has any record before its cutoff"
            findings.append(Finding(UNCHECKED, "nothing_joined", f"features.{column}", detail))
    aucs = {}
    if matrix[TARGET].drop_nulls().n_unique() == 2:
        aucs = {column: single_feature_auc(matrix, column) for column in features}
    for column, auc in aucs.items():
        findings += _high_auc(auc, f"features.{column}", cfg)
    for column in features:
        if POST_OUTCOME_NAME.search(column):
            detail = "post-outcome column in the feature matrix"
            findings.append(Finding(LEAK, "post_outcome_name", f"features.{column}", detail))
    return findings, aucs


def audit_failed(findings: list[Finding]) -> bool:
    return any(f.severity in BLOCKING for f in findings)
