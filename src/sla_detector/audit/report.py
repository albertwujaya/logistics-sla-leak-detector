"""Run the full audit and render it as Markdown."""

from dataclasses import dataclass

import polars as pl

from sla_detector.audit.leakage import WARN, Finding, audit_failed, audit_features, audit_sources
from sla_detector.audit.overlap import OverlapResult, compute_overlap
from sla_detector.config import Config
from sla_detector.features.pipeline import FEATURES, collect_features, drop_unscorable
from sla_detector.models.split import temporal_split
from sla_detector.reporting import md_table


@dataclass(frozen=True)
class AuditResult:
    excluded: dict[str, int]
    sources: list[Finding]
    features: list[Finding]
    feature_aucs: dict[str, float]
    overlap: list[OverlapResult]


def run_audit(tables: dict[str, pl.LazyFrame], cfg: Config) -> AuditResult:
    horizon = cfg.prediction_horizon_hours
    tables, excluded = drop_unscorable(tables, horizon)
    matrix = collect_features(tables, horizon)
    features, aucs = audit_features(matrix, FEATURES, cfg.audit)
    split = temporal_split(matrix, cfg.split)
    return AuditResult(
        excluded=excluded,
        sources=audit_sources(tables, horizon, cfg.audit),
        features=features,
        feature_aucs=aucs,
        overlap=compute_overlap(split.train, split.test, cfg.audit),
    )


def verdict(findings: list[Finding]) -> str:
    warnings = sum(f.severity == WARN for f in findings)
    suffix = f" ({warnings} to review)" if warnings else ""
    return ("FAIL" if audit_failed(findings) else "PASS") + suffix


def _findings_table(findings: list[Finding]) -> str:
    if not findings:
        return "No findings."
    rows = [(f.severity, f.check, f"`{f.column}`", f.detail) for f in findings]
    return md_table(["Severity", "Check", "Column", "Detail"], rows)


def render_audit(result: AuditResult, cfg: Config, dataset: str) -> str:
    top = sorted(result.feature_aucs.items(), key=lambda item: -item[1])[:10]
    overlap_rows = [
        (
            f"`{o.entity}`",
            o.n_train,
            o.n_test,
            f"{o.entity_overlap:.1%}",
            f"{o.row_overlap:.1%}",
            ", ".join(o.flags) or "OK",
        )
        for o in result.overlap
    ]
    excluded = ", ".join(f"{count:,} {why}" for why, count in result.excluded.items())
    return f"""# Leakage & Overlap Audit

- Dataset: `{dataset}`
- Prediction cutoff: `created_at` + {cfg.prediction_horizon_hours}h
- Shipments left out: {excluded}
- **Source tables: {verdict(result.sources)}** (what a naive join would leak)
- **Feature matrix: {verdict(result.features)}** (what the model sees)

## Source tables

`LEAK` and `UNCHECKED` (a check had nothing to work on) fail the audit.
`WARN` rows need a human look but do not fail the audit. `INFO` rows are post-outcome columns
that exist by design and must stay out of the features.

{_findings_table(result.sources)}

## Feature matrix

Checked {len(FEATURES)} features for timestamps at or after `cutoff_ts`, post-outcome
names, and single-feature AUC (`WARN` from {cfg.audit.warn_auc_threshold:.2f}, `LEAK` from
{cfg.audit.auc_threshold:.2f}). A strong but legitimate feature can also trigger a `WARN`.

{_findings_table(result.features)}

Strongest single features:

{md_table(["Feature", "AUC"], [(f"`{name}`", auc) for name, auc in top])}

## Train/test entity overlap (temporal split)

{
        md_table(
            ["Entity", "Train", "Test", "Test entities seen", "Test rows seen", "Flags"],
            overlap_rows,
        )
    }

- `GROUP_LEAKAGE_RISK`: at least {cfg.audit.group_overlap_rate:.0%} of test rows belong to an entity
  seen in training, so the score says little about new entities. Compare the GroupKFold results.
- `COLD_START_RISK`: at least {cfg.audit.cold_start_rate:.0%} of test rows belong to an entity never
  seen in training.
"""
