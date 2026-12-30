from datetime import timedelta

import polars as pl
import pytest
import yaml
from polars.testing import assert_frame_equal
from typer.testing import CliRunner

from sla_detector import cli
from sla_detector.audit.leakage import audit_failed, audit_features, audit_sources
from sla_detector.audit.report import render_audit, run_audit
from sla_detector.data.schema import TARGET
from sla_detector.features.pipeline import FEATURES, META_COLUMNS, collect_features, drop_unscorable


def leaks(findings):
    return {(f.check, f.column) for f in findings if f.severity == "LEAK"}


def test_clean_pipeline_passes_every_check(clean_tables, matrix, cfg):
    sources = audit_sources(clean_tables, cfg.prediction_horizon_hours, cfg.audit)
    features, _ = audit_features(matrix, FEATURES, cfg.audit)
    assert not audit_failed(sources)
    assert not audit_failed(features)
    # The strongest legitimate features are worth a look, but must not fail the audit.
    assert {(f.severity, f.column) for f in features} == {
        ("WARN", "features.sla_slack_hours"),
        ("WARN", "features.slack_after_scans_hours"),
    }


def test_auditor_catches_both_injected_leaks(leaky_tables, cfg):
    findings = audit_sources(leaky_tables, cfg.prediction_horizon_hours, cfg.audit)
    found = leaks(findings)
    assert ("timestamp_after_cutoff", "scan_events.event_ts") in found
    assert ("suspicious_auc", "scan_events.dwell_minutes") in found
    assert ("suspicious_auc", "invoices.sla_penalty_fee") in found
    # The penalty also hides inside the total, too diluted to reach the LEAK threshold.
    warned = {f.column for f in findings if f.severity == "WARN"}
    assert warned == {"invoices.total_amount"}


def test_pipeline_output_is_unchanged_by_the_leaks(leaky_tables, matrix, cfg):
    assert_frame_equal(collect_features(leaky_tables, cfg.prediction_horizon_hours), matrix)


def test_cutoff_is_strict(clean_tables, cfg):
    """A scan exactly at the cutoff is dropped; one microsecond earlier is kept."""
    horizon = cfg.prediction_horizon_hours
    shipment = clean_tables["shipments"].head(1).collect()
    cutoff = shipment["created_at"][0] + timedelta(hours=horizon)
    scans = (
        clean_tables["scan_events"]
        .head(2)
        .with_columns(
            shipment_id=pl.lit(shipment["shipment_id"][0]),
            event_ts=pl.Series([cutoff, cutoff - timedelta(microseconds=1)]),
        )
    )
    tables = {**clean_tables, "shipments": shipment.lazy(), "scan_events": scans}
    row = collect_features(tables, horizon)
    assert row["n_scans"].item() == 1
    # The auditor must agree with the pipeline about the boundary.
    found = leaks(audit_features(row.with_columns(last_event_ts=cutoff), [], cfg.audit)[0])
    assert found == {("timestamp_after_cutoff", "features.last_event_ts")}


def test_late_invoice_is_flagged_in_sources(clean_tables, cfg):
    late = clean_tables["invoices"].with_columns(pl.col("billed_at") + timedelta(days=5))
    tables = {**clean_tables, "invoices": late}
    findings = audit_sources(tables, cfg.prediction_horizon_hours, cfg.audit)
    assert leaks(findings) == {("timestamp_after_cutoff", "invoices.billed_at")}


@pytest.mark.parametrize(
    "leaky_feature",
    [
        pl.col(TARGET) * 1.0,
        pl.col(TARGET) * -1.0,
        pl.when(pl.col(TARGET) == 1).then(1.0),  # leaks only through missingness
        pl.when(pl.col(TARGET) == 1).then(pl.lit("LATE")).otherwise(pl.lit("OK")),
    ],
    ids=["positive", "negative", "missingness", "string"],
)
def test_auc_check_catches_leaky_feature(matrix, cfg, leaky_feature):
    findings, _ = audit_features(
        matrix.with_columns(status=leaky_feature), [*FEATURES, "status"], cfg.audit
    )
    assert leaks(findings) == {("suspicious_auc", "features.status")}


def test_name_check_catches_post_outcome_feature(matrix, cfg):
    tampered = matrix.with_columns(sla_penalty_fee=pl.lit(0.0))
    findings, _ = audit_features(tampered, ["sla_penalty_fee"], cfg.audit)
    assert leaks(findings) == {("post_outcome_name", "features.sla_penalty_fee")}


@pytest.mark.parametrize(
    ("table", "change", "severity", "check"),
    [
        ("shipments", {TARGET: pl.lit(0, pl.Int8)}, "UNCHECKED", "single_class_target"),
        (
            "shipments",
            {"created_at": pl.lit(None, pl.Datetime("us"))},
            "UNCHECKED",
            "missing_cutoff",
        ),
        (
            "scan_events",
            {"event_ts": pl.lit(None, pl.Datetime("us"))},
            "UNCHECKED",
            "missing_timestamp",
        ),
        ("scan_events", {"shipment_id": pl.lit("NOPE")}, "UNCHECKED", "orphan_rows"),
        (
            "scan_events",
            {"event_ts": pl.when(pl.int_range(pl.len()) > 0).then("event_ts")},
            "WARN",
            "missing_timestamp",
        ),
        (
            "invoices",
            {
                "shipment_id": pl.when(pl.int_range(pl.len()) > 0)
                .then("shipment_id")
                .otherwise(pl.lit("NOPE"))
            },
            "WARN",
            "orphan_rows",
        ),
    ],
)
def test_uncheckable_sources_never_pass_silently(clean_tables, cfg, table, change, severity, check):
    tables = {**clean_tables, table: clean_tables[table].with_columns(**change)}
    findings = audit_sources(tables, cfg.prediction_horizon_hours, cfg.audit)
    assert (severity, check) in {(f.severity, f.check) for f in findings}
    assert audit_failed(findings) == (severity == "UNCHECKED")


def test_empty_source_table_is_unchecked(clean_tables, cfg):
    tables = {**clean_tables, "invoices": clean_tables["invoices"].head(0)}
    findings = audit_sources(tables, cfg.prediction_horizon_hours, cfg.audit)
    assert ("UNCHECKED", "invoices") in {(f.severity, f.column) for f in findings}


@pytest.mark.parametrize(
    ("change", "check"),
    [
        ({TARGET: pl.lit(1, pl.Int8)}, "single_class_target"),
        ({"cutoff_ts": pl.lit(None, pl.Datetime("us"))}, "missing_cutoff"),
        ({"last_event_ts": pl.lit(None, pl.Datetime("us"))}, "nothing_joined"),
    ],
)
def test_uncheckable_features_fail_the_audit(matrix, cfg, change, check):
    findings, _ = audit_features(matrix.with_columns(**change), FEATURES, cfg.audit)
    assert ("UNCHECKED", check) in {(f.severity, f.check) for f in findings}
    assert audit_failed(findings)


def test_nan_is_treated_as_missing(matrix, clean_tables, cfg):
    some_nan = pl.when(pl.int_range(pl.len()) % 5 == 0).then(float("nan")).otherwise("weight_kg")
    findings, aucs = audit_features(matrix.with_columns(weight_kg=some_nan), FEATURES, cfg.audit)
    assert not audit_failed(findings)
    assert 0.5 <= aucs["weight_kg"] < 0.7
    invoices = clean_tables["invoices"].with_columns(weight_kg=some_nan)
    result = run_audit({**clean_tables, "invoices": invoices}, cfg)
    assert not audit_failed(result.sources + result.features)


def test_unscorable_shipments_are_left_out_and_counted(clean_tables, cfg):
    row = pl.int_range(pl.len())
    created = pl.col("created_at")
    horizon = timedelta(hours=cfg.prediction_horizon_hours)
    shipments = clean_tables["shipments"].with_columns(
        # 0-9 in transit, 10-14 delivered early, 15 exactly at the cutoff (kept),
        # 16 overdue but not delivered, so already known to be late (kept).
        pl.when(row < 10).then(None).otherwise(TARGET).alias(TARGET),
        pl.when((row < 10) | (row == 16))
        .then(None)
        .when(row < 15)
        .then(created + horizon - timedelta(microseconds=1))
        .when(row == 15)
        .then(created + horizon)
        .otherwise("delivered_at")
        .alias("delivered_at"),
    )
    tables = {**clean_tables, "shipments": shipments}
    ids = shipments.collect()["shipment_id"]
    kept, counts = drop_unscorable(tables, cfg.prediction_horizon_hours)
    assert counts == {"no outcome yet": 10, "delivered before the cutoff": 5}
    assert set(kept["shipments"].collect()["shipment_id"]) == set(ids[15:])
    for child in ("scan_events", "route_segments", "invoices"):
        assert not set(kept[child].collect()["shipment_id"]) & set(ids[:15])

    result = run_audit(tables, cfg)
    assert not audit_failed(result.sources + result.features)
    assert "10 no outcome yet, 5 delivered before the cutoff" in render_audit(result, cfg, "x")


def test_train_refuses_leaky_features(matrix, clean_tables, config_path, tmp_path, monkeypatch):
    raw = yaml.safe_load(config_path.read_text())
    raw["paths"]["artifacts_dir"] = str(tmp_path / "artifacts")
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(raw))
    leaky = matrix.with_columns(weight_kg=pl.col(TARGET).cast(pl.Float64))
    monkeypatch.setattr(cli, "collect_features", lambda *_: leaky)
    result = CliRunner().invoke(cli.app, ["train", "--config", str(config)])
    assert result.exit_code == 1
    assert "features.weight_kg" in result.output
    assert "Refusing to train" in result.output
    assert not (tmp_path / "artifacts").exists()


def test_model_features_exclude_target_and_metadata():
    assert not set(FEATURES) & set(META_COLUMNS)
