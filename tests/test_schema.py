import polars as pl
import pytest

from sla_detector.data.schema import PRIMARY_KEYS, SCHEMAS, TARGET, load_tables
from sla_detector.features.pipeline import FEATURES


@pytest.mark.parametrize("name", SCHEMAS)
@pytest.mark.parametrize("dataset", ["clean_tables", "leaky_tables"])
def test_tables_match_schema_without_nulls(dataset, name, request):
    table = request.getfixturevalue(dataset)[name].collect()
    assert table.schema == SCHEMAS[name]
    assert table.height > 0
    assert table.null_count().sum_horizontal().item() == 0
    assert table[PRIMARY_KEYS[name]].is_unique().all()


def test_foreign_keys_resolve(clean_tables):
    for child in ("scan_events", "route_segments", "invoices"):
        orphans = clean_tables[child].join(clean_tables["shipments"], on="shipment_id", how="anti")
        assert orphans.collect().is_empty()
    hubs = clean_tables["hubs"]
    for column in ("origin_hub_id", "dest_hub_id"):
        orphans = clean_tables["shipments"].join(
            hubs, left_on=column, right_on="hub_id", how="anti"
        )
        assert orphans.collect().is_empty()


def test_shipments_are_consistent(clean_tables, cfg):
    shipments = clean_tables["shipments"].collect()
    late = shipments["delivered_at"] > shipments["promised_delivery_at"]
    assert (late == (shipments[TARGET] == 1)).all()
    assert 0.1 < late.mean() < 0.35
    # Nothing may be delivered before its prediction is made.
    hours = (shipments["delivered_at"] - shipments["created_at"]).dt.total_seconds() / 3600
    assert hours.min() > cfg.prediction_horizon_hours


def test_feature_null_rates(matrix):
    null_rates = matrix.select(pl.col(FEATURES).null_count() / pl.len()).row(0, named=True)
    # Only the 3% of shipments without an invoice may have missing values.
    assert {c for c, rate in null_rates.items() if rate > 0} == {"base_fee", "weight_kg"}
    assert max(null_rates.values()) < 0.06


def test_loader_rejects_schema_drift(clean_tables, tmp_path):
    for name, table in clean_tables.items():
        table.collect().write_parquet(tmp_path / f"{name}.parquet")
    clean_tables["hubs"].drop("region").collect().write_parquet(tmp_path / "hubs.parquet")
    with pytest.raises(ValueError, match="schema mismatch"):
        load_tables(tmp_path)
