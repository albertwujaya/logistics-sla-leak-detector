import polars as pl
import pytest

from sla_detector.features.pipeline import (
    collect_features,
    invoice_features,
    scan_features,
    segment_features,
    with_cutoff,
)


def test_children_really_are_one_to_many(clean_tables):
    """Without this, the row count tests below would prove nothing."""
    for name in ("scan_events", "route_segments", "invoices"):
        assert clean_tables[name].collect()["shipment_id"].is_duplicated().any()


@pytest.mark.parametrize("dataset", ["clean_tables", "leaky_tables"])
def test_feature_matrix_has_one_row_per_shipment(dataset, request, cfg):
    tables = request.getfixturevalue(dataset)
    matrix = collect_features(tables, cfg.prediction_horizon_hours)
    shipment_ids = tables["shipments"].collect()["shipment_id"]
    assert matrix.height == len(shipment_ids)
    assert set(matrix["shipment_id"]) == set(shipment_ids)


def test_each_feature_group_is_unique_per_shipment(clean_tables, cfg):
    shipments = with_cutoff(clean_tables["shipments"], cfg.prediction_horizon_hours)
    for group in (
        scan_features(clean_tables["scan_events"], shipments),
        segment_features(clean_tables["route_segments"]),
        invoice_features(clean_tables["invoices"], shipments),
    ):
        assert group.collect()["shipment_id"].is_unique().all()


def test_shipments_without_child_rows_are_kept(clean_tables, cfg):
    empty = {name: clean_tables[name].head(0) for name in ("scan_events", "invoices")}
    matrix = collect_features({**clean_tables, **empty}, cfg.prediction_horizon_hours)
    assert matrix.height == clean_tables["shipments"].collect().height
    assert matrix["n_scans"].sum() == 0


def test_duplicate_hub_is_rejected(clean_tables, cfg):
    hubs = pl.concat([clean_tables["hubs"], clean_tables["hubs"].head(1)])
    with pytest.raises(pl.exceptions.ComputeError):
        collect_features({**clean_tables, "hubs": hubs}, cfg.prediction_horizon_hours)
