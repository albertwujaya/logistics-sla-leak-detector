import polars as pl
import pytest

from sla_detector.audit.overlap import compute_overlap


def test_overlap_rates_and_flags(cfg):
    train = pl.DataFrame(
        {
            "customer_id": ["A", "B"],
            "courier_id": ["K1", "K1"],
            "origin_hub_id": ["H1", "H2"],
            "dest_hub_id": ["H2", "H1"],
        }
    )
    test = pl.DataFrame(
        {
            "customer_id": ["A", "A", "A", "Z"],
            "courier_id": ["K1"] * 4,
            "origin_hub_id": ["H1"] * 4,
            "dest_hub_id": ["H1", "H1", "H1", "H2"],
        }
    )
    results = {r.entity: r for r in compute_overlap(train, test, cfg.audit)}
    customer = results["customer_id"]
    assert (customer.entity_overlap, customer.row_overlap) == (0.5, 0.75)
    assert customer.flags == ["COLD_START_RISK"]
    assert results["courier_id"].flags == ["GROUP_LEAKAGE_RISK"]
    # Both hubs are known, but the H1 -> H1 pair is not.
    assert results["dest_hub_id"].row_overlap == 1.0
    assert results["origin_hub_id + dest_hub_id"].row_overlap == pytest.approx(0.25)
