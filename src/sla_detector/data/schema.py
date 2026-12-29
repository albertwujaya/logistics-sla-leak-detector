"""Schemas of the five core tables, and the validated loader."""

from pathlib import Path

import polars as pl

TARGET = "is_sla_breach"
_TS = pl.Datetime("us")

SCHEMAS: dict[str, pl.Schema] = {
    "shipments": pl.Schema(
        {
            "shipment_id": pl.String,
            "customer_id": pl.String,
            "origin_hub_id": pl.String,
            "dest_hub_id": pl.String,
            "courier_id": pl.String,
            "created_at": _TS,
            "promised_delivery_at": _TS,
            "delivered_at": _TS,
            TARGET: pl.Int8,
        }
    ),
    "scan_events": pl.Schema(
        {
            "event_id": pl.String,
            "shipment_id": pl.String,
            "hub_id": pl.String,
            "event_type": pl.String,
            "event_ts": _TS,
            "dwell_minutes": pl.Float64,
        }
    ),
    "route_segments": pl.Schema(
        {
            "segment_id": pl.String,
            "shipment_id": pl.String,
            "seq_no": pl.Int64,
            "from_hub_id": pl.String,
            "to_hub_id": pl.String,
            "distance_km": pl.Float64,
            "planned_transit_hours": pl.Float64,
        }
    ),
    "invoices": pl.Schema(
        {
            "invoice_id": pl.String,
            "shipment_id": pl.String,
            "billed_at": _TS,
            "base_fee": pl.Float64,
            "weight_kg": pl.Float64,
            "sla_penalty_fee": pl.Float64,
            "total_amount": pl.Float64,
        }
    ),
    "hubs": pl.Schema(
        {
            "hub_id": pl.String,
            "region": pl.String,
            "capacity_tier": pl.String,
            "daily_throughput_limit": pl.Int64,
        }
    ),
}

PRIMARY_KEYS = {
    "shipments": "shipment_id",
    "scan_events": "event_id",
    "route_segments": "segment_id",
    "invoices": "invoice_id",
    "hubs": "hub_id",
}


def load_tables(data_dir: Path) -> dict[str, pl.LazyFrame]:
    """Scan the five Parquet files lazily, rejecting any schema drift."""
    tables = {}
    for name, expected in SCHEMAS.items():
        path = data_dir / f"{name}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run the `generate` command first")
        table = pl.scan_parquet(path)
        actual = table.collect_schema()
        if actual != expected:
            raise ValueError(f"{path}: schema mismatch\nexpected {expected}\ngot {actual}")
        tables[name] = table
    return tables
