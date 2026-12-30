"""Leakage-safe feature matrix: one row per shipment, using only data before `cutoff_ts`."""

from datetime import timedelta

import polars as pl

from sla_detector.data.schema import TARGET

CATEGORICAL_FEATURES = [
    "courier_id",
    "origin_hub_id",
    "dest_hub_id",
    "origin_region",
    "dest_region",
    "origin_capacity_tier",
    "dest_capacity_tier",
]
NUMERIC_FEATURES = [
    "created_hour",
    "created_weekday",
    "promised_hours",
    "origin_throughput_limit",
    "dest_throughput_limit",
    "n_segments",
    "total_distance_km",
    "planned_transit_hours",
    "sla_slack_hours",
    "slack_after_scans_hours",
    "n_scans",
    "n_departures",
    "dwell_minutes_sum",
    "hours_since_last_scan",
    "n_invoices",
    "base_fee",
    "weight_kg",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
# Kept for splitting and auditing, never given to the model.
META_COLUMNS = [
    "shipment_id",
    "customer_id",
    "created_at",
    "cutoff_ts",
    "last_event_ts",
    "last_billed_at",
    TARGET,
]


def with_cutoff(shipments: pl.LazyFrame, horizon_hours: float) -> pl.LazyFrame:
    return shipments.with_columns(cutoff_ts=pl.col("created_at") + timedelta(hours=horizon_hours))


def drop_unscorable(
    tables: dict[str, pl.LazyFrame], horizon_hours: float
) -> tuple[dict[str, pl.LazyFrame], dict[str, int]]:
    """Remove shipments that cannot be scored, with their child rows, and count them.

    Without an outcome there is nothing to learn or measure. If delivery came before the cutoff,
    the outcome was already known when the prediction would have been made.
    """
    shipments = with_cutoff(tables["shipments"], horizon_hours)
    no_outcome = pl.col(TARGET).is_null()
    too_early = ~no_outcome & (pl.col("delivered_at") < pl.col("cutoff_ts")).fill_null(False)
    counts = shipments.select(
        no_outcome.sum().alias("no outcome yet"),
        too_early.sum().alias("delivered before the cutoff"),
    ).collect()
    excluded = shipments.filter(no_outcome | too_early).select("shipment_id")
    kept = {
        name: table if name == "hubs" else table.join(excluded, on="shipment_id", how="anti")
        for name, table in tables.items()
    }
    return kept, counts.row(0, named=True)


def before_cutoff(records: pl.LazyFrame, cutoffs: pl.LazyFrame, ts_column: str) -> pl.LazyFrame:
    """Keep records strictly before their shipment's cutoff."""
    return records.join(
        cutoffs.select("shipment_id", "cutoff_ts"), on="shipment_id", validate="m:1"
    ).filter(pl.col(ts_column) < pl.col("cutoff_ts"))


def scan_features(scan_events: pl.LazyFrame, cutoffs: pl.LazyFrame) -> pl.LazyFrame:
    return (
        before_cutoff(scan_events, cutoffs, "event_ts")
        .group_by("shipment_id")
        .agg(
            n_scans=pl.len(),
            n_departures=(pl.col("event_type") == "HUB_DEPARTURE").sum(),
            dwell_minutes_sum=pl.col("dwell_minutes").sum(),
            last_event_ts=pl.col("event_ts").max(),
        )
    )


def segment_features(route_segments: pl.LazyFrame) -> pl.LazyFrame:
    """The route plan is fixed at booking and has no timestamp, so there is nothing to filter."""
    return route_segments.group_by("shipment_id").agg(
        n_segments=pl.len(),
        total_distance_km=pl.col("distance_km").sum(),
        planned_transit_hours=pl.col("planned_transit_hours").sum(),
    )


def invoice_features(invoices: pl.LazyFrame, cutoffs: pl.LazyFrame) -> pl.LazyFrame:
    """`sla_penalty_fee` and `total_amount` are post-outcome columns and are never read."""
    return (
        before_cutoff(invoices, cutoffs, "billed_at")
        .group_by("shipment_id")
        .agg(
            n_invoices=pl.len(),
            base_fee=pl.col("base_fee").sum(),
            weight_kg=pl.col("weight_kg").max(),
            last_billed_at=pl.col("billed_at").max(),
        )
    )


def _hub_columns(hubs: pl.LazyFrame, side: str) -> pl.LazyFrame:
    return hubs.select(
        pl.col("hub_id").alias(f"{side}_hub_id"),
        pl.col("region").alias(f"{side}_region"),
        pl.col("capacity_tier").alias(f"{side}_capacity_tier"),
        pl.col("daily_throughput_limit").alias(f"{side}_throughput_limit"),
    )


def build_features(tables: dict[str, pl.LazyFrame], horizon_hours: float) -> pl.LazyFrame:
    """Join pre-aggregated features onto shipments.

    `validate` makes every join raise at collect time if its right side has duplicate keys,
    so no join can multiply shipment rows.
    """
    shipments = with_cutoff(tables["shipments"], horizon_hours)
    one_to_one = {"on": "shipment_id", "how": "left", "validate": "1:1"}
    return (
        shipments.join(scan_features(tables["scan_events"], shipments), **one_to_one)
        .join(segment_features(tables["route_segments"]), **one_to_one)
        .join(invoice_features(tables["invoices"], shipments), **one_to_one)
        .join(
            _hub_columns(tables["hubs"], "origin"), on="origin_hub_id", how="left", validate="m:1"
        )
        .join(_hub_columns(tables["hubs"], "dest"), on="dest_hub_id", how="left", validate="m:1")
        .with_columns(
            pl.col("n_scans", "n_departures", "n_segments", "n_invoices").fill_null(0),
            created_hour=pl.col("created_at").dt.hour(),
            created_weekday=pl.col("created_at").dt.weekday(),
            promised_hours=(pl.col("promised_delivery_at") - pl.col("created_at"))
            / timedelta(hours=1),
            hours_since_last_scan=(pl.col("cutoff_ts") - pl.col("last_event_ts"))
            / timedelta(hours=1),
        )
        .with_columns(sla_slack_hours=pl.col("promised_hours") - pl.col("planned_transit_hours"))
        .with_columns(
            # Slack minus the time already used up by the last scan before the cutoff.
            slack_after_scans_hours=pl.col("sla_slack_hours")
            - (horizon_hours - pl.col("hours_since_last_scan"))
        )
        .select(META_COLUMNS + FEATURES)
        .sort("created_at", "shipment_id")
    )


def collect_features(tables: dict[str, pl.LazyFrame], horizon_hours: float) -> pl.DataFrame:
    """Pipeline boundary: collect, and confirm there is exactly one row per shipment."""
    matrix = build_features(tables, horizon_hours).collect()
    expected = tables["shipments"].select(pl.len()).collect().item()
    if matrix.height != expected or matrix["shipment_id"].n_unique() != expected:
        raise ValueError(f"Feature joins changed the row count: {expected} -> {matrix.height}")
    return matrix
