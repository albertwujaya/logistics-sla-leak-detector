"""Synthetic logistics data with congestion-driven SLA breaches.

The clean dataset is an as-of extract: scan events and invoices exist only strictly before
each shipment's `cutoff_ts`, and no penalty has been billed yet. `inject_leak=True` returns
the same rows plus the two leaks the auditor must catch.
"""

from pathlib import Path

import numpy as np
import polars as pl

from sla_detector.config import Config
from sla_detector.data.schema import SCHEMAS, TARGET

REGION_CENTERS = {"NORTH": (0, 500), "SOUTH": (0, -500), "EAST": (600, 0), "WEST": (-600, 0)}
# tier -> (share of volume, throughput limit relative to expected daily volume)
TIERS = {"L": (3.0, 1.3), "M": (1.5, 1.1), "S": (1.0, 0.95)}
N_CUSTOMERS = 1500
N_COURIERS = 25
SLA_BUFFER_HOURS = np.array([17.0, 24.0, 34.0])  # express, standard, economy
SLA_MIX = [0.3, 0.5, 0.2]


def _hours(values: np.ndarray) -> np.ndarray:
    return (values * 3600e6).astype("timedelta64[us]")


def _ids(prefix: str, n: int) -> np.ndarray:
    return np.array([f"{prefix}{i:06d}" for i in range(1, n + 1)])


def _frame(name: str, columns: dict[str, np.ndarray]) -> pl.DataFrame:
    schema = SCHEMAS[name]
    return pl.DataFrame(columns).select(schema.names()).cast(dict(schema))


def generate_tables(cfg: Config, inject_leak: bool = False) -> dict[str, pl.DataFrame]:
    """Generate all five tables; the same config always gives the same data."""
    rng = np.random.default_rng(cfg.random_seed)
    n, n_days = cfg.generator.n_shipments, cfg.generator.n_days
    horizon = cfg.prediction_horizon_hours

    # Hubs: one L, M and S per region. The L hub is the region's gateway.
    regions = np.tile(list(REGION_CENTERS), len(TIERS))
    tiers = np.repeat(list(TIERS), len(REGION_CENTERS))
    n_hubs = len(regions)
    gateway = {region: i for i, region in enumerate(REGION_CENTERS)}
    xy = np.array([REGION_CENTERS[r] for r in regions]) + rng.normal(0, 90, (n_hubs, 2))
    volume_share = np.array([TIERS[t][0] for t in tiers])
    volume_share /= volume_share.sum()
    headroom = np.array([TIERS[t][1] for t in tiers])
    limits = np.maximum(1, np.ceil(volume_share * n / n_days * headroom)).astype(int)
    hub_ids = np.array([f"H{i:02d}" for i in range(1, n_hubs + 1)])
    hubs = _frame(
        "hubs",
        {
            "hub_id": hub_ids,
            "region": regions,
            "capacity_tier": tiers,
            "daily_throughput_limit": limits,
        },
    )

    # Shipments: weekday-heavy, daytime-heavy, a few customers dominate.
    start = np.datetime64(cfg.generator.start_date, "us")
    dates = start.astype("datetime64[D]") + np.arange(n_days).astype("timedelta64[D]")
    day_weight = np.where(np.is_busday(dates), 1.0, 0.5)
    day = rng.choice(n_days, n, p=day_weight / day_weight.sum())
    hour = np.clip(rng.normal(13, 4, n), 0, 23.99)
    order = np.argsort(day * 24 + hour, kind="stable")
    day, hour = day[order], hour[order]
    created = start + _hours(day * 24 + hour)
    origin = rng.choice(n_hubs, n, p=volume_share)
    # An offset of 1..n_hubs-1 guarantees dest != origin.
    dest = (origin + rng.integers(1, n_hubs, n)) % n_hubs
    courier = rng.integers(0, N_COURIERS, n)
    customer_weight = rng.lognormal(0, 1.0, N_CUSTOMERS)
    customer = rng.choice(N_CUSTOMERS, n, p=customer_weight / customer_weight.sum())

    # Congestion per hub and day: volume against capacity, plus multi-day surges.
    volume = np.zeros((n_hubs, n_days))
    np.add.at(volume, (origin, day), 1)
    surge = np.ones((n_hubs, n_days))
    for hub in range(n_hubs):
        for first in rng.integers(0, n_days, 3):
            surge[hub, first : first + 5] = 1.9
    congestion = volume / limits[:, None] * surge
    origin_congestion = congestion[origin, day]
    dest_congestion = congestion[dest, np.minimum(day + 1, n_days - 1)]

    # Routes: direct within a region, through the gateways across regions.
    def route(o: int, d: int) -> list[int]:
        if regions[o] == regions[d]:
            return [o, d]
        return list(dict.fromkeys([o, gateway[regions[o]], gateway[regions[d]], d]))

    legs = [
        (ship, seq, a, b)
        for ship, (o, d) in enumerate(zip(origin, dest, strict=True))
        for seq, (a, b) in enumerate(zip(route(o, d)[:-1], route(o, d)[1:], strict=True), 1)
    ]
    leg_ship, leg_seq, leg_from, leg_to = np.array(legs).T
    leg_km = np.linalg.norm(xy[leg_from] - xy[leg_to], axis=1) * 1.25
    leg_hours = 1.0 + leg_km / 65
    planned = np.bincount(leg_ship, leg_hours, n)
    n_transfers = np.bincount(leg_ship, minlength=n) - 1

    # Actual journey. A long origin dwell misses the evening linehaul and costs 7 more hours.
    arrival = rng.uniform(0.5, 2.5, n)
    origin_dwell = rng.lognormal(np.log(1.3), 0.4, n) * (0.4 + 0.9 * origin_congestion)
    missed_linehaul = np.where(origin_dwell > 3.0, 7.0, 0.0)
    courier_speed = rng.normal(1.05, 0.12, N_COURIERS)
    transit = planned * courier_speed[courier] * rng.lognormal(0, 0.12, n)
    later_dwell = rng.lognormal(np.log(1.5), 0.5, n) * (dest_congestion + 0.7 * n_transfers)
    # At least `horizon` hours, so no shipment is delivered before its prediction is made.
    last_mile = horizon + rng.uniform(0, 7, n)
    actual = arrival + origin_dwell + missed_linehaul + transit + later_dwell + last_mile

    promised_hours = planned + rng.choice(SLA_BUFFER_HOURS, n, p=SLA_MIX)
    promised = created + _hours(promised_hours)
    delivered = created + _hours(actual)
    breach = delivered > promised
    ship_ids = _ids("S", n)
    shipments = _frame(
        "shipments",
        {
            "shipment_id": ship_ids,
            "customer_id": _ids("C", N_CUSTOMERS)[customer],
            "origin_hub_id": hub_ids[origin],
            "dest_hub_id": hub_ids[dest],
            "courier_id": np.array([f"K{i:02d}" for i in range(1, N_COURIERS + 1)])[courier],
            "created_at": created,
            "promised_delivery_at": promised,
            "delivered_at": delivered,
            TARGET: breach,
        },
    )
    route_segments = _frame(
        "route_segments",
        {
            "segment_id": _ids("R", len(legs)),
            "shipment_id": ship_ids[leg_ship],
            "seq_no": leg_seq,
            "from_hub_id": hub_ids[leg_from],
            "to_hub_id": hub_ids[leg_to],
            "distance_km": leg_km,
            "planned_transit_hours": leg_hours,
        },
    )

    # Scans at the origin hub. Dwell is only known once the parcel departs.
    zeros = np.zeros(n)
    scan_hours = np.concatenate([arrival * 0.4, arrival, arrival + origin_dwell])
    scan_ship = np.tile(np.arange(n), 3)
    scan_type = np.repeat(["PICKUP", "HUB_ARRIVAL", "HUB_DEPARTURE"], n)
    scan_dwell = np.concatenate([zeros, zeros, origin_dwell * 60])
    seen = scan_hours < horizon
    scan_ship, scan_type, scan_dwell = scan_ship[seen], scan_type[seen], scan_dwell[seen]
    scan_ts = created[scan_ship] + _hours(scan_hours[seen])
    scan_hub = origin[scan_ship]

    # Invoices at booking: 3% are missing, 10% carry a second surcharge line.
    billed_ship = np.concatenate(
        [np.flatnonzero(rng.random(n) > 0.03), np.flatnonzero(rng.random(n) < 0.10)]
    )
    n_invoices = len(billed_ship)
    weight = rng.lognormal(1.2, 0.8, n)[billed_ship]
    base_fee = 6 + 0.35 * planned[billed_ship] + rng.normal(0, 0.5, n_invoices)
    billed_at = created[billed_ship] + _hours(rng.uniform(0, 0.95 * horizon, n_invoices))
    penalty = np.zeros(n_invoices)

    # Leaks are drawn last, so every clean row is identical in both datasets.
    if inject_leak:
        # Temporal: one scan per shipment between cutoff and delivery that encodes the delay.
        late_hours = horizon + rng.uniform(0.05, 0.95, n) * (actual - horizon)
        delay = np.maximum(actual - promised_hours, 0)
        scan_ship = np.concatenate([scan_ship, np.arange(n)])
        scan_type = np.concatenate([scan_type, np.repeat("DELAY_CHECK", n)])
        scan_dwell = np.concatenate([scan_dwell, 60 * (delay + rng.exponential(0.3, n))])
        scan_ts = np.concatenate([scan_ts, created + _hours(late_hours)])
        scan_hub = np.concatenate([scan_hub, dest])
        # Target: a penalty on breached shipments, 2% waived. `billed_at` still looks innocent.
        charged = breach[billed_ship] & (rng.random(n_invoices) > 0.02)
        penalty = np.where(charged, base_fee * rng.uniform(0.2, 0.5, n_invoices), 0.0)

    scan_events = _frame(
        "scan_events",
        {
            "event_id": _ids("E", len(scan_ship)),
            "shipment_id": ship_ids[scan_ship],
            "hub_id": hub_ids[scan_hub],
            "event_type": scan_type,
            "event_ts": scan_ts,
            "dwell_minutes": scan_dwell,
        },
    )
    invoices = _frame(
        "invoices",
        {
            "invoice_id": _ids("I", n_invoices),
            "shipment_id": ship_ids[billed_ship],
            "billed_at": billed_at,
            "base_fee": base_fee,
            "weight_kg": weight,
            "sla_penalty_fee": penalty,
            "total_amount": base_fee + 0.8 * weight + penalty,
        },
    )
    return {
        "shipments": shipments,
        "scan_events": scan_events,
        "route_segments": route_segments,
        "invoices": invoices,
        "hubs": hubs,
    }


def write_tables(tables: dict[str, pl.DataFrame], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.write_parquet(out_dir / f"{name}.parquet")
