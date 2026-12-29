"""Train/test entity overlap: group leakage on one side, cold start on the other."""

from dataclasses import dataclass

import polars as pl

from sla_detector.config import AuditConfig

ENTITY_KEYS = [
    ["customer_id"],
    ["courier_id"],
    ["origin_hub_id"],
    ["dest_hub_id"],
    ["origin_hub_id", "dest_hub_id"],
]


@dataclass(frozen=True)
class OverlapResult:
    entity: str
    n_train: int
    n_test: int
    entity_overlap: float  # share of distinct test entities also in train
    row_overlap: float  # share of test rows whose entity is also in train
    flags: list[str]


def compute_overlap(
    train: pl.DataFrame, test: pl.DataFrame, cfg: AuditConfig
) -> list[OverlapResult]:
    results = []
    for keys in ENTITY_KEYS:
        train_entities, test_entities = train.select(keys).unique(), test.select(keys).unique()
        row_overlap = test.join(train_entities, on=keys, how="semi").height / test.height
        flags = []
        if row_overlap >= cfg.group_overlap_rate:
            flags.append("GROUP_LEAKAGE_RISK")
        if 1 - row_overlap >= cfg.cold_start_rate:
            flags.append("COLD_START_RISK")
        shared = test_entities.join(train_entities, on=keys, how="semi").height
        results.append(
            OverlapResult(
                entity=" + ".join(keys),
                n_train=train_entities.height,
                n_test=test_entities.height,
                entity_overlap=shared / test_entities.height,
                row_overlap=row_overlap,
                flags=flags,
            )
        )
    return results
