# Leakage & Overlap Audit

- Dataset: `data/leaky`
- Prediction cutoff: `created_at` + 6h
- Shipments left out: 0 no outcome yet, 0 delivered before the cutoff
- **Source tables: FAIL (1 to review)** (what a naive join would leak)
- **Feature matrix: PASS (2 to review)** (what the model sees)

## Source tables

`LEAK` and `UNCHECKED` (a check had nothing to work on) fail the audit.
`WARN` rows need a human look but do not fail the audit. `INFO` rows are post-outcome columns
that exist by design and must stay out of the features.

| Severity | Check | Column | Detail |
| --- | --- | --- | --- |
| LEAK | timestamp_after_cutoff | `scan_events.event_ts` | 10,000 of 39,581 rows (25.3%) are at or after cutoff_ts, by up to 59.3h |
| LEAK | suspicious_auc | `scan_events.dwell_minutes` | single-feature AUC 0.930 >= 0.90 |
| LEAK | suspicious_auc | `invoices.sla_penalty_fee` | single-feature AUC 0.963 >= 0.90 |
| WARN | suspicious_auc | `invoices.total_amount` | single-feature AUC 0.751 >= 0.70 |
| INFO | post_outcome_name | `shipments.delivered_at` | must stay out of the features |
| INFO | post_outcome_name | `shipments.is_sla_breach` | must stay out of the features |
| INFO | post_outcome_name | `invoices.sla_penalty_fee` | must stay out of the features |
| INFO | post_outcome_name | `invoices.total_amount` | must stay out of the features |

## Feature matrix

Checked 24 features for timestamps at or after `cutoff_ts`, post-outcome
names, and single-feature AUC (`WARN` from 0.70, `LEAK` from
0.90). A strong but legitimate feature can also trigger a `WARN`.

| Severity | Check | Column | Detail |
| --- | --- | --- | --- |
| WARN | suspicious_auc | `features.sla_slack_hours` | single-feature AUC 0.774 >= 0.70 |
| WARN | suspicious_auc | `features.slack_after_scans_hours` | single-feature AUC 0.811 >= 0.70 |

Strongest single features:

| Feature | AUC |
| --- | --- |
| `slack_after_scans_hours` | 0.811 |
| `sla_slack_hours` | 0.774 |
| `courier_id` | 0.624 |
| `promised_hours` | 0.616 |
| `n_segments` | 0.612 |
| `planned_transit_hours` | 0.601 |
| `hours_since_last_scan` | 0.594 |
| `origin_hub_id` | 0.592 |
| `total_distance_km` | 0.591 |
| `dwell_minutes_sum` | 0.585 |

## Train/test entity overlap (temporal split)

| Entity | Train | Test | Test entities seen | Test rows seen | Flags |
| --- | --- | --- | --- | --- | --- |
| `customer_id` | 1238 | 795 | 91.6% | 95.4% | GROUP_LEAKAGE_RISK |
| `courier_id` | 25 | 25 | 100.0% | 100.0% | GROUP_LEAKAGE_RISK |
| `origin_hub_id` | 12 | 12 | 100.0% | 100.0% | GROUP_LEAKAGE_RISK |
| `dest_hub_id` | 12 | 12 | 100.0% | 100.0% | GROUP_LEAKAGE_RISK |
| `origin_hub_id + dest_hub_id` | 132 | 132 | 100.0% | 100.0% | GROUP_LEAKAGE_RISK |

- `GROUP_LEAKAGE_RISK`: at least 80% of test rows belong to an entity
  seen in training, so the score says little about new entities. Compare the GroupKFold results.
- `COLD_START_RISK`: at least 5% of test rows belong to an entity never
  seen in training.
