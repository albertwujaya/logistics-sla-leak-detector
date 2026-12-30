# Logistics & SLA Leak Detector

Predicts which shipments will miss their promised delivery time, and checks that the prediction
isn't cheating.

Logistics tables are full of columns that give away the answer: a penalty fee exists only because
a shipment was late, and a scan recorded after the prediction was made already shows the delay.
This project builds features from five related tables using only what was known 6 hours after a
shipment was created, and audits the data for anything that breaks that rule.

It currently runs on synthetic data. See [Limits](#limits) before using it on real data.

## Quick start

Needs [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer.

```bash
uv sync
uv run python -m sla_detector.cli generate   # 10,000 synthetic shipments over 90 days
uv run python -m sla_detector.cli audit      # writes reports/audit_report.md
uv run python -m sla_detector.cli train      # refuses to train if the feature audit fails
uv run python -m sla_detector.cli evaluate   # writes reports/eval_report.md
```

Every setting, including the random seed, is in [`configs/baseline.yaml`](configs/baseline.yaml).
Use `--config` to point to another file.

### See it catch a leak

```bash
uv run python -m sla_detector.cli generate --inject-leak
uv run python -m sla_detector.cli audit --inject-leak    # writes reports/audit_report_leaky.md
```

This writes a separate dataset with late scans and penalty fees that give away the outcome:

| Severity | Column | Finding |
| --- | --- | --- |
| LEAK | `scan_events.event_ts` | 25.3% of rows are at or after the cutoff |
| LEAK | `scan_events.dwell_minutes` | predicts the outcome alone, AUC 0.930 |
| LEAK | `invoices.sla_penalty_fee` | predicts the outcome alone, AUC 0.963 |
| WARN | `invoices.total_amount` | contains the penalty, AUC 0.751 |

The source tables fail the audit. The feature matrix still passes, because the pipeline filters out
the late scans and never reads the penalty columns.

## What the audit checks

- **Timing:** any timestamp at or after a shipment's cutoff.
- **Giveaway columns:** any single column that predicts the outcome too well, or whose name
  describes something known only after delivery.
- **Entity overlap:** how many test customers, couriers, hubs and routes were also in training.

| Severity | Meaning | Fails the audit |
| --- | --- | --- |
| `LEAK` | A leak was found | Yes |
| `UNCHECKED` | A check had no usable data | Yes |
| `WARN` | Worth a human look | No |
| `INFO` | A known post-delivery column that must stay out of the features | No |

`audit` exits with 1 only when the feature matrix fails. Source table failures are in the report.

## Results

LightGBM on the last two weeks of synthetic data (1,651 shipments, 21.4% late):

| | Accuracy | ROC-AUC | PR-AUC | F1 | Brier |
| --- | --- | --- | --- | --- | --- |
| Model | 0.890 | 0.935 | 0.827 | 0.724 | 0.080 |
| No-skill reference | 0.786 | 0.500 | 0.214 | 0.353 | 0.168 |

About 89% accuracy is the ceiling for this dataset. The generator adds random delays after the
prediction is made, so even a model that knew its exact rules would not do better.

These numbers show that the pipeline works. They reflect how predictable the synthetic data is and
**say nothing about performance on real shipments**. Results by region, courier and route are in
[`reports/eval_report.md`](reports/eval_report.md).

## Limits

- Shipments without an outcome, or delivered before the 6-hour cutoff, are left out and counted. Set
  `is_sla_breach` to 1 for overdue shipments still in transit, or the late ones will be
  under-represented.
- The source table audit always fails on real tables that contain rows after the cutoff. The feature
  matrix verdict is the one to rely on.
- Each column is scored on its own, so a leak spread over several weak columns can be missed.
- `evaluate` refuses a model trained with other settings, but does not notice replaced data files.

## Development

```bash
uv run pytest -v
uv run ruff check . && uv run ruff format --check .
```

## License

[MIT](LICENSE)
