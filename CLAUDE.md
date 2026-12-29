# CLAUDE.md

## Project Overview
**Multi-Table Logistics & SLA Leak Detector** is a reproducible tabular data science pipeline for predicting shipment SLA breaches (`is_sla_breach`) across relational logistics tables while automatically detecting target leakage, temporal leakage, and train/test entity overlap.

## Tech Stack
- **Language:** Python 3.11+
- **Data Processing:** Polars (Lazy API by default), DuckDB (optional SQL parity checks)
- **Modeling:** LightGBM (baseline), XGBoost (challenger), scikit-learn (metrics & splitters)
- **CLI & Config:** Typer, PyYAML, Pydantic (or dataclasses)
- **Testing & Quality:** pytest, ruff

## Relational Data Model
All pipelines expect five core tables:
1. `shipments`: `shipment_id` (PK), `customer_id`, `origin_hub_id`, `dest_hub_id`, `courier_id`, `created_at`, `promised_delivery_at`, `delivered_at`, `is_sla_breach` (target)
2. `scan_events`: `event_id` (PK), `shipment_id` (FK), `hub_id` (FK), `event_type`, `event_ts`, `dwell_minutes`
3. `route_segments`: `segment_id` (PK), `shipment_id` (FK), `seq_no`, `from_hub_id`, `to_hub_id`, `distance_km`, `planned_transit_hours`
4. `invoices`: `invoice_id` (PK), `shipment_id` (FK), `billed_at`, `base_fee`, `weight_kg`, `sla_penalty_fee` (known leak trap), `total_amount`
5. `hubs`: `hub_id` (PK), `region`, `capacity_tier`, `daily_throughput_limit`

## Common Commands
- **Install dependencies:** `uv sync` (or `pip install -e ".[dev]"`)
- **Generate synthetic dataset:** `python -m sla_detector.cli generate --config configs/baseline.yaml`
- **Run leakage & overlap audit:** `python -m sla_detector.cli audit --config configs/baseline.yaml`
- **Build features & train baseline:** `python -m sla_detector.cli train --config configs/baseline.yaml`
- **Run full test suite:** `pytest -v`
- **Lint & format:** `ruff check . && ruff format --check .`

## Non-Negotiable Engineering & Anti-Leakage Rules
1. **Strict Prediction Cutoff (`cutoff_ts`):** Features for each shipment may only use records strictly before `created_at + prediction_horizon_hours`. Never join `scan_events` or `invoices` occurring after `cutoff_ts`.
2. **No Post-Outcome Columns:** Columns created after delivery (e.g., `delivered_at`, `sla_penalty_fee`, post-delivery `total_amount`) must never enter the feature matrix.
3. **Fold-Safe Transformations:** Target encodings, rolling historical rates, and imputers must be fit strictly on training folds or strictly prior time windows—never across the full dataset.
4. **Join Cardinality Guards:** Every left join onto `shipments` must preserve the exact row count of `shipments`. Aggregate 1-to-many tables (`scan_events`, `route_segments`, `invoices`) by `shipment_id` before joining.
5. **Polars Lazy First:** Build feature transformations as pure functions operating on `pl.LazyFrame` and collect only at pipeline boundaries.
6. **Separation of Concerns:** Keep all transformation, auditing, and modeling logic inside `src/sla_detector/`. Notebooks may only import from `src/` for visualization or ad-hoc inspection.
7. **Deterministic Reproducibility:** Every synthetic generator, splitter, and model must accept an explicit `random_seed` from `configs/baseline.yaml`.

## Code Style & Testing Expectations
- Add type hints to all public functions and return dataclasses or typed schemas where helpful.
- Every new feature group or audit rule must include a unit test in `tests/`.
- Before declaring any task finished, run `pytest -v` and `ruff check .` and verify both pass with zero errors.
