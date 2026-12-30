from dataclasses import replace

import numpy as np
import pytest
from conftest import run_cli
from polars.testing import assert_frame_equal

from sla_detector.data.synthetic import generate_tables
from sla_detector.features.pipeline import collect_features
from sla_detector.models.evaluate import compute_metrics, render_evaluation
from sla_detector.models.split import temporal_split
from sla_detector.models.train import TrainedModel, train_model


def full_run(cfg):
    tables = {name: table.lazy() for name, table in generate_tables(cfg).items()}
    split = temporal_split(collect_features(tables, cfg.prediction_horizon_hours), cfg.split)
    model = train_model(split, cfg)
    return model, split.test, render_evaluation(model, split.test, cfg)


def test_same_seed_gives_identical_metrics(cfg):
    model_a, test_a, report_a = full_run(cfg)
    model_b, test_b, report_b = full_run(cfg)
    assert_frame_equal(test_a, test_b)
    assert (model_a.predict(test_a) == model_b.predict(test_b)).all()
    assert model_a.valid_metrics == model_b.valid_metrics
    assert model_a.group_cv == model_b.group_cv
    assert report_a == report_b


def test_different_seed_gives_different_data(cfg):
    other = generate_tables(replace(cfg, random_seed=cfg.random_seed + 1))
    assert not other["shipments"].equals(generate_tables(cfg)["shipments"])


def test_cli_end_to_end(config_path, cfg, clean_tables, leaky_tables):
    """The saved and reloaded model gives the same report as the in-memory run."""
    assert "Source tables: PASS" in run_cli("audit", "--config", str(config_path))
    leaky = run_cli("audit", "--config", str(config_path), "--inject-leak")
    assert "Source tables: FAIL" in leaky
    assert "Feature matrix: PASS" in leaky
    run_cli("train", "--config", str(config_path))
    run_cli("evaluate", "--config", str(config_path))
    assert (cfg.paths.reports_dir / "audit_report.md").exists()
    report = (cfg.paths.reports_dir / "eval_report.md").read_text()
    assert report == full_run(cfg)[2]


def test_outdated_model_is_refused(cfg, tmp_path):
    model, test, _ = full_run(cfg)
    model.save(tmp_path)
    assert (TrainedModel.load(tmp_path, cfg).predict(test) == model.predict(test)).all()
    # Report settings do not shape the model, so changing them must not force a retrain.
    TrainedModel.load(tmp_path, replace(cfg, evaluation=replace(cfg.evaluation, n_worst_routes=3)))
    for changed in (
        replace(cfg, random_seed=7),
        replace(cfg, prediction_horizon_hours=3),
        replace(cfg, split=replace(cfg.split, embargo_hours=0)),
    ):
        with pytest.raises(ValueError, match="different settings"):
            TrainedModel.load(tmp_path, changed)


def test_metrics_on_known_values():
    y = np.array([0, 0, 1, 1])
    metrics = compute_metrics(y, np.array([0.1, 0.6, 0.4, 0.9]), 0.5)
    assert metrics["roc_auc"] == 0.75
    assert metrics["accuracy"] == 0.5
    assert metrics["f1"] == 0.5
    assert metrics["brier"] == pytest.approx((0.01 + 0.36 + 0.36 + 0.01) / 4)
    assert compute_metrics(np.zeros(4), np.full(4, 0.2), 0.5)["roc_auc"] is None
