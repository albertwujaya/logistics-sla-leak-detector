from pathlib import Path

import polars as pl
import pytest
import yaml
from typer.testing import CliRunner

from sla_detector.cli import app
from sla_detector.config import Config, load_config
from sla_detector.data.schema import load_tables
from sla_detector.features.pipeline import collect_features

BASELINE = Path(__file__).parents[1] / "configs" / "baseline.yaml"


def run_cli(*args: str) -> str:
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    return result.output


@pytest.fixture(scope="session")
def config_path(tmp_path_factory) -> Path:
    """The baseline config with fewer shipments and every path in a temp folder."""
    root = tmp_path_factory.mktemp("sla")
    raw = yaml.safe_load(BASELINE.read_text())
    raw["generator"]["n_shipments"] = 3000
    raw["paths"] = {key: str(root / value) for key, value in raw["paths"].items()}
    path = root / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


@pytest.fixture(scope="session")
def cfg(config_path) -> Config:
    return load_config(config_path)


@pytest.fixture(scope="session")
def clean_tables(config_path, cfg) -> dict[str, pl.LazyFrame]:
    run_cli("generate", "--config", str(config_path))
    return load_tables(cfg.paths.raw_dir)


@pytest.fixture(scope="session")
def leaky_tables(config_path, cfg) -> dict[str, pl.LazyFrame]:
    run_cli("generate", "--config", str(config_path), "--inject-leak")
    return load_tables(cfg.paths.leaky_dir)


@pytest.fixture(scope="session")
def matrix(clean_tables, cfg) -> pl.DataFrame:
    return collect_features(clean_tables, cfg.prediction_horizon_hours)
