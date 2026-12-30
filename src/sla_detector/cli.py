"""Command line entry point: generate, audit, train, evaluate."""

from pathlib import Path
from typing import Annotated

import polars as pl
import typer

from sla_detector.audit.leakage import BLOCKING, audit_failed, audit_features
from sla_detector.audit.report import render_audit, run_audit, verdict
from sla_detector.config import Config, load_config
from sla_detector.data.schema import load_tables
from sla_detector.data.synthetic import generate_tables, write_tables
from sla_detector.features.pipeline import FEATURES, collect_features, drop_unscorable
from sla_detector.models.evaluate import render_evaluation
from sla_detector.models.split import temporal_split
from sla_detector.models.train import TrainedModel, train_model

app = typer.Typer(no_args_is_help=True, help=__doc__)

ConfigPath = Annotated[Path, typer.Option("--config", exists=True, dir_okay=False)]
DEFAULT_CONFIG = Path("configs/baseline.yaml")


def _write_report(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    typer.echo(f"Report: {path}")


def _load_matrix(cfg: Config) -> pl.DataFrame:
    horizon = cfg.prediction_horizon_hours
    tables, excluded = drop_unscorable(load_tables(cfg.paths.raw_dir), horizon)
    for why, count in excluded.items():
        if count:
            typer.echo(f"Left out {count:,} shipments: {why}")
    return collect_features(tables, horizon)


@app.command()
def generate(
    config: ConfigPath = DEFAULT_CONFIG,
    inject_leak: Annotated[
        bool, typer.Option("--inject-leak", help="Write a leaky dataset to paths.leaky_dir.")
    ] = False,
) -> None:
    """Generate the synthetic Parquet tables."""
    cfg = load_config(config)
    out_dir = cfg.paths.leaky_dir if inject_leak else cfg.paths.raw_dir
    tables = generate_tables(cfg, inject_leak)
    write_tables(tables, out_dir)
    for name, table in tables.items():
        typer.echo(f"{out_dir / name}.parquet: {table.height:,} rows")


@app.command()
def audit(
    config: ConfigPath = DEFAULT_CONFIG,
    inject_leak: Annotated[
        bool, typer.Option("--inject-leak", help="Audit the leaky dataset instead.")
    ] = False,
) -> None:
    """Audit leakage and overlap. Exits with 1 if the feature matrix fails."""
    cfg = load_config(config)
    data_dir = cfg.paths.leaky_dir if inject_leak else cfg.paths.raw_dir
    result = run_audit(load_tables(data_dir), cfg)
    typer.echo(f"Source tables: {verdict(result.sources)}")
    typer.echo(f"Feature matrix: {verdict(result.features)}")
    name = "audit_report_leaky.md" if inject_leak else "audit_report.md"
    _write_report(cfg.paths.reports_dir / name, render_audit(result, cfg, str(data_dir)))
    if audit_failed(result.features):
        raise typer.Exit(1)


@app.command()
def train(config: ConfigPath = DEFAULT_CONFIG) -> None:
    """Train the baseline model. Exits with 1, training nothing, if the feature audit fails."""
    cfg = load_config(config)
    matrix = _load_matrix(cfg)
    findings, _ = audit_features(matrix, FEATURES, cfg.audit)
    if audit_failed(findings):
        for f in findings:
            if f.severity in BLOCKING:
                typer.echo(f"{f.severity} {f.check} {f.column}: {f.detail}", err=True)
        typer.echo("Refusing to train: the feature audit failed.", err=True)
        raise typer.Exit(1)
    split = temporal_split(matrix, cfg.split)
    model = train_model(split, cfg)
    model.save(cfg.paths.artifacts_dir)
    typer.echo(
        f"Rows: train {split.train.height:,}, valid {split.valid.height:,}, "
        f"test {split.test.height:,}"
    )
    typer.echo(f"Validation metrics: {model.valid_metrics}")
    typer.echo(f"Model: {cfg.paths.artifacts_dir}")


@app.command()
def evaluate(config: ConfigPath = DEFAULT_CONFIG) -> None:
    """Score the saved model on the test period. Refuses a model trained with other settings."""
    cfg = load_config(config)
    model = TrainedModel.load(cfg.paths.artifacts_dir, cfg)
    matrix = _load_matrix(cfg)
    test = temporal_split(matrix, cfg.split).test
    _write_report(cfg.paths.reports_dir / "eval_report.md", render_evaluation(model, test, cfg))


if __name__ == "__main__":
    app()
