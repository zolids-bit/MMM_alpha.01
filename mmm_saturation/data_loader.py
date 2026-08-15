"""Validate client CSVs and load Meridian InputData."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from meridian.data import load

from mmm_saturation.config import PipelineConfig

logger = logging.getLogger(__name__)


class DataValidationError(ValueError):
    """Raised when client input does not meet pipeline requirements."""


def validate_client_dataframe(df: pd.DataFrame, config: PipelineConfig) -> None:
    """Ensure the client file has the columns and structure Meridian expects."""
    schema = config.schema
    if not schema.channels:
        raise DataValidationError("Configure at least one media channel.")

    missing = [col for col in schema.required_columns if col not in df.columns]
    if missing:
        raise DataValidationError(
            f"Missing required columns: {missing}. "
            f"Expected columns include: {list(schema.required_columns)}"
        )

    if df[schema.date].isna().any():
        raise DataValidationError(f"Column '{schema.date}' contains null values.")

    if df[schema.kpi].isna().any():
        raise DataValidationError(f"Column '{schema.kpi}' contains null values.")

    for col in schema.media_columns + schema.media_spend_columns:
        if (df[col] < 0).any():
            raise DataValidationError(f"Column '{col}' must be non-negative.")

    unusable_channels = [
        channel.name
        for channel in schema.channels
        if df[channel.spend].sum() == 0 or df[channel.media].nunique(dropna=False) <= 1
    ]
    if unusable_channels:
        raise DataValidationError(
            "Remove zero-spend or zero-variance channels before fitting: "
            f"{unusable_channels}"
        )

    n_geos = df[schema.geo].nunique()
    n_dates = df[schema.date].nunique()
    expected_rows = n_geos * n_dates
    if len(df) != expected_rows:
        raise DataValidationError(
            f"Expected a complete geo x date panel ({expected_rows} rows) but "
            f"found {len(df)} rows. Check for missing weeks or duplicate keys."
        )

    dupes = df.duplicated(subset=[schema.date, schema.geo]).sum()
    if dupes:
        raise DataValidationError(
            f"Found {dupes} duplicate (date, geo) rows. Deduplicate before loading."
        )


def prepare_client_dataframe(df: pd.DataFrame, config: PipelineConfig) -> pd.DataFrame:
    """
    Normalize client data for Meridian ingestion.

    - Parses dates
    - Adds population weights per geo when missing (required for multi-geo models)
    """
    schema = config.schema
    prepared = df.copy()
    prepared[schema.date] = pd.to_datetime(prepared[schema.date]).dt.strftime("%Y-%m-%d")

    if schema.population not in prepared.columns:
        if prepared[schema.geo].nunique() > 1:
            geo_weights = (
                prepared.groupby(schema.geo)[schema.kpi]
                .mean()
                .pipe(lambda s: s / s.sum())
            )
            prepared[schema.population] = prepared[schema.geo].map(geo_weights)
            logger.warning(
                "Column '%s' missing; inferred proportional weights from mean KPI.",
                schema.population,
            )
        else:
            prepared[schema.population] = 1.0

    validate_client_dataframe(prepared, config)
    return prepared


def read_client_csv(csv_path: str | Path, config: PipelineConfig) -> pd.DataFrame:
    """Read and validate a client CSV from disk."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Client data file not found: {path}")
    df = pd.read_csv(path)
    return prepare_client_dataframe(df, config)


def load_meridian_input_data(
    df: pd.DataFrame,
    config: PipelineConfig,
):
    """Build Meridian InputData from a validated client dataframe."""
    schema = config.schema
    coord_to_columns = load.CoordToColumns(
        time=schema.date,
        geo=schema.geo,
        controls=list(schema.controls),
        kpi=schema.kpi,
        population=schema.population,
        media=list(schema.media_columns),
        media_spend=list(schema.media_spend_columns),
    )

    loader = load.DataFrameDataLoader(
        df=df,
        coord_to_columns=coord_to_columns,
        kpi_type=schema.kpi_type,
        media_to_channel=schema.media_to_channel(),
        media_spend_to_channel=schema.media_spend_to_channel(),
    )
    input_data = loader.load()
    logger.info(
        "Meridian InputData loaded: %s geos, %s time periods.",
        len(input_data.geo.values),
        len(input_data.time.values),
    )
    return input_data


def load_meridian_input_data_from_csv(
    csv_path: str | Path,
    config: PipelineConfig,
):
    """Convenience wrapper: read CSV then load InputData."""
    df = read_client_csv(csv_path, config)
    return load_meridian_input_data(df, config)
