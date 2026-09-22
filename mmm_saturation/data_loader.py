"""Validate client CSVs and load Meridian InputData."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from meridian.data import load

from mmm_saturation.config import DataValidationError, PipelineConfig

logger = logging.getLogger(__name__)


def _optional_columns(columns: tuple[str, ...]) -> list[str] | None:
    """Return loader-ready columns, using ``None`` for an absent family."""
    return list(columns) or None


def _optional_mapping(mapping: dict[str, str]) -> dict[str, str] | None:
    """Return a loader mapping only when its channel family is configured."""
    return mapping or None


def _validate_schema_mappings(df: pd.DataFrame, config: PipelineConfig) -> None:
    """Reject ambiguous channel labels or column remaps before Meridian does."""
    schema = config.schema
    names = [channel.name for channel in schema.all_channels]
    duplicate_names = sorted({name for name in names if names.count(name) > 1})
    if duplicate_names:
        raise DataValidationError(
            f"Channel names must be unique across all families: {duplicate_names}"
        )

    treatment_columns = (
        *schema.media_columns,
        *schema.media_spend_columns,
        *schema.rf_reach_columns,
        *schema.rf_frequency_columns,
        *schema.rf_spend_columns,
        *schema.organic_media_columns,
        *schema.organic_rf_reach_columns,
        *schema.organic_rf_frequency_columns,
        *schema.non_media_columns,
    )
    duplicate_columns = sorted(
        {column for column in treatment_columns if treatment_columns.count(column) > 1}
    )
    if duplicate_columns:
        raise DataValidationError(
            "A source column cannot serve multiple treatment roles: "
            f"{duplicate_columns}"
        )

    collisions = sorted(
        target
        for source, target in schema.loader_rename_map().items()
        if target != source and target in df.columns
    )
    if collisions:
        raise DataValidationError(
            "Organic/non-media display names collide with existing columns: "
            f"{collisions}"
        )


def validate_client_dataframe(df: pd.DataFrame, config: PipelineConfig) -> None:
    """Ensure the client file has the columns and structure Meridian expects."""
    schema = config.schema
    if not (schema.channels or schema.rf_channels):
        raise DataValidationError(
            "Configure at least one paid media or paid RF channel; Meridian "
            "does not support an organic/non-media-only model."
        )
    schema.non_media_baseline_values()
    _validate_schema_mappings(df, config)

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

    if schema.revenue_per_kpi and df[schema.revenue_per_kpi].isna().any():
        raise DataValidationError(
            f"Column '{schema.revenue_per_kpi}' contains null values."
        )

    non_negative_columns = (
        *schema.media_columns,
        *schema.media_spend_columns,
        *schema.rf_reach_columns,
        *schema.rf_frequency_columns,
        *schema.rf_spend_columns,
        *schema.organic_media_columns,
        *schema.organic_rf_reach_columns,
        *schema.organic_rf_frequency_columns,
    )
    for col in non_negative_columns:
        if (df[col] < 0).any():
            raise DataValidationError(f"Column '{col}' must be non-negative.")

    unusable_channels = []
    unusable_channels.extend(
        channel.name
        for channel in schema.channels
        if df[channel.spend].sum() == 0
        or df[channel.media].nunique(dropna=False) <= 1
    )
    unusable_channels.extend(
        channel.name
        for channel in schema.rf_channels
        if df[channel.spend].sum() == 0
        or (df[channel.reach] * df[channel.frequency]).nunique(dropna=False) <= 1
    )
    unusable_channels.extend(
        channel.name
        for channel in schema.organic_channels
        if df[channel.media].nunique(dropna=False) <= 1
    )
    unusable_channels.extend(
        channel.name
        for channel in schema.organic_rf_channels
        if (df[channel.reach] * df[channel.frequency]).nunique(dropna=False) <= 1
    )
    unusable_channels.extend(
        channel.name
        for channel in schema.non_media_channels
        if df[channel.media].nunique(dropna=False) <= 1
    )
    if unusable_channels:
        raise DataValidationError(
            "Remove zero-spend or zero-variance treatment channels before fitting: "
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
    """Build Meridian InputData for every configured treatment family.

    Meridian's dataframe loader maps paid media and RF display names directly.
    It has no corresponding mapping arguments for organic media or non-media,
    so those source columns are renamed on a temporary dataframe before load.
    """
    schema = config.schema
    validate_client_dataframe(df, config)
    loader_df = df.rename(columns=schema.loader_rename_map())
    coord_kwargs = dict(
        time=schema.date,
        geo=schema.geo,
        controls=_optional_columns(schema.controls),
        kpi=schema.kpi,
        population=schema.population,
        media=_optional_columns(schema.media_columns),
        media_spend=_optional_columns(schema.media_spend_columns),
        reach=_optional_columns(schema.rf_reach_columns),
        frequency=_optional_columns(schema.rf_frequency_columns),
        rf_spend=_optional_columns(schema.rf_spend_columns),
        organic_media=(
            [channel.name for channel in schema.organic_channels] or None
        ),
        organic_reach=_optional_columns(schema.organic_rf_reach_columns),
        organic_frequency=_optional_columns(schema.organic_rf_frequency_columns),
        non_media_treatments=(
            [channel.name for channel in schema.non_media_channels] or None
        ),
    )
    if schema.kpi_type == "non_revenue" and schema.revenue_per_kpi:
        coord_kwargs["revenue_per_kpi"] = schema.revenue_per_kpi
    coord_to_columns = load.CoordToColumns(**coord_kwargs)

    loader = load.DataFrameDataLoader(
        df=loader_df,
        coord_to_columns=coord_to_columns,
        kpi_type=schema.kpi_type,
        media_to_channel=_optional_mapping(schema.media_to_channel()),
        media_spend_to_channel=_optional_mapping(schema.media_spend_to_channel()),
        reach_to_channel=_optional_mapping(schema.reach_to_channel()),
        frequency_to_channel=_optional_mapping(schema.frequency_to_channel()),
        rf_spend_to_channel=_optional_mapping(schema.rf_spend_to_channel()),
        organic_reach_to_channel=_optional_mapping(
            schema.organic_reach_to_channel()
        ),
        organic_frequency_to_channel=_optional_mapping(
            schema.organic_frequency_to_channel()
        ),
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
