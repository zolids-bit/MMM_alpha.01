"""Extract Hill parameters and saturation curve tables."""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from meridian.analysis.analyzer import get_central_tendency_and_ci
from meridian.model import model as meridian_model

from mmm_saturation.channel_types import (
    CHANNEL_FAMILIES,
    channel_type_by_name,
    coordinate_values,
)
from mmm_saturation.config import PipelineConfig

logger = logging.getLogger(__name__)

RESPONSE_COLUMNS = (
    "Channel",
    "Channel_Type",
    "Spend_Level",
    "Spend_Amount",
    "Expected_KPI_Response_P05",
    "Expected_KPI_Response_P50",
    "Expected_KPI_Response_P95",
)


def extract_hill_posterior_parameters(mmm: meridian_model.Meridian) -> pd.DataFrame:
    """Return Hill parameters for paid, RF, organic, and organic-RF channels."""
    posterior = mmm.inference_data.posterior
    records: list[dict[str, object]] = []
    suffix_by_coordinate = {
        "media_channel": "m",
        "rf_channel": "rf",
        "organic_media_channel": "om",
        "organic_rf_channel": "orf",
    }
    n_channels = 0
    for coordinate, channel_type in CHANNEL_FAMILIES:
        suffix = suffix_by_coordinate.get(coordinate)
        channels = coordinate_values(mmm.input_data, coordinate)
        if suffix is None or not channels:
            continue
        n_channels += len(channels)
        for param_name, label in (
            (f"ec_{suffix}", "ec_half_saturation"),
            (f"slope_{suffix}", "slope_shape"),
        ):
            if param_name not in posterior:
                continue
            param_values = posterior[param_name].values
            summary = get_central_tendency_and_ci(
                param_values, confidence_level=0.90
            )
            for channel_idx, channel in enumerate(channels):
                channel_samples = param_values[:, :, channel_idx].reshape(-1)
                records.append(
                    {
                        "Channel": channel,
                        "Channel_Type": channel_type,
                        "Parameter": label,
                        "Posterior_Mean": float(summary[channel_idx, 0]),
                        "Posterior_P05": float(
                            np.quantile(channel_samples, 0.05)
                        ),
                        "Posterior_P50": float(
                            np.quantile(channel_samples, 0.50)
                        ),
                        "Posterior_P95": float(
                            np.quantile(channel_samples, 0.95)
                        ),
                        "Posterior_CI_Lo_90": float(summary[channel_idx, 1]),
                        "Posterior_CI_Hi_90": float(summary[channel_idx, 2]),
                    }
                )

    logger.info("Extracted Hill parameters for %s channels.", n_channels)
    return pd.DataFrame(records)


def extract_saturation_response_curves(
    mmm: meridian_model.Meridian,
    spend_multipliers: Sequence[float],
    aggregate_geos: bool = True,
) -> pd.DataFrame:
    """
    Build saturation curve table: incremental KPI vs spend.

    Uses Meridian ``Analyzer.response_curves`` once. Columns:
      Channel, Spend_Level, Spend_Amount,
      Expected_KPI_Response_P05, Expected_KPI_Response_P50, Expected_KPI_Response_P95

    Note: Meridian ``response_curves`` returns mean / CI_lo / CI_hi at
    confidence_level=0.90. We store them as P05 / P50 / P95 for a flat CSV
    schema, but P50 is the posterior **mean**, not the median.
    """
    from meridian.analysis.analyzer import Analyzer

    analysis = Analyzer(mmm)
    multipliers = list(spend_multipliers)
    channel_types = channel_type_by_name(mmm.input_data)
    selected_geos = (
        [None]
        if aggregate_geos
        else [[str(geo)] for geo in mmm.input_data.geo.values]
    )
    frames = []

    # Meridian loops spend multipliers internally; TF logs noisy retracing
    # messages. Harmless — temporarily raise the TF logger level for this call.
    tf_logger = logging.getLogger("tensorflow")
    previous_level = tf_logger.level
    tf_logger.setLevel(logging.ERROR)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            for selected_geo in selected_geos:
                # Meridian 1.7 response_curves has no aggregate_geos argument.
                # Selecting one geo per call is the supported geo-level path.
                response_ds = analysis.response_curves(
                    spend_multipliers=multipliers,
                    use_posterior=True,
                    selected_geos=selected_geo,
                    use_kpi=True,
                    confidence_level=0.90,
                )
                spend_dim = response_ds["spend"].dims[0]
                frame = (
                    response_ds[["spend", "incremental_outcome"]]
                    .to_dataframe()
                    .reset_index()
                    .pivot(
                        index=[spend_dim, "channel", "spend"],
                        columns="metric",
                        values="incremental_outcome",
                    )
                    .reset_index()
                    .rename(
                        columns={
                            spend_dim: "Spend_Level",
                            "channel": "Channel",
                            "spend": "Spend_Amount",
                            "ci_lo": "Expected_KPI_Response_P05",
                            "mean": "Expected_KPI_Response_P50",
                            "ci_hi": "Expected_KPI_Response_P95",
                        }
                    )
                )
                frame.columns.name = None
                frame.insert(
                    1,
                    "Channel_Type",
                    frame["Channel"].map(channel_types).fillna("Paid Channel"),
                )
                if selected_geo is not None:
                    frame.insert(0, "Geo", selected_geo[0])
                frames.append(frame)
    finally:
        tf_logger.setLevel(previous_level)

    output_columns = (
        ("Geo", *RESPONSE_COLUMNS) if not aggregate_geos else RESPONSE_COLUMNS
    )
    df = pd.concat(frames, ignore_index=True).loc[:, output_columns]
    logger.info("Built saturation curve table (%s rows).", len(df))
    return df


def save_saturation_outputs(
    response_curves_df: pd.DataFrame,
    hill_params_df: pd.DataFrame,
    config: PipelineConfig,
) -> dict[str, Path]:
    """Write CSV files for reporting."""
    config.output_dir.mkdir(parents=True, exist_ok=True)

    response_path = config.output_dir / config.response_curves_csv
    hill_path = config.output_dir / config.hill_params_csv

    response_curves_df.to_csv(response_path, index=False)
    hill_params_df.to_csv(hill_path, index=False)

    logger.info("Saved saturation curves -> %s", response_path)
    logger.info("Saved Hill parameters -> %s", hill_path)
    return {
        "response_curves_path": response_path,
        "hill_parameters_path": hill_path,
    }
