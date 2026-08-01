"""Extract Hill parameters and Tableau-ready saturation curve tables."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from meridian.analysis.analyzer import Analyzer, get_central_tendency_and_ci
from meridian.model import model as meridian_model

from mmm_saturation.config import PipelineConfig

logger = logging.getLogger(__name__)


def extract_hill_posterior_parameters(mmm: meridian_model.Meridian) -> pd.DataFrame:
    """
    Posterior Hill parameters per channel.

    Meridian naming:
      - ec_m      : half-saturation point
      - slope_m   : Hill shape parameter
    """
    posterior = mmm.inference_data.posterior
    channels = list(mmm.input_data.media_channel.values)

    records: list[dict[str, object]] = []
    for param_name, label in (("ec_m", "ec_half_saturation"), ("slope_m", "slope_shape")):
        param_values = posterior[param_name].values
        summary = get_central_tendency_and_ci(param_values, confidence_level=0.90)
        for ch_idx, channel in enumerate(channels):
            channel_samples = param_values[:, :, ch_idx].reshape(-1)
            records.append(
                {
                    "Channel": channel,
                    "Parameter": label,
                    "Posterior_Mean": float(summary[ch_idx, 0]),
                    "Posterior_P05": float(np.quantile(channel_samples, 0.05)),
                    "Posterior_P50": float(np.quantile(channel_samples, 0.50)),
                    "Posterior_P95": float(np.quantile(channel_samples, 0.95)),
                    "Posterior_CI_Lo_90": float(summary[ch_idx, 1]),
                    "Posterior_CI_Hi_90": float(summary[ch_idx, 2]),
                }
            )

    logger.info("Extracted Hill parameters for %s channels.", len(channels))
    return pd.DataFrame(records)


def extract_saturation_response_curves(
    mmm: meridian_model.Meridian,
    spend_multipliers: Sequence[float],
) -> pd.DataFrame:
    """
    Build saturation curve table for Tableau.

    Output columns:
      Channel, Spend_Level, Spend_Amount,
      Expected_KPI_Response_P05, Expected_KPI_Response_P50, Expected_KPI_Response_P95
    """
    analyzer = Analyzer(mmm)
    multipliers = list(spend_multipliers)

    response_ds = analyzer.response_curves(
        spend_multipliers=multipliers,
        use_posterior=True,
        use_kpi=True,
        confidence_level=0.90,
    )

    channels = list(response_ds.coords["channel"].values)
    rows: list[dict[str, object]] = []

    for mult_idx, multiplier in enumerate(multipliers):
        for ch_idx, channel in enumerate(channels):
            spend_amount = float(response_ds["spend"].values[mult_idx, ch_idx])
            inc = response_ds["incremental_outcome"].values[mult_idx, ch_idx, :]
            rows.append(
                {
                    "Channel": channel,
                    "Spend_Level": multiplier,
                    "Spend_Amount": spend_amount,
                    "Expected_KPI_Response_P05": float(inc[1]),
                    "Expected_KPI_Response_P50": float(inc[0]),
                    "Expected_KPI_Response_P95": float(inc[2]),
                }
            )

    df = pd.DataFrame(rows)
    df = _refine_posterior_quantiles(analyzer, df, multipliers, channels)
    logger.info("Built saturation curve table (%s rows).", len(df))
    return df


def _refine_posterior_quantiles(
    analyzer: Analyzer,
    curve_df: pd.DataFrame,
    multipliers: Sequence[float],
    channels: Sequence[str],
) -> pd.DataFrame:
    """Recompute P05/P50/P95 from posterior draws at key spend levels."""
    refined = curve_df.copy()

    for multiplier in multipliers:
        if multiplier == 0.0:
            continue

        inc_tensor = analyzer.incremental_outcome(
            use_posterior=True,
            scaling_factor0=0.0,
            scaling_factor1=multiplier,
            aggregate_geos=True,
            aggregate_times=True,
            inverse_transform_outcome=True,
            use_kpi=True,
            include_non_paid_channels=False,
        )
        flat = np.asarray(inc_tensor).reshape(-1, np.asarray(inc_tensor).shape[-1])

        for ch_idx, channel in enumerate(channels):
            samples = flat[:, ch_idx]
            mask = (refined["Channel"] == channel) & (refined["Spend_Level"] == multiplier)
            refined.loc[mask, "Expected_KPI_Response_P05"] = np.quantile(samples, 0.05)
            refined.loc[mask, "Expected_KPI_Response_P50"] = np.quantile(samples, 0.50)
            refined.loc[mask, "Expected_KPI_Response_P95"] = np.quantile(samples, 0.95)

    return refined


def save_saturation_outputs(
    response_curves_df: pd.DataFrame,
    hill_params_df: pd.DataFrame,
    config: PipelineConfig,
) -> dict[str, Path]:
    """Write Tableau-ready CSV files."""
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
