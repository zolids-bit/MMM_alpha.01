"""Channel marginal ROI extraction at historical spend."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from meridian.analysis import analyzer
from meridian.analysis.analyzer import get_central_tendency_and_ci
from meridian.model import model as meridian_model

from mmm_saturation.channel_types import channel_type_by_name
from mmm_saturation.config import PipelineConfig

CONFIDENCE_LEVEL = 0.90
INCREMENTAL_INCREASE = 0.01
NATIONAL_OUTPUT_COLUMNS = (
    "Channel",
    "Channel_Type",
    "mROI_Mean",
    "mROI_CI_Lo_90",
    "mROI_CI_Hi_90",
)


def extract_channel_mroi(
    mmm: meridian_model.Meridian,
    aggregate_geos: bool = True,
) -> pd.DataFrame:
    """Return paid-media and paid-RF next-dollar efficiency."""
    analysis = analyzer.Analyzer(mmm)
    draws = np.asarray(
        analysis.marginal_roi(
            incremental_increase=INCREMENTAL_INCREASE,
            use_posterior=True,
            aggregate_geos=aggregate_geos,
            use_kpi=True,
        )
    )
    channels = [
        str(channel) for channel in mmm.input_data.get_all_paid_channels()
    ]
    channel_types = channel_type_by_name(mmm.input_data)
    summary = get_central_tendency_and_ci(
        draws,
        confidence_level=CONFIDENCE_LEVEL,
    )
    if aggregate_geos:
        return pd.DataFrame(
            {
                "Channel": channels,
                "Channel_Type": [
                    channel_types.get(channel, "Paid Channel")
                    for channel in channels
                ],
                "mROI_Mean": summary[:, 0],
                "mROI_CI_Lo_90": summary[:, 1],
                "mROI_CI_Hi_90": summary[:, 2],
            },
            columns=NATIONAL_OUTPUT_COLUMNS,
        )

    rows = []
    for geo_idx, geo in enumerate(mmm.input_data.geo.values):
        for channel_idx, channel in enumerate(channels):
            rows.append(
                {
                    "Geo": str(geo),
                    "Channel": channel,
                    "Channel_Type": channel_types.get(channel, "Paid Channel"),
                    "mROI_Mean": summary[geo_idx, channel_idx, 0],
                    "mROI_CI_Lo_90": summary[geo_idx, channel_idx, 1],
                    "mROI_CI_Hi_90": summary[geo_idx, channel_idx, 2],
                }
            )
    return pd.DataFrame(rows, columns=("Geo", *NATIONAL_OUTPUT_COLUMNS))


def save_channel_mroi(mroi_df: pd.DataFrame, config: PipelineConfig) -> Path:
    """Save the client-ready channel mROI table."""
    config.output_dir.mkdir(parents=True, exist_ok=True)
    path = config.output_dir / config.mroi_csv
    mroi_df.to_csv(path, index=False)
    return path
