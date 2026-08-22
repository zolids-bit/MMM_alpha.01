"""Channel marginal ROI extraction at historical spend."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from meridian.analysis import analyzer
from meridian.analysis.analyzer import get_central_tendency_and_ci
from meridian.model import model as meridian_model

from mmm_saturation.config import PipelineConfig

CONFIDENCE_LEVEL = 0.90
INCREMENTAL_INCREASE = 0.01
OUTPUT_COLUMNS = (
    "Channel",
    "mROI_Mean",
    "mROI_CI_Lo_90",
    "mROI_CI_Hi_90",
)


def extract_channel_mroi(mmm: meridian_model.Meridian) -> pd.DataFrame:
    """Return paid-media next-dollar efficiency at historical spend."""
    analysis = analyzer.Analyzer(mmm)
    draws = np.asarray(
        analysis.marginal_roi(
            incremental_increase=INCREMENTAL_INCREASE,
            use_posterior=True,
            aggregate_geos=True,
            use_kpi=True,
        )
    )
    channels = [str(channel) for channel in mmm.input_data.media_channel.values]
    summary = get_central_tendency_and_ci(
        draws[..., : len(channels)],
        confidence_level=CONFIDENCE_LEVEL,
    )
    return pd.DataFrame(
        {
            "Channel": channels,
            "mROI_Mean": summary[:, 0],
            "mROI_CI_Lo_90": summary[:, 1],
            "mROI_CI_Hi_90": summary[:, 2],
        },
        columns=OUTPUT_COLUMNS,
    )


def save_channel_mroi(mroi_df: pd.DataFrame, config: PipelineConfig) -> Path:
    """Save the Tableau-ready channel mROI table."""
    config.output_dir.mkdir(parents=True, exist_ok=True)
    path = config.output_dir / config.mroi_csv
    mroi_df.to_csv(path, index=False)
    return path
