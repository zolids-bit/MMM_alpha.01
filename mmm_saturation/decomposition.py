"""Historical baseline and channel contribution extraction."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from meridian.analysis import analyzer
from meridian.model import model as meridian_model

from mmm_saturation.channel_types import channel_type_by_name
from mmm_saturation.config import PipelineConfig

SUMMARY_METRICS = ("mean", "ci_lo", "ci_hi")
CONFIDENCE_LEVEL = 0.90
NATIONAL_OUTPUT_COLUMNS = (
    "Date",
    "Component",
    "Component_Type",
    "Expected_KPI_Contribution_Mean",
    "Expected_KPI_Contribution_CI_Lo_90",
    "Expected_KPI_Contribution_CI_Hi_90",
)


def _posterior_summary_frame(data) -> pd.DataFrame:
    """Convert one posterior xarray summary into a flat dataframe."""
    return (
        data.sel(distribution="posterior", metric=list(SUMMARY_METRICS))
        .to_series()
        .unstack("metric")
        .reset_index()
    )


def extract_historical_kpi_decomposition(
    mmm: meridian_model.Meridian,
    config: PipelineConfig,
    aggregate_geos: bool = True,
) -> pd.DataFrame:
    """
    Return weekly KPI contribution for baseline and every channel.

    Meridian's baseline keeps controls, geo effects, and time effects at their
    observed values while setting treatment variables to their baseline values.
    Paid, organic, RF, and non-media channels are discovered from InputData, so
    adding a channel to the schema requires no changes here.
    """
    analysis = analyzer.Analyzer(mmm)
    channel_names = [str(channel) for channel in mmm.input_data.get_all_channels()]
    channel_types = channel_type_by_name(mmm.input_data)
    non_media_baselines = config.schema.non_media_baseline_values()

    channel_metrics = analysis.summary_metrics(
        aggregate_geos=aggregate_geos,
        aggregate_times=False,
        include_non_paid_channels=True,
        use_kpi=True,
        confidence_level=CONFIDENCE_LEVEL,
        non_media_baseline_values=non_media_baselines,
    )
    channels = _posterior_summary_frame(
        channel_metrics["incremental_outcome"].sel(channel=channel_names),
    ).rename(columns={"geo": "Geo", "time": "Date", "channel": "Component"})
    channels["Component_Type"] = (
        channels["Component"].map(channel_types).fillna("Treatment")
    )

    baseline_metrics = analysis.baseline_summary_metrics(
        aggregate_geos=aggregate_geos,
        aggregate_times=False,
        use_kpi=True,
        confidence_level=CONFIDENCE_LEVEL,
        non_media_baseline_values=non_media_baselines,
    )
    baseline = _posterior_summary_frame(
        baseline_metrics["baseline_outcome"],
    ).rename(columns={"geo": "Geo", "time": "Date"})
    baseline["Component"] = "Baseline"
    baseline["Component_Type"] = "Baseline"

    result = pd.concat([baseline, channels], ignore_index=True).rename(
        columns={
            "mean": "Expected_KPI_Contribution_Mean",
            "ci_lo": "Expected_KPI_Contribution_CI_Lo_90",
            "ci_hi": "Expected_KPI_Contribution_CI_Hi_90",
        }
    )
    order = {"Baseline": 0, **{name: idx + 1 for idx, name in enumerate(channel_names)}}
    result["_order"] = result["Component"].map(order)
    result["Date"] = result["Date"].astype(str)
    output_columns = (
        ("Geo", *NATIONAL_OUTPUT_COLUMNS)
        if not aggregate_geos
        else NATIONAL_OUTPUT_COLUMNS
    )
    sort_columns = ["Date", "_order"]
    if not aggregate_geos:
        sort_columns.insert(0, "Geo")
    return (
        result.sort_values(sort_columns)
        .drop(columns="_order")
        .loc[:, output_columns]
        .reset_index(drop=True)
    )


def save_historical_kpi_decomposition(
    decomposition_df: pd.DataFrame,
    config: PipelineConfig,
) -> Path:
    """Save the client-ready historical decomposition table."""
    config.output_dir.mkdir(parents=True, exist_ok=True)
    path = config.output_dir / config.decomposition_csv
    decomposition_df.to_csv(path, index=False)
    return path
