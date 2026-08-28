"""Flat numeric tables behind Meridian's fitted-media visualizations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from meridian import constants
from meridian.analysis import analyzer
from meridian.model import model as meridian_model

from mmm_saturation.channel_types import channel_type_by_name
from mmm_saturation.config import PipelineConfig

CONFIDENCE_LEVEL = 0.90
SUMMARY_METRICS = ("mean", "ci_lo", "ci_hi")
ADSTOCK_FAMILIES = (
    ("alpha_m", "media_channel", "Paid Media"),
    ("alpha_rf", "rf_channel", "Paid RF"),
    ("alpha_om", "organic_media_channel", "Organic Media"),
    ("alpha_orf", "organic_rf_channel", "Organic RF"),
)
HILL_INPUTS = (
    ("media_channel", "media"),
    ("rf_channel", "frequency"),
    ("organic_media_channel", "organic_media"),
    ("organic_rf_channel", "organic_frequency"),
)


def _posterior_frame(
    dataset,
    variable: str,
    renamed_metrics: dict[str, str],
) -> pd.DataFrame:
    """Flatten posterior summary metrics while retaining channel/geo keys."""
    if variable not in dataset:
        return pd.DataFrame()
    data = dataset[variable]
    if "distribution" in data.dims:
        data = data.sel(distribution="posterior")
    if "metric" not in data.dims:
        output_name = next(iter(renamed_metrics.values()))
        return data.to_series().rename(output_name).reset_index()
    metrics = [metric for metric in renamed_metrics if metric in data.metric.values]
    long = data.sel(metric=metrics).to_dataframe(name="_value").reset_index()
    index_columns = [dimension for dimension in data.dims if dimension != "metric"]
    if index_columns:
        frame = long.pivot(
            index=index_columns,
            columns="metric",
            values="_value",
        ).reset_index()
    else:
        frame = (
            long.set_index("metric")["_value"].to_frame().T.reset_index(drop=True)
        )
    frame.columns.name = None
    return frame.rename(columns=renamed_metrics)


def _value_frame(dataset, variable: str, output_name: str) -> pd.DataFrame:
    if variable not in dataset:
        return pd.DataFrame()
    return dataset[variable].to_series().rename(output_name).reset_index()


def _merge_metrics(base: pd.DataFrame, metrics: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty:
        return base
    keys = [key for key in ("geo", "channel") if key in base and key in metrics]
    if not keys:
        for column in metrics.columns:
            if column not in base:
                base[column] = metrics.iloc[0][column]
        return base
    return base.merge(metrics, on=keys, how="left")


def extract_channel_period_summary(
    mmm: meridian_model.Meridian,
    config: PipelineConfig,
) -> pd.DataFrame:
    """Return full-window contribution and efficiency metrics by channel."""
    analysis = analyzer.Analyzer(mmm)
    common = {
        "aggregate_geos": config.aggregate_geos,
        "aggregate_times": True,
        "use_kpi": True,
        "confidence_level": CONFIDENCE_LEVEL,
    }
    all_metrics = analysis.summary_metrics(
        include_non_paid_channels=True,
        non_media_baseline_values=config.schema.non_media_baseline_values(),
        **common,
    )
    paid_metrics = analysis.summary_metrics(
        include_non_paid_channels=False,
        **common,
    )
    baseline_metrics = analysis.baseline_summary_metrics(
        non_media_baseline_values=config.schema.non_media_baseline_values(),
        **common,
    )

    result = _posterior_frame(
        all_metrics,
        "incremental_outcome",
        {
            "mean": "Incremental_KPI_Mean",
            "ci_lo": "Incremental_KPI_CI_Lo_90",
            "ci_hi": "Incremental_KPI_CI_Hi_90",
        },
    )
    total_rows = result["channel"].eq(constants.ALL_CHANNELS)
    result = result.loc[~total_rows].copy()
    result = _merge_metrics(
        result,
        _posterior_frame(
            all_metrics,
            "pct_of_contribution",
            {"mean": "Pct_of_Total_KPI"},
        ).loc[lambda frame: frame["channel"].ne(constants.ALL_CHANNELS)],
    )
    result = _merge_metrics(
        result,
        _posterior_frame(
            all_metrics,
            "effectiveness",
            {"mean": "Effectiveness_Mean"},
        ).loc[lambda frame: frame["channel"].ne(constants.ALL_CHANNELS)],
    )

    baseline = _posterior_frame(
        baseline_metrics,
        "baseline_outcome",
        {
            "mean": "Incremental_KPI_Mean",
            "ci_lo": "Incremental_KPI_CI_Lo_90",
            "ci_hi": "Incremental_KPI_CI_Hi_90",
        },
    )
    baseline["channel"] = "Baseline"
    total_pct = _posterior_frame(
        all_metrics,
        "pct_of_contribution",
        {"mean": "Pct_of_Total_KPI"},
    ).loc[lambda frame: frame["channel"].eq(constants.ALL_CHANNELS)]
    total_pct = total_pct.drop(columns="channel")
    total_pct["Pct_of_Total_KPI"] = 100 - total_pct["Pct_of_Total_KPI"]
    baseline = _merge_metrics(baseline, total_pct)
    result = pd.concat([baseline, result], ignore_index=True, sort=False)

    for variable, output_name in (
        ("spend", "Spend"),
        ("pct_of_spend", "Pct_of_Spend"),
        ("impressions", "Media_Units"),
    ):
        values = _value_frame(paid_metrics, variable, output_name)
        if not values.empty:
            values = values.loc[values["channel"].ne(constants.ALL_CHANNELS)]
        result = _merge_metrics(result, values)
    for variable, names in (
        (
            "roi",
            {
                "mean": "ROI_Mean",
                "ci_lo": "ROI_CI_Lo_90",
                "ci_hi": "ROI_CI_Hi_90",
            },
        ),
        (
            "mroi",
            {
                "mean": "mROI_Mean",
                "ci_lo": "mROI_CI_Lo_90",
                "ci_hi": "mROI_CI_Hi_90",
            },
        ),
        (
            "cpik",
            {
                "mean": "CPIK_Mean",
                "ci_lo": "CPIK_CI_Lo_90",
                "ci_hi": "CPIK_CI_Hi_90",
            },
        ),
    ):
        values = _posterior_frame(paid_metrics, variable, names)
        if not values.empty:
            values = values.loc[values["channel"].ne(constants.ALL_CHANNELS)]
        result = _merge_metrics(result, values)

    paid_increment = _posterior_frame(
        paid_metrics,
        "incremental_outcome",
        {"mean": "_Paid_Increment"},
    )
    paid_total = paid_increment.loc[
        paid_increment["channel"].eq(constants.ALL_CHANNELS)
    ].drop(columns="channel")
    paid_total = paid_total.rename(columns={"_Paid_Increment": "_Paid_Total"})
    paid_increment = paid_increment.loc[
        paid_increment["channel"].ne(constants.ALL_CHANNELS)
    ]
    paid_increment = _merge_metrics(paid_increment, paid_total)
    paid_increment["Pct_of_Incremental_KPI"] = (
        paid_increment["_Paid_Increment"]
        .div(paid_increment["_Paid_Total"])
        .mul(100)
        .where(paid_increment["_Paid_Total"].ne(0))
    )
    result = _merge_metrics(
        result,
        paid_increment.loc[
            :,
            [
                *(["geo"] if "geo" in paid_increment else []),
                "channel",
                "Pct_of_Incremental_KPI",
            ],
        ],
    )

    channel_types = channel_type_by_name(mmm.input_data)
    result["Channel_Type"] = result["channel"].map(channel_types).fillna("Baseline")
    result["Spend"] = result["Spend"].fillna(0.0)
    result.loc[
        result["Channel_Type"].isin(["Non-Media", "Baseline"]),
        "Effectiveness_Mean",
    ] = np.nan

    result = result.rename(columns={"geo": "Geo", "channel": "Channel"})
    output_columns = [
        *(["Geo"] if "Geo" in result else []),
        "Channel",
        "Channel_Type",
        "Spend",
        "Pct_of_Spend",
        "Incremental_KPI_Mean",
        "Incremental_KPI_CI_Lo_90",
        "Incremental_KPI_CI_Hi_90",
        "Pct_of_Incremental_KPI",
        "Pct_of_Total_KPI",
        "ROI_Mean",
        "ROI_CI_Lo_90",
        "ROI_CI_Hi_90",
        "mROI_Mean",
        "mROI_CI_Lo_90",
        "mROI_CI_Hi_90",
        "CPIK_Mean",
        "CPIK_CI_Lo_90",
        "CPIK_CI_Hi_90",
        "Effectiveness_Mean",
        "Media_Units",
    ]
    for column in output_columns:
        if column not in result:
            result[column] = np.nan
    order = {
        "Baseline": 0,
        **{
            str(channel): index + 1
            for index, channel in enumerate(mmm.input_data.get_all_channels())
        },
    }
    result["_order"] = result["Channel"].map(order)
    sort_columns = [*(["Geo"] if "Geo" in result else []), "_order"]
    return (
        result.sort_values(sort_columns)
        .drop(columns="_order")
        .loc[:, output_columns]
        .reset_index(drop=True)
    )


def extract_adstock_decay(
    mmm: meridian_model.Meridian,
    config: PipelineConfig,
) -> pd.DataFrame:
    """Return prior/posterior geometric decay at integer lags."""
    rows: dict[tuple[str, str, int], dict[str, float | int | str]] = {}
    lower = (1 - CONFIDENCE_LEVEL) / 2
    for distribution_name in ("prior", "posterior"):
        distribution = getattr(mmm.inference_data, distribution_name)
        prefix = distribution_name.title()
        for parameter, coordinate, channel_type in ADSTOCK_FAMILIES:
            if parameter not in distribution:
                continue
            for channel in getattr(mmm.input_data, coordinate).values:
                alpha = np.asarray(
                    distribution[parameter].sel({coordinate: channel}).values
                ).reshape(-1)
                for lag in range(config.max_lag + 1):
                    weights = np.power(alpha, lag)
                    row = rows.setdefault(
                        (str(channel), channel_type, lag),
                        {
                            "Channel": str(channel),
                            "Channel_Type": channel_type,
                            "Lag": lag,
                        },
                    )
                    row[f"{prefix}_Mean"] = float(np.mean(weights))
                    row[f"{prefix}_CI_Lo_90"] = float(np.quantile(weights, lower))
                    row[f"{prefix}_CI_Hi_90"] = float(
                        np.quantile(weights, 1 - lower)
                    )
    columns = [
        "Channel",
        "Channel_Type",
        "Lag",
        "Prior_Mean",
        "Prior_CI_Lo_90",
        "Prior_CI_Hi_90",
        "Posterior_Mean",
        "Posterior_CI_Lo_90",
        "Posterior_CI_Hi_90",
    ]
    return pd.DataFrame(rows.values()).reindex(columns=columns).sort_values(
        ["Channel_Type", "Channel", "Lag"],
        ignore_index=True,
    )


def _observation_count(input_data, channel: str) -> int:
    for coordinate, field in HILL_INPUTS:
        coordinate_values = getattr(input_data, coordinate, None)
        if coordinate_values is None or channel not in coordinate_values.values:
            continue
        data = getattr(input_data, field)
        selected = data.sel({coordinate: channel})
        return int(np.count_nonzero(pd.notna(np.asarray(selected.values))))
    raise ValueError(f"Cannot find observed Hill input for channel {channel!r}.")


def extract_hill_tables(
    mmm: meridian_model.Meridian,
    n_bins: int = 25,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return posterior Hill curves and observed-input histogram counts."""
    raw = analyzer.Analyzer(mmm).hill_curves(
        confidence_level=CONFIDENCE_LEVEL,
        n_bins=n_bins,
    )
    channel_types = channel_type_by_name(mmm.input_data)

    curves = raw.loc[
        raw["media_units"].notna() & raw["distribution"].eq("posterior"),
        ["channel", "media_units", "mean", "ci_lo", "ci_hi"],
    ].copy()
    curves["Channel_Type"] = curves["channel"].map(channel_types)
    curves = curves.rename(
        columns={
            "channel": "Channel",
            "media_units": "Media_Units",
            "mean": "Hill_Mean",
            "ci_lo": "Hill_CI_Lo_90",
            "ci_hi": "Hill_CI_Hi_90",
        }
    ).loc[
        :,
        [
            "Channel",
            "Channel_Type",
            "Media_Units",
            "Hill_Mean",
            "Hill_CI_Lo_90",
            "Hill_CI_Hi_90",
        ],
    ]

    histogram = raw.loc[
        raw["start_interval_histogram"].notna(),
        [
            "channel",
            "count_histogram",
            "start_interval_histogram",
            "end_interval_histogram",
        ],
    ].copy()
    histogram["Channel_Type"] = histogram["channel"].map(channel_types)
    histogram["Bin_Left"] = histogram["start_interval_histogram"]
    histogram["Bin_Right"] = histogram["end_interval_histogram"]
    histogram["Bin_Mid"] = (histogram["Bin_Left"] + histogram["Bin_Right"]) / 2
    counts = []
    shares = []
    for channel, density, left, right in histogram[
        [
            "channel",
            "count_histogram",
            "start_interval_histogram",
            "end_interval_histogram",
        ]
    ].itertuples(index=False, name=None):
        n_observations = _observation_count(mmm.input_data, str(channel))
        count = int(round(float(density) * float(right - left) * n_observations))
        counts.append(count)
        shares.append(count / n_observations if n_observations else np.nan)
    histogram["Count"] = counts
    histogram["Share"] = shares
    histogram = histogram.rename(columns={"channel": "Channel"}).loc[
        :,
        [
            "Channel",
            "Channel_Type",
            "Bin_Left",
            "Bin_Right",
            "Bin_Mid",
            "Count",
            "Share",
        ],
    ]
    return curves.reset_index(drop=True), histogram.reset_index(drop=True)


def save_media_visualization_tables(
    channel_period_summary: pd.DataFrame,
    adstock_decay: pd.DataFrame,
    hill_curves: pd.DataFrame,
    hill_media_histogram: pd.DataFrame,
    config: PipelineConfig,
) -> dict[str, Path]:
    """Write fitted-media visualization tables to configured CSV paths."""
    config.output_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "channel_period_summary_path": (
            channel_period_summary,
            config.channel_period_summary_csv,
        ),
        "adstock_decay_path": (adstock_decay, config.adstock_decay_csv),
        "hill_curves_path": (hill_curves, config.hill_curves_csv),
        "hill_media_histogram_path": (
            hill_media_histogram,
            config.hill_media_histogram_csv,
        ),
    }
    paths = {}
    for key, (table, filename) in tables.items():
        path = config.output_dir / filename
        table.to_csv(path, index=False)
        paths[key] = path
    return paths
