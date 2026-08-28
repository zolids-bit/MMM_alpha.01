"""Fixed-budget channel allocation using Meridian's optimizer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from meridian.analysis import optimizer
from meridian.model import model as meridian_model

from mmm_saturation.channel_types import channel_type_by_name
from mmm_saturation.config import PipelineConfig

DEFAULT_SPEND_CONSTRAINT = 0.30
OUTPUT_COLUMNS = (
    "Optimization_Period",
    "Start_Date",
    "End_Date",
    "Target_Geo",
    "Channel",
    "Channel_Type",
    "Historical_Spend",
    "Optimal_Spend",
    "Spend_Change_Pct",
    "Historical_Expected_KPI",
    "Optimal_Expected_KPI",
    "KPI_Lift_Pct",
)
CHANNEL_OUTPUT_COLUMNS = (
    "Optimization_Period",
    "Start_Date",
    "End_Date",
    "Target_Geo",
    "Channel",
    "Channel_Type",
    "Spend_Current",
    "Spend_Optimized",
    "Spend_Delta",
    "Pct_Budget_Current",
    "Pct_Budget_Optimized",
    "Incremental_KPI_Current",
    "Incremental_KPI_Optimized",
    "Incremental_KPI_Delta",
    "Constraint_Min_Spend",
    "Constraint_Max_Spend",
)
CURVE_OUTPUT_COLUMNS = (
    "Optimization_Period",
    "Start_Date",
    "End_Date",
    "Target_Geo",
    "Channel",
    "Channel_Type",
    "Spend_Multiplier",
    "Spend_Amount",
    "Expected_KPI_Mean",
    "Expected_KPI_CI_Lo_90",
    "Expected_KPI_CI_Hi_90",
    "Is_Curve_Point",
    "Is_Current",
    "Is_Optimized",
    "Constraint_Min_Spend",
    "Constraint_Max_Spend",
    "Constraint_Min_Multiplier",
    "Constraint_Max_Multiplier",
    "Within_Constraint",
)


def _optimization_windows(
    mmm: meridian_model.Meridian,
    target_dates: tuple[str, ...] | None,
) -> list[tuple[str, str, str]]:
    """Return full-history or contiguous calendar-month windows."""
    model_dates = tuple(
        pd.Timestamp(date).strftime("%Y-%m-%d") for date in mmm.input_data.time.values
    )
    if not target_dates:
        return [("Full History", model_dates[0], model_dates[-1])]
    try:
        requested = set(pd.Timestamp(date).strftime("%Y-%m-%d") for date in target_dates)
    except (TypeError, ValueError) as error:
        raise ValueError("Optimization target_dates must be valid date strings.") from error
    unknown = sorted(requested.difference(model_dates))
    if unknown:
        raise ValueError(f"Optimization target_dates are not in model data: {unknown}")

    windows = []
    for month in sorted({date[:7] for date in requested}):
        month_dates = [date for date in model_dates if date.startswith(month)]
        selected = {date for date in requested if date.startswith(month)}
        start_idx = month_dates.index(min(selected))
        end_idx = month_dates.index(max(selected))
        if set(month_dates[start_idx : end_idx + 1]) != selected:
            raise ValueError(
                f"Optimization target_dates for {month} must be contiguous model periods."
            )
        windows.append((month, month_dates[start_idx], month_dates[end_idx]))
    return windows


def _selected_geos(
    mmm: meridian_model.Meridian,
    target_geo: str | None,
) -> list[str] | None:
    """Validate and format Meridian's optional geo selector."""
    if target_geo is None:
        return None
    geos = [str(geo) for geo in mmm.input_data.geo.values]
    if target_geo not in geos:
        raise ValueError(f"Optimization target_geo {target_geo!r} is not in {geos}.")
    return [target_geo]


def _spend_constraints(
    mmm: meridian_model.Meridian,
    locked_channels: tuple[str, ...],
) -> tuple[list[float], list[float]] | None:
    """Return channel-ordered bounds, with zero movement for locked channels."""
    if not locked_channels:
        return None
    channels = [str(channel) for channel in mmm.input_data.get_all_paid_channels()]
    unknown = sorted(set(locked_channels).difference(channels))
    if unknown:
        raise ValueError(f"Optimization locked_channels are not paid channels: {unknown}")
    bounds = [
        0.0 if channel in locked_channels else DEFAULT_SPEND_CONSTRAINT
        for channel in channels
    ]
    return bounds, bounds.copy()


def _mean_values(dataset, variable: str):
    """Return a one-dimensional channel vector from an optimizer metric."""
    values = dataset[variable]
    return values.sel(metric="mean").values if "metric" in values.dims else values.values


def _allocation_frame(
    results,
    period: str,
    start: str,
    end: str,
    geo: str,
    channel_types: dict[str, str],
) -> pd.DataFrame:
    """Flatten one Meridian optimization scenario."""
    historical = results.nonoptimized_data
    optimal = results.optimized_data
    frame = pd.DataFrame(
        {
            "Optimization_Period": period,
            "Start_Date": start,
            "End_Date": end,
            "Target_Geo": geo,
            "Channel": historical.channel.values.astype(str),
            "Channel_Type": [
                channel_types.get(str(channel), "Paid Channel")
                for channel in historical.channel.values
            ],
            "Historical_Spend": _mean_values(historical, "spend"),
            "Optimal_Spend": _mean_values(optimal, "spend"),
            "Historical_Expected_KPI": _mean_values(historical, "incremental_outcome"),
            "Optimal_Expected_KPI": _mean_values(optimal, "incremental_outcome"),
        }
    )
    frame["Spend_Change_Pct"] = (
        frame["Optimal_Spend"].div(frame["Historical_Spend"]).sub(1).mul(100)
        .where(frame["Historical_Spend"].ne(0))
    )
    frame["KPI_Lift_Pct"] = (
        frame["Optimal_Expected_KPI"]
        .div(frame["Historical_Expected_KPI"])
        .sub(1)
        .mul(100)
        .where(frame["Historical_Expected_KPI"].ne(0))
    )
    return frame.loc[:, OUTPUT_COLUMNS]


def _broadcast(values, size: int) -> np.ndarray:
    return np.broadcast_to(np.asarray(values, dtype=float), (size,)).copy()


def _channel_frame(
    results,
    period: str,
    start: str,
    end: str,
    geo: str,
    channel_types: dict[str, str],
) -> pd.DataFrame:
    """Flatten channel allocations, outcomes, and optimizer constraints."""
    current = results.nonoptimized_data
    optimized = results.optimized_data
    channels = current.channel.values.astype(str)
    current_spend = np.asarray(_mean_values(current, "spend"), dtype=float)
    optimized_spend = np.asarray(_mean_values(optimized, "spend"), dtype=float)
    lower_factor, upper_factor = results.spend_bounds
    lower_factor = _broadcast(lower_factor, len(channels))
    upper_factor = _broadcast(upper_factor, len(channels))
    current_total = current_spend.sum()
    optimized_total = optimized_spend.sum()
    frame = pd.DataFrame(
        {
            "Optimization_Period": period,
            "Start_Date": start,
            "End_Date": end,
            "Target_Geo": geo,
            "Channel": channels,
            "Channel_Type": [
                channel_types.get(channel, "Paid Channel") for channel in channels
            ],
            "Spend_Current": current_spend,
            "Spend_Optimized": optimized_spend,
            "Pct_Budget_Current": (
                current_spend / current_total * 100
                if current_total
                else np.full(len(channels), np.nan)
            ),
            "Pct_Budget_Optimized": (
                optimized_spend / optimized_total * 100
                if optimized_total
                else np.full(len(channels), np.nan)
            ),
            "Incremental_KPI_Current": _mean_values(
                current, "incremental_outcome"
            ),
            "Incremental_KPI_Optimized": _mean_values(
                optimized, "incremental_outcome"
            ),
            "Constraint_Min_Spend": lower_factor * current_spend,
            "Constraint_Max_Spend": upper_factor * current_spend,
        }
    )
    frame["Spend_Delta"] = frame["Spend_Optimized"] - frame["Spend_Current"]
    frame["Incremental_KPI_Delta"] = (
        frame["Incremental_KPI_Optimized"] - frame["Incremental_KPI_Current"]
    )
    return frame.loc[:, CHANNEL_OUTPUT_COLUMNS]


def _metric_vector(dataset, variable: str, metric: str) -> np.ndarray:
    values = dataset[variable]
    if "metric" in values.dims:
        values = values.sel(metric=metric)
    return np.asarray(values.values, dtype=float)


def _curve_frame(
    results,
    period: str,
    start: str,
    end: str,
    geo: str,
    channel_types: dict[str, str],
) -> pd.DataFrame:
    """Flatten response curves with exact scenario points and spend bounds."""
    response = results.get_response_curves()
    current = results.nonoptimized_data
    optimized = results.optimized_data
    channels = current.channel.values.astype(str)
    current_spend = np.asarray(_mean_values(current, "spend"), dtype=float)
    optimized_spend = np.asarray(_mean_values(optimized, "spend"), dtype=float)
    spend_ratio = _broadcast(results.spend_ratio, len(channels))
    lower_factor, upper_factor = results.spend_bounds
    lower_factor = _broadcast(lower_factor, len(channels))
    upper_factor = _broadcast(upper_factor, len(channels))
    historical_spend = np.divide(
        current_spend,
        spend_ratio,
        out=np.full_like(current_spend, np.nan),
        where=spend_ratio != 0,
    )

    rows = []
    for index, channel in enumerate(channels):
        multipliers = np.asarray(response.spend_multiplier.values, dtype=float)
        spend = np.asarray(
            response["spend"].sel(channel=channel).values,
            dtype=float,
        )
        means = _metric_vector(
            response["incremental_outcome"].sel(channel=channel).to_dataset(
                name="incremental_outcome"
            ),
            "incremental_outcome",
            "mean",
        )
        ci_lo = _metric_vector(
            response["incremental_outcome"].sel(channel=channel).to_dataset(
                name="incremental_outcome"
            ),
            "incremental_outcome",
            "ci_lo",
        )
        ci_hi = _metric_vector(
            response["incremental_outcome"].sel(channel=channel).to_dataset(
                name="incremental_outcome"
            ),
            "incremental_outcome",
            "ci_hi",
        )
        constraint_min = lower_factor[index] * current_spend[index]
        constraint_max = upper_factor[index] * current_spend[index]
        min_multiplier = lower_factor[index] * spend_ratio[index]
        max_multiplier = upper_factor[index] * spend_ratio[index]
        channel_rows = [
            {
                "Optimization_Period": period,
                "Start_Date": start,
                "End_Date": end,
                "Target_Geo": geo,
                "Channel": channel,
                "Channel_Type": channel_types.get(channel, "Paid Channel"),
                "Spend_Multiplier": multiplier,
                "Spend_Amount": amount,
                "Expected_KPI_Mean": mean,
                "Expected_KPI_CI_Lo_90": low,
                "Expected_KPI_CI_Hi_90": high,
                "Is_Curve_Point": True,
                "Is_Current": False,
                "Is_Optimized": False,
                "Constraint_Min_Spend": constraint_min,
                "Constraint_Max_Spend": constraint_max,
                "Constraint_Min_Multiplier": min_multiplier,
                "Constraint_Max_Multiplier": max_multiplier,
                "Within_Constraint": constraint_min <= amount <= constraint_max,
            }
            for multiplier, amount, mean, low, high in zip(
                multipliers,
                spend,
                means,
                ci_lo,
                ci_hi,
                strict=True,
            )
        ]
        points = (
            (
                current_spend[index],
                spend_ratio[index],
                current,
                "Is_Current",
            ),
            (
                optimized_spend[index],
                (
                    optimized_spend[index] / historical_spend[index]
                    if historical_spend[index]
                    else np.nan
                ),
                optimized,
                "Is_Optimized",
            ),
        )
        for amount, multiplier, dataset, flag in points:
            matching = next(
                (
                    row
                    for row in channel_rows
                    if np.isclose(row["Spend_Amount"], amount, rtol=1e-9, atol=1e-9)
                ),
                None,
            )
            if matching is None:
                matching = {
                    "Optimization_Period": period,
                    "Start_Date": start,
                    "End_Date": end,
                    "Target_Geo": geo,
                    "Channel": channel,
                    "Channel_Type": channel_types.get(channel, "Paid Channel"),
                    "Spend_Multiplier": multiplier,
                    "Spend_Amount": amount,
                    "Expected_KPI_Mean": _metric_vector(
                        dataset.sel(channel=channel),
                        "incremental_outcome",
                        "mean",
                    ).item(),
                    "Expected_KPI_CI_Lo_90": _metric_vector(
                        dataset.sel(channel=channel),
                        "incremental_outcome",
                        "ci_lo",
                    ).item(),
                    "Expected_KPI_CI_Hi_90": _metric_vector(
                        dataset.sel(channel=channel),
                        "incremental_outcome",
                        "ci_hi",
                    ).item(),
                    "Is_Curve_Point": False,
                    "Is_Current": False,
                    "Is_Optimized": False,
                    "Constraint_Min_Spend": constraint_min,
                    "Constraint_Max_Spend": constraint_max,
                    "Constraint_Min_Multiplier": min_multiplier,
                    "Constraint_Max_Multiplier": max_multiplier,
                    "Within_Constraint": constraint_min <= amount <= constraint_max,
                }
                channel_rows.append(matching)
            matching[flag] = True
        rows.extend(channel_rows)
    return (
        pd.DataFrame(rows)
        .loc[:, CURVE_OUTPUT_COLUMNS]
        .sort_values(
            ["Optimization_Period", "Target_Geo", "Channel", "Spend_Amount"],
            ignore_index=True,
        )
    )


def _optimization_scenarios(
    mmm: meridian_model.Meridian,
    config: PipelineConfig,
):
    """Run each configured scenario once and retain its Meridian result."""
    settings = config.optimization
    windows = _optimization_windows(mmm, settings.target_dates)
    selected_geos = _selected_geos(mmm, settings.target_geo)
    constraints = _spend_constraints(mmm, settings.locked_channels)
    budget_optimizer = optimizer.BudgetOptimizer(mmm)
    scenarios = []
    for period, start, end in windows:
        arguments = {
            "fixed_budget": True,
            "use_kpi": True,
            "use_optimal_frequency": False,
        }
        if settings.target_dates:
            arguments.update(start_date=start, end_date=end)
        if selected_geos:
            arguments["selected_geos"] = selected_geos
        if constraints:
            arguments["spend_constraint_lower"], arguments["spend_constraint_upper"] = (
                constraints
            )
        if settings.optimization_budget is not None:
            if settings.optimization_budget <= 0:
                raise ValueError("optimization_budget must be positive.")
            arguments["budget"] = float(settings.optimization_budget)
        scenarios.append(
            (
                period,
                start,
                end,
                settings.target_geo or "All Geos",
                budget_optimizer.optimize(**arguments),
            )
        )
    return scenarios


def extract_optimal_budget_allocation(
    mmm: meridian_model.Meridian,
    config: PipelineConfig,
) -> pd.DataFrame:
    """Return monthly KPI-maximizing reallocations under business constraints."""
    channel_types = channel_type_by_name(mmm.input_data)
    return pd.concat(
        [
            _allocation_frame(results, period, start, end, geo, channel_types)
            for period, start, end, geo, results in _optimization_scenarios(
                mmm, config
            )
        ],
        ignore_index=True,
    )


def extract_optimization_outputs(
    mmm: meridian_model.Meridian,
    config: PipelineConfig,
) -> dict[str, pd.DataFrame]:
    """Return legacy allocation plus channel and response-curve BI tables."""
    channel_types = channel_type_by_name(mmm.input_data)
    legacy_frames = []
    channel_frames = []
    curve_frames = []
    for period, start, end, geo, results in _optimization_scenarios(mmm, config):
        legacy_frames.append(
            _allocation_frame(results, period, start, end, geo, channel_types)
        )
        channel_frames.append(
            _channel_frame(results, period, start, end, geo, channel_types)
        )
        curve_frames.append(
            _curve_frame(results, period, start, end, geo, channel_types)
        )
    return {
        "optimization": pd.concat(legacy_frames, ignore_index=True),
        "optimization_channel": pd.concat(channel_frames, ignore_index=True),
        "optimization_response_curves": pd.concat(curve_frames, ignore_index=True),
    }


def save_optimal_budget_allocation(
    optimization_df: pd.DataFrame,
    config: PipelineConfig,
) -> Path:
    """Save the client-ready historical-versus-optimal allocation."""
    config.output_dir.mkdir(parents=True, exist_ok=True)
    path = config.output_dir / config.optimization_csv
    optimization_df.to_csv(path, index=False)
    return path


def save_optimization_visualization_tables(
    optimization_channel: pd.DataFrame,
    optimization_response_curves: pd.DataFrame,
    config: PipelineConfig,
) -> dict[str, Path]:
    """Write channel and response-curve optimizer visualization tables."""
    config.output_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "optimization_channel_path": (
            optimization_channel,
            config.optimization_channel_csv,
        ),
        "optimization_response_curves_path": (
            optimization_response_curves,
            config.optimization_response_curves_csv,
        ),
    }
    paths = {}
    for key, (table, filename) in tables.items():
        path = config.output_dir / filename
        table.to_csv(path, index=False)
        paths[key] = path
    return paths
