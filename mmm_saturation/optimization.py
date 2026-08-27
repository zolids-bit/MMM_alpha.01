"""Fixed-budget channel allocation using Meridian's optimizer."""

from __future__ import annotations

from pathlib import Path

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


def extract_optimal_budget_allocation(
    mmm: meridian_model.Meridian,
    config: PipelineConfig,
) -> pd.DataFrame:
    """Return monthly KPI-maximizing reallocations under business constraints."""
    settings = config.optimization
    windows = _optimization_windows(mmm, settings.target_dates)
    selected_geos = _selected_geos(mmm, settings.target_geo)
    constraints = _spend_constraints(mmm, settings.locked_channels)
    channel_types = channel_type_by_name(mmm.input_data)
    budget_optimizer = optimizer.BudgetOptimizer(mmm)
    frames = []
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
        results = budget_optimizer.optimize(**arguments)
        frames.append(
            _allocation_frame(
                results,
                period,
                start,
                end,
                settings.target_geo or "All Geos",
                channel_types,
            )
        )
    return pd.concat(frames, ignore_index=True)


def save_optimal_budget_allocation(
    optimization_df: pd.DataFrame,
    config: PipelineConfig,
) -> Path:
    """Save the client-ready historical-versus-optimal allocation."""
    config.output_dir.mkdir(parents=True, exist_ok=True)
    path = config.output_dir / config.optimization_csv
    optimization_df.to_csv(path, index=False)
    return path
