"""Budget optimization using Meridian's ``BudgetOptimizer``.

This stage is optional. ``OptimizationConfig.enable_optimization`` defaults to
False so a normal fit does not reallocate spend. When enabled, after a
converged posterior the pipeline maps client knobs onto
``BudgetOptimizer.optimize`` and exports current vs optimized spend and
incremental KPI. It does not label channels as spend-more / spend-less.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from meridian.analysis import optimizer
from meridian.model import model as meridian_model

from mmm_saturation.channel_types import channel_type_by_name
from mmm_saturation.config import OptimizationConfig, OptimizationConfigError, PipelineConfig

DEFAULT_FIXED_SPEND_CONSTRAINT = 0.30
DEFAULT_FLEXIBLE_SPEND_CONSTRAINT = 1.0
DEFAULT_SPEND_CONSTRAINT = DEFAULT_FIXED_SPEND_CONSTRAINT
PCT_OF_SPEND_ATOL = 1e-6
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


def _model_dates(mmm: meridian_model.Meridian) -> tuple[str, ...]:
    # Meridian's time coordinate is numpy.str_. Timestamp() rejects that scalar.
    return tuple(
        pd.Timestamp(str(date)).strftime("%Y-%m-%d")
        for date in mmm.input_data.time.values
    )


def _paid_channels(mmm: meridian_model.Meridian) -> list[str]:
    return [str(channel) for channel in mmm.input_data.get_all_paid_channels()]


def _resolved_budget(settings: OptimizationConfig) -> float | None:
    if settings.budget is not None:
        return float(settings.budget)
    if settings.optimization_budget is not None:
        return float(settings.optimization_budget)
    return None


def _default_spend_constraint(settings: OptimizationConfig) -> float:
    if settings.fixed_budget:
        return DEFAULT_FIXED_SPEND_CONSTRAINT
    return DEFAULT_FLEXIBLE_SPEND_CONSTRAINT


def _constraint_vector(
    values: float | tuple[float, ...] | None,
    n: int,
    name: str,
    *,
    require_unit_interval: bool,
) -> list[float] | None:
    if values is None:
        return None
    if isinstance(values, (int, float)):
        vector = [float(values)] * n
    else:
        vector = [float(value) for value in values]
        if len(vector) != n:
            raise OptimizationConfigError(
                f"{name} length {len(vector)} does not match {n} paid channels."
            )
    for value in vector:
        if require_unit_interval and not 0.0 <= value <= 1.0:
            raise OptimizationConfigError(f"{name} must be in [0, 1], got {value}.")
        if value < 0:
            raise OptimizationConfigError(f"{name} must be >= 0, got {value}.")
    return vector


def validate_optimization_config(
    settings: OptimizationConfig,
    paid_channels: Sequence[str],
    model_dates: Sequence[str] | None = None,
) -> None:
    """Fail loud on inconsistent optimizer knobs before MCMC or ``optimize``."""
    paid = list(paid_channels)
    has_roi = settings.target_roi is not None
    has_mroi = settings.target_mroi is not None
    if has_roi and has_mroi:
        raise OptimizationConfigError("Set only one of target_roi or target_mroi.")
    if settings.fixed_budget and (has_roi or has_mroi):
        raise OptimizationConfigError(
            "target_roi and target_mroi require fixed_budget=False."
        )
    if not settings.fixed_budget and not has_roi and not has_mroi:
        raise OptimizationConfigError(
            "fixed_budget=False requires exactly one of target_roi or target_mroi."
        )

    budget = _resolved_budget(settings)
    if budget is not None and budget <= 0:
        raise OptimizationConfigError("budget must be positive.")
    if not settings.fixed_budget and budget is not None:
        raise OptimizationConfigError("budget is only used when fixed_budget=True.")

    unknown_locked = sorted(set(settings.locked_channels).difference(paid))
    if unknown_locked:
        raise OptimizationConfigError(
            f"Optimization locked_channels are not paid channels: {unknown_locked}"
        )

    _constraint_vector(
        settings.spend_constraint_lower,
        len(paid),
        "spend_constraint_lower",
        require_unit_interval=True,
    )
    _constraint_vector(
        settings.spend_constraint_upper,
        len(paid),
        "spend_constraint_upper",
        require_unit_interval=False,
    )

    if settings.pct_of_spend is not None:
        weights = [float(weight) for weight in settings.pct_of_spend]
        if len(weights) != len(paid):
            raise OptimizationConfigError(
                f"pct_of_spend length {len(weights)} does not match "
                f"{len(paid)} paid channels."
            )
        if any(weight < 0 for weight in weights):
            raise OptimizationConfigError("pct_of_spend weights must be >= 0.")
        if not math.isclose(sum(weights), 1.0, rel_tol=0.0, abs_tol=PCT_OF_SPEND_ATOL):
            raise OptimizationConfigError("pct_of_spend must sum to 1.")

    if (
        settings.optimization_start_date is not None
        or settings.optimization_end_date is not None
    ) and settings.target_dates:
        raise OptimizationConfigError(
            "Set either optimization_start_date/optimization_end_date or "
            "target_dates, not both."
        )

    if model_dates is not None:
        dates = set(model_dates)
        for field_name, value in (
            ("optimization_start_date", settings.optimization_start_date),
            ("optimization_end_date", settings.optimization_end_date),
        ):
            if value is not None and value not in dates:
                raise OptimizationConfigError(
                    f"{field_name} {value!r} is not an exact date in the panel."
                )


def spend_constraint_vectors(
    paid_channels: Sequence[str],
    settings: OptimizationConfig,
) -> tuple[list[float], list[float]] | None:
    """Build Meridian lower/upper relative bounds in paid-channel order.

    Locked channels get L=0 and U=0. ``None`` means pass Meridian defaults
    (0.3 fixed, 1.0 flexible).
    """
    paid = list(paid_channels)
    unknown_locked = sorted(set(settings.locked_channels).difference(paid))
    if unknown_locked:
        raise OptimizationConfigError(
            f"Optimization locked_channels are not paid channels: {unknown_locked}"
        )
    lower = _constraint_vector(
        settings.spend_constraint_lower,
        len(paid),
        "spend_constraint_lower",
        require_unit_interval=True,
    )
    upper = _constraint_vector(
        settings.spend_constraint_upper,
        len(paid),
        "spend_constraint_upper",
        require_unit_interval=False,
    )
    if lower is None and upper is None and not settings.locked_channels:
        return None
    default = _default_spend_constraint(settings)
    if lower is None:
        lower = [default] * len(paid)
    if upper is None:
        upper = [default] * len(paid)
    locked = set(settings.locked_channels)
    for index, channel in enumerate(paid):
        if channel in locked:
            lower[index] = 0.0
            upper[index] = 0.0
    return lower, upper


def _optimization_windows(
    mmm: meridian_model.Meridian,
    settings: OptimizationConfig,
) -> list[tuple[str, str, str]]:
    """Return full-history, explicit date, or contiguous calendar-month windows."""
    model_dates = _model_dates(mmm)
    if settings.optimization_start_date or settings.optimization_end_date:
        start = settings.optimization_start_date or model_dates[0]
        end = settings.optimization_end_date or model_dates[-1]
        return [(f"{start}_to_{end}", start, end)]
    target_dates = settings.target_dates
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
    settings: OptimizationConfig,
) -> tuple[list[float], list[float]] | None:
    """Return channel-ordered bounds, with zero movement for locked channels."""
    return spend_constraint_vectors(_paid_channels(mmm), settings)


def _use_kpi(config: PipelineConfig) -> bool:
    return config.schema.kpi_type != "revenue"


def _call_optimize(budget_optimizer, arguments: dict):
    try:
        return budget_optimizer.optimize(**arguments)
    except TypeError as error:
        if "use_kpi" in arguments and "use_kpi" in str(error):
            fallback = {
                key: value for key, value in arguments.items() if key != "use_kpi"
            }
            return budget_optimizer.optimize(**fallback)
        raise OptimizationConfigError(
            "This Meridian version rejected the optimizer arguments. "
            f"No optimized-spend CSVs were written. {error}"
        ) from error
    except (ImportError, AttributeError) as error:
        raise OptimizationConfigError(
            f"BudgetOptimizer is unavailable ({error}). "
            "No optimized-spend CSVs were written."
        ) from error


def _optimize_arguments(
    mmm: meridian_model.Meridian,
    config: PipelineConfig,
    start: str,
    end: str,
    pass_dates: bool,
    selected_geos: list[str] | None,
) -> dict:
    settings = config.optimization
    arguments = {
        "fixed_budget": settings.fixed_budget,
        "use_kpi": _use_kpi(config),
        "use_optimal_frequency": False,
    }
    if pass_dates:
        arguments["start_date"] = start
        arguments["end_date"] = end
    if selected_geos:
        arguments["selected_geos"] = selected_geos
    constraints = _spend_constraints(mmm, settings)
    if constraints is not None:
        arguments["spend_constraint_lower"], arguments["spend_constraint_upper"] = (
            constraints
        )
    budget = _resolved_budget(settings)
    if settings.fixed_budget and budget is not None:
        arguments["budget"] = budget
    if not settings.fixed_budget:
        if settings.target_roi is not None:
            arguments["target_roi"] = settings.target_roi
        if settings.target_mroi is not None:
            arguments["target_mroi"] = settings.target_mroi
    if settings.pct_of_spend is not None:
        arguments["pct_of_spend"] = list(settings.pct_of_spend)
    return arguments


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


def _optimization_summary_filename(config: PipelineConfig, period: str, count: int) -> str:
    """One window keeps the configured name. Extra windows add the period label."""
    filename = config.optimization_summary_html
    if count == 1:
        return filename
    path = Path(filename)
    label = period.replace(" ", "_")
    return f"{path.stem}_{label}{path.suffix or '.html'}"


def _write_optimization_summary(
    results,
    config: PipelineConfig,
    period: str,
    count: int,
) -> Path:
    """Write Meridian's MMM Optimization Report from this optimize() result."""
    filename = _optimization_summary_filename(config, period, count)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    results.output_optimization_summary(filename, str(config.output_dir))
    return config.output_dir / filename


def _optimization_scenarios(
    mmm: meridian_model.Meridian,
    config: PipelineConfig,
):
    """Run each configured scenario once and retain its Meridian result."""
    settings = config.optimization
    paid = _paid_channels(mmm)
    validate_optimization_config(settings, paid, _model_dates(mmm))
    windows = _optimization_windows(mmm, settings)
    selected_geos = _selected_geos(mmm, settings.target_geo)
    pass_dates = bool(
        settings.target_dates
        or settings.optimization_start_date
        or settings.optimization_end_date
    )
    try:
        budget_optimizer = optimizer.BudgetOptimizer(mmm)
    except (ImportError, AttributeError) as error:
        raise OptimizationConfigError(
            f"BudgetOptimizer is unavailable ({error}). "
            "No optimized-spend CSVs were written."
        ) from error
    scenarios = []
    summary_paths = []
    for period, start, end in windows:
        arguments = _optimize_arguments(
            mmm, config, start, end, pass_dates, selected_geos
        )
        results = _call_optimize(budget_optimizer, arguments)
        summary_paths.append(
            _write_optimization_summary(results, config, period, len(windows))
        )
        scenarios.append(
            (
                period,
                start,
                end,
                settings.target_geo or "All Geos",
                results,
            )
        )
    return scenarios, summary_paths


def extract_optimal_budget_allocation(
    mmm: meridian_model.Meridian,
    config: PipelineConfig,
) -> pd.DataFrame:
    """Return monthly KPI-maximizing reallocations under business constraints."""
    channel_types = channel_type_by_name(mmm.input_data)
    scenarios, _summary_paths = _optimization_scenarios(mmm, config)
    return pd.concat(
        [
            _allocation_frame(results, period, start, end, geo, channel_types)
            for period, start, end, geo, results in scenarios
        ],
        ignore_index=True,
    )


def extract_optimization_outputs(
    mmm: meridian_model.Meridian,
    config: PipelineConfig,
) -> dict[str, pd.DataFrame]:
    """Return legacy allocation plus channel and response-curve BI tables."""
    channel_types = channel_type_by_name(mmm.input_data)
    scenarios, summary_paths = _optimization_scenarios(mmm, config)
    legacy_frames = []
    channel_frames = []
    curve_frames = []
    for period, start, end, geo, results in scenarios:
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
        "optimization_summary_paths": summary_paths,
    }


def run_budget_optimization(
    mmm: meridian_model.Meridian,
    config: PipelineConfig,
) -> dict[str, pd.DataFrame]:
    """Run ``BudgetOptimizer.optimize`` and flatten current vs optimized tables."""
    return extract_optimization_outputs(mmm, config)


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
