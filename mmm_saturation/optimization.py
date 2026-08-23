"""Fixed-budget channel allocation using Meridian's optimizer."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from meridian.analysis import optimizer
from meridian.model import model as meridian_model

from mmm_saturation.config import PipelineConfig

OUTPUT_COLUMNS = (
    "Channel",
    "Historical_Spend",
    "Optimal_Spend",
    "Spend_Change_Pct",
    "Historical_Expected_KPI",
    "Optimal_Expected_KPI",
    "KPI_Lift_Pct",
)


def _mean_values(dataset, variable: str):
    """Return a one-dimensional channel vector from an optimizer metric."""
    values = dataset[variable]
    return values.sel(metric="mean").values if "metric" in values.dims else values.values


def extract_optimal_budget_allocation(
    mmm: meridian_model.Meridian,
) -> pd.DataFrame:
    """Return the KPI-maximizing reallocation of total historical spend."""
    results = optimizer.BudgetOptimizer(mmm).optimize(
        fixed_budget=True,
        use_kpi=True,
        use_optimal_frequency=False,
    )
    historical = results.nonoptimized_data
    optimal = results.optimized_data
    frame = pd.DataFrame(
        {
            "Channel": historical.channel.values.astype(str),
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


def save_optimal_budget_allocation(
    optimization_df: pd.DataFrame,
    config: PipelineConfig,
) -> Path:
    """Save the Tableau-ready historical-versus-optimal allocation."""
    config.output_dir.mkdir(parents=True, exist_ok=True)
    path = config.output_dir / config.optimization_csv
    optimization_df.to_csv(path, index=False)
    return path
