import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import xarray as xr

from mmm_saturation.config import PipelineConfig
from mmm_saturation.optimization import (
    extract_optimal_budget_allocation,
    save_optimal_budget_allocation,
)


class BudgetOptimizationTest(unittest.TestCase):
    def setUp(self):
        coordinates = {
            "channel": ["Google Ads", "Meta BM"],
            "metric": ["mean", "ci_lo", "ci_hi"],
        }
        self.historical = xr.Dataset(
            {
                "spend": ("channel", [100.0, 300.0]),
                "incremental_outcome": (
                    ("channel", "metric"),
                    [[20.0, 18.0, 22.0], [30.0, 28.0, 32.0]],
                ),
            },
            coords=coordinates,
        )
        self.optimal = xr.Dataset(
            {
                "spend": ("channel", [140.0, 260.0]),
                "incremental_outcome": (
                    ("channel", "metric"),
                    [[25.0, 23.0, 27.0], [35.0, 33.0, 37.0]],
                ),
            },
            coords=coordinates,
        )

    def test_extracts_historical_budget_reallocation(self):
        optimize = MagicMock(
            return_value=SimpleNamespace(
                nonoptimized_data=self.historical,
                optimized_data=self.optimal,
            )
        )
        mmm = object()

        with patch(
            "mmm_saturation.optimization.optimizer.BudgetOptimizer",
            return_value=SimpleNamespace(optimize=optimize),
        ) as budget_optimizer:
            result = extract_optimal_budget_allocation(mmm)

        budget_optimizer.assert_called_once_with(mmm)
        optimize.assert_called_once_with(
            fixed_budget=True,
            use_kpi=True,
            use_optimal_frequency=False,
        )
        self.assertEqual(
            result.columns.tolist(),
            [
                "Channel",
                "Historical_Spend",
                "Optimal_Spend",
                "Spend_Change_Pct",
                "Historical_Expected_KPI",
                "Optimal_Expected_KPI",
                "KPI_Lift_Pct",
            ],
        )
        self.assertEqual(result["Channel"].tolist(), ["Google Ads", "Meta BM"])
        self.assertEqual(result["Historical_Spend"].sum(), result["Optimal_Spend"].sum())
        self.assertAlmostEqual(result.loc[0, "Spend_Change_Pct"], 40.0)
        self.assertAlmostEqual(result.loc[0, "KPI_Lift_Pct"], 25.0)

    def test_saves_tableau_ready_csv(self):
        dataframe = pd.DataFrame({"Channel": ["Google Ads"]})
        with tempfile.TemporaryDirectory() as directory:
            config = PipelineConfig(output_dir=Path(directory))
            path = save_optimal_budget_allocation(dataframe, config)

            self.assertEqual(path.name, "optimal_budget_allocation.csv")
            self.assertTrue(path.exists())


if __name__ == "__main__":
    unittest.main()
