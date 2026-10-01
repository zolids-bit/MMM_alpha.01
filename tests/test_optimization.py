import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import numpy as np
import pandas as pd
import xarray as xr

from mmm_saturation.config import OptimizationConfig, OptimizationConfigError, PipelineConfig
from mmm_saturation.optimization import (
    CHANNEL_OUTPUT_COLUMNS,
    extract_optimal_budget_allocation,
    extract_optimization_outputs,
    save_optimal_budget_allocation,
    spend_constraint_vectors,
    validate_optimization_config,
)


class BudgetOptimizationTest(unittest.TestCase):
    def setUp(self):
        self.input_data = SimpleNamespace(
            time=SimpleNamespace(
                values=np.array(
                    [
                        "2024-11-04",
                        "2024-11-11",
                        "2024-11-18",
                        "2024-11-25",
                        "2024-12-02",
                        "2024-12-09",
                    ],
                    dtype=str,
                )
            ),
            geo=SimpleNamespace(values=["Jakarta", "Bali"]),
            media_channel=SimpleNamespace(values=["Google Ads"]),
            rf_channel=SimpleNamespace(values=["Meta BM"]),
            get_all_paid_channels=MagicMock(
                return_value=["Google Ads", "Meta BM"]
            ),
        )
        self.mmm = SimpleNamespace(input_data=self.input_data)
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

    def _results(self):
        return SimpleNamespace(
            nonoptimized_data=self.historical,
            optimized_data=self.optimal,
            output_optimization_summary=MagicMock(),
        )

    def _visual_results(self):
        response = xr.Dataset(
            {
                "spend": (
                    ("spend_multiplier", "channel"),
                    [[50.0, 150.0], [100.0, 300.0]],
                ),
                "incremental_outcome": (
                    ("spend_multiplier", "channel", "metric"),
                    [
                        [[12.0, 10.0, 14.0], [18.0, 16.0, 20.0]],
                        [[20.0, 18.0, 22.0], [30.0, 28.0, 32.0]],
                    ],
                ),
            },
            coords={
                "spend_multiplier": [0.5, 1.0],
                "channel": ["Google Ads", "Meta BM"],
                "metric": ["mean", "ci_lo", "ci_hi"],
            },
        )
        return SimpleNamespace(
            nonoptimized_data=self.historical,
            optimized_data=self.optimal,
            spend_ratio=[1.0, 1.0],
            spend_bounds=([0.7, 0.7], [1.3, 1.3]),
            get_response_curves=MagicMock(return_value=response),
            output_optimization_summary=MagicMock(),
        )

    def _extract(self, config, side_effect=None):
        optimize = MagicMock(
            return_value=self._results(),
            side_effect=side_effect,
        )
        with patch(
            "mmm_saturation.optimization.optimizer.BudgetOptimizer",
            return_value=SimpleNamespace(optimize=optimize),
        ) as budget_optimizer:
            result = extract_optimal_budget_allocation(self.mmm, config)
        return result, optimize, budget_optimizer

    def test_extracts_full_history_reallocation_by_default(self):
        result, optimize, budget_optimizer = self._extract(PipelineConfig())

        budget_optimizer.assert_called_once_with(self.mmm)
        optimize.assert_called_once_with(
            fixed_budget=True,
            use_kpi=True,
            use_optimal_frequency=False,
        )
        self.assertEqual(
            result.columns.tolist(),
            [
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
            ],
        )
        self.assertEqual(result["Optimization_Period"].unique().tolist(), ["Full History"])
        self.assertEqual(result["Target_Geo"].unique().tolist(), ["All Geos"])
        self.assertEqual(result["Channel"].tolist(), ["Google Ads", "Meta BM"])
        self.assertEqual(
            result["Channel_Type"].tolist(), ["Paid Media", "Paid RF"]
        )
        self.assertEqual(result["Historical_Spend"].sum(), result["Optimal_Spend"].sum())
        self.assertAlmostEqual(result.loc[0, "Spend_Change_Pct"], 40.0)
        self.assertAlmostEqual(result.loc[0, "KPI_Lift_Pct"], 25.0)

    def test_runs_one_locked_geo_scenario_per_month(self):
        config = PipelineConfig(
            optimization=OptimizationConfig(
                target_dates=(
                    "2024-11-04",
                    "2024-11-11",
                    "2024-11-18",
                    "2024-11-25",
                    "2024-12-02",
                    "2024-12-09",
                ),
                target_geo="Jakarta",
                locked_channels=("Meta BM",),
            )
        )
        result, optimize, _ = self._extract(
            config,
            side_effect=[self._results(), self._results()],
        )

        base = {
            "fixed_budget": True,
            "use_kpi": True,
            "use_optimal_frequency": False,
            "selected_geos": ["Jakarta"],
            "spend_constraint_lower": [0.3, 0.0],
            "spend_constraint_upper": [0.3, 0.0],
        }
        self.assertEqual(
            optimize.call_args_list,
            [
                call(start_date="2024-11-04", end_date="2024-11-25", **base),
                call(start_date="2024-12-02", end_date="2024-12-09", **base),
            ],
        )
        self.assertEqual(result["Optimization_Period"].unique().tolist(), ["2024-11", "2024-12"])
        self.assertEqual(result["Target_Geo"].unique().tolist(), ["Jakarta"])

    def test_rejects_unknown_dates_geo_and_locked_channels(self):
        cases = (
            (
                OptimizationConfig(target_dates=("2024-10-01",)),
                "target_dates are not in model data",
            ),
            (OptimizationConfig(target_geo="Surabaya"), "target_geo"),
            (
                OptimizationConfig(locked_channels=("TikTok",)),
                "locked_channels",
            ),
        )
        for settings, message in cases:
            with self.subTest(settings=settings):
                with self.assertRaisesRegex(ValueError, message):
                    extract_optimal_budget_allocation(
                        self.mmm,
                        PipelineConfig(optimization=settings),
                    )

    def test_rejects_noncontiguous_dates_within_month(self):
        config = PipelineConfig(
            optimization=OptimizationConfig(
                target_dates=("2024-11-04", "2024-11-18")
            )
        )

        with self.assertRaisesRegex(ValueError, "must be contiguous"):
            extract_optimal_budget_allocation(self.mmm, config)

    def test_saves_client_ready_csv(self):
        dataframe = pd.DataFrame({"Channel": ["Google Ads"]})
        with tempfile.TemporaryDirectory() as directory:
            config = PipelineConfig(output_dir=Path(directory))
            path = save_optimal_budget_allocation(dataframe, config)

            self.assertEqual(path.name, "optimal_budget_allocation.csv")
            self.assertTrue(path.exists())

    def test_extracts_channel_and_flagged_response_outputs_once(self):
        results = self._visual_results()
        optimize = MagicMock(return_value=results)
        with tempfile.TemporaryDirectory() as directory:
            config = PipelineConfig(output_dir=Path(directory))
            with patch(
                "mmm_saturation.optimization.optimizer.BudgetOptimizer",
                return_value=SimpleNamespace(optimize=optimize),
            ):
                outputs = extract_optimization_outputs(self.mmm, config)

        optimize.assert_called_once()
        results.output_optimization_summary.assert_called_once_with(
            "optimization_summary.html",
            str(config.output_dir),
        )
        self.assertEqual(
            outputs["optimization_summary_paths"],
            [config.output_dir / "optimization_summary.html"],
        )
        results.get_response_curves.assert_called_once_with()
        channel = outputs["optimization_channel"]
        curves = outputs["optimization_response_curves"]
        self.assertEqual(len(channel), 2)
        self.assertEqual(channel.loc[0, "Spend_Delta"], 40)
        self.assertEqual(channel.loc[0, "Constraint_Min_Spend"], 70)
        self.assertEqual(channel.loc[0, "Constraint_Max_Spend"], 130)
        paid_a = curves.loc[curves["Channel"].eq("Google Ads")]
        self.assertEqual(paid_a["Spend_Amount"].nunique(), len(paid_a))
        self.assertEqual(paid_a["Is_Current"].sum(), 1)
        self.assertEqual(paid_a["Is_Optimized"].sum(), 1)
        self.assertFalse(
            paid_a.loc[paid_a["Is_Optimized"], "Is_Curve_Point"].iloc[0]
        )
        for column in (
            "Channel",
            "Spend_Current",
            "Spend_Optimized",
            "Spend_Delta",
            "Pct_Budget_Current",
            "Pct_Budget_Optimized",
            "Incremental_KPI_Current",
            "Incremental_KPI_Optimized",
            "Incremental_KPI_Delta",
        ):
            self.assertIn(column, channel.columns)
        self.assertEqual(list(channel.columns), list(CHANNEL_OUTPUT_COLUMNS))

    def test_multiple_windows_write_one_summary_per_result(self):
        first = self._visual_results()
        second = self._visual_results()
        optimize = MagicMock(side_effect=[first, second])
        config = PipelineConfig(
            optimization=OptimizationConfig(
                target_dates=(
                    "2024-11-04",
                    "2024-11-11",
                    "2024-11-18",
                    "2024-11-25",
                    "2024-12-02",
                    "2024-12-09",
                )
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            config.output_dir = Path(directory)
            with patch(
                "mmm_saturation.optimization.optimizer.BudgetOptimizer",
                return_value=SimpleNamespace(optimize=optimize),
            ):
                outputs = extract_optimization_outputs(self.mmm, config)

        self.assertEqual(optimize.call_count, 2)
        first.output_optimization_summary.assert_called_once_with(
            "optimization_summary_2024-11.html",
            str(config.output_dir),
        )
        second.output_optimization_summary.assert_called_once_with(
            "optimization_summary_2024-12.html",
            str(config.output_dir),
        )
        self.assertEqual(
            outputs["optimization_summary_paths"],
            [
                config.output_dir / "optimization_summary_2024-11.html",
                config.output_dir / "optimization_summary_2024-12.html",
            ],
        )

    def test_passes_optional_fixed_budget(self):
        config = PipelineConfig(
            optimization=OptimizationConfig(optimization_budget=500.0)
        )
        _, optimize, _ = self._extract(config)

        optimize.assert_called_once_with(
            fixed_budget=True,
            use_kpi=True,
            use_optimal_frequency=False,
            budget=500.0,
        )

    def test_budget_alias_maps_to_optimize(self):
        config = PipelineConfig(
            optimization=OptimizationConfig(budget=250.0)
        )
        _, optimize, _ = self._extract(config)

        optimize.assert_called_once_with(
            fixed_budget=True,
            use_kpi=True,
            use_optimal_frequency=False,
            budget=250.0,
        )

    def test_passes_flexible_target_mroi(self):
        config = PipelineConfig(
            optimization=OptimizationConfig(
                fixed_budget=False,
                target_mroi=0.4,
            )
        )
        _, optimize, _ = self._extract(config)

        optimize.assert_called_once_with(
            fixed_budget=False,
            use_kpi=True,
            use_optimal_frequency=False,
            target_mroi=0.4,
        )

    def test_flexible_missing_target_raises(self):
        with self.assertRaisesRegex(OptimizationConfigError, "target_roi or target_mroi"):
            validate_optimization_config(
                OptimizationConfig(fixed_budget=False),
                ("Google Ads", "Meta BM"),
            )

    def test_both_targets_raise(self):
        with self.assertRaisesRegex(OptimizationConfigError, "only one"):
            validate_optimization_config(
                OptimizationConfig(
                    fixed_budget=False,
                    target_roi=1.2,
                    target_mroi=0.4,
                ),
                ("Google Ads", "Meta BM"),
            )

    def test_targets_with_fixed_budget_raise(self):
        with self.assertRaisesRegex(OptimizationConfigError, "fixed_budget=False"):
            validate_optimization_config(
                OptimizationConfig(fixed_budget=True, target_mroi=0.4),
                ("Google Ads", "Meta BM"),
            )

    def test_unknown_locked_channel_raises(self):
        with self.assertRaisesRegex(OptimizationConfigError, "locked_channels"):
            validate_optimization_config(
                OptimizationConfig(locked_channels=("TikTok",)),
                ("Google Ads", "Meta BM"),
            )

    def test_spend_constraint_lower_must_be_unit_interval(self):
        with self.assertRaisesRegex(OptimizationConfigError, r"\[0, 1\]"):
            validate_optimization_config(
                OptimizationConfig(spend_constraint_lower=1.5),
                ("Google Ads", "Meta BM"),
            )

    def test_pct_of_spend_must_sum_to_one(self):
        with self.assertRaisesRegex(OptimizationConfigError, "sum to 1"):
            validate_optimization_config(
                OptimizationConfig(pct_of_spend=(0.5, 0.6)),
                ("Google Ads", "Meta BM"),
            )

    def test_constraint_tuple_length_must_match_paid_channels(self):
        with self.assertRaisesRegex(OptimizationConfigError, "spend_constraint_lower"):
            validate_optimization_config(
                OptimizationConfig(spend_constraint_lower=(0.3,)),
                ("Google Ads", "Meta BM"),
            )

    def test_lock_first_channel_zeros_its_bounds(self):
        lower, upper = spend_constraint_vectors(
            ("Google Ads", "Meta BM"),
            OptimizationConfig(locked_channels=("Google Ads",)),
        )

        self.assertEqual(lower, [0.0, 0.3])
        self.assertEqual(upper, [0.0, 0.3])

    def test_passes_explicit_dates_and_pct_of_spend(self):
        config = PipelineConfig(
            optimization=OptimizationConfig(
                optimization_start_date="2024-11-04",
                optimization_end_date="2024-12-09",
                pct_of_spend=(0.4, 0.6),
                spend_constraint_lower=0.3,
                spend_constraint_upper=0.3,
            )
        )
        _, optimize, _ = self._extract(config)

        optimize.assert_called_once_with(
            fixed_budget=True,
            use_kpi=True,
            use_optimal_frequency=False,
            start_date="2024-11-04",
            end_date="2024-12-09",
            spend_constraint_lower=[0.3, 0.3],
            spend_constraint_upper=[0.3, 0.3],
            pct_of_spend=[0.4, 0.6],
        )


if __name__ == "__main__":
    unittest.main()
