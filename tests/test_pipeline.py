import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

from mmm_saturation.config import OptimizationConfig, OptimizationConfigError, PipelineConfig
from mmm_saturation.diagnostics import ConvergenceError
from mmm_saturation.pipeline import _train_and_extract


def _pipeline_mocks(*, optimization_outputs=None):
    prepared = pd.DataFrame({"date": ["2024-01-01"], "prepared": [1]})
    mocks = {
        "prepare_client_dataframe": MagicMock(return_value=prepared),
        "load_meridian_input_data": MagicMock(return_value="input data"),
        "train_meridian_model": MagicMock(return_value=object()),
        "validate_convergence": MagicMock(return_value="diagnostics"),
        "extract_historical_kpi_decomposition": MagicMock(
            return_value="decomposition"
        ),
        "save_historical_kpi_decomposition": MagicMock(
            return_value=Path("historical_kpi_decomposition.csv")
        ),
        "extract_channel_mroi": MagicMock(return_value="mroi"),
        "save_channel_mroi": MagicMock(return_value=Path("channel_mroi.csv")),
        "extract_hill_posterior_parameters": MagicMock(
            return_value="hill parameters"
        ),
        "extract_saturation_response_curves": MagicMock(
            return_value="response curves"
        ),
        "save_saturation_outputs": MagicMock(
            return_value={
                "response_curves_path": Path("saturation_response_curves.csv"),
                "hill_parameters_path": Path("hill_posterior_parameters.csv"),
            }
        ),
        "extract_channel_period_summary": MagicMock(
            return_value="period summary"
        ),
        "extract_adstock_decay": MagicMock(return_value="adstock"),
        "extract_hill_tables": MagicMock(
            return_value=("hill curves", "hill histogram")
        ),
        "save_media_visualization_tables": MagicMock(
            return_value={
                "channel_period_summary_path": Path("channel_period_summary.csv"),
                "adstock_decay_path": Path("adstock_decay.csv"),
                "hill_curves_path": Path("hill_curves.csv"),
                "hill_media_histogram_path": Path("hill_media_histogram.csv"),
            }
        ),
        "extract_optimization_outputs": MagicMock(
            return_value=optimization_outputs
            or {
                "optimization": "legacy optimization",
                "optimization_channel": "optimization channel",
                "optimization_response_curves": "optimization curves",
            }
        ),
        "save_optimal_budget_allocation": MagicMock(
            return_value=Path("optimal_budget_allocation.csv")
        ),
        "save_optimization_visualization_tables": MagicMock(
            return_value={
                "optimization_channel_path": Path("optimization_channel.csv"),
                "optimization_response_curves_path": Path(
                    "optimization_response_curves.csv"
                ),
            }
        ),
        "save_diagnostics": MagicMock(return_value=Path("model_diagnostics.csv")),
    }
    return mocks


class PipelineExportWiringTest(unittest.TestCase):
    def test_skips_optimizer_when_disabled(self):
        mocks = _pipeline_mocks()

        with patch.multiple("mmm_saturation.pipeline", **mocks):
            result = _train_and_extract(pd.DataFrame({"raw": [1]}), PipelineConfig())

        expected_paths = {
            "historical_kpi_decomposition.csv",
            "channel_mroi.csv",
            "saturation_response_curves.csv",
            "hill_posterior_parameters.csv",
            "model_diagnostics.csv",
            "channel_period_summary.csv",
            "adstock_decay.csv",
            "hill_curves.csv",
            "hill_media_histogram.csv",
        }
        actual_paths = {
            str(value)
            for key, value in result.items()
            if key.endswith("_path") and value is not None
        }
        self.assertEqual(actual_paths, expected_paths)
        mocks["extract_optimization_outputs"].assert_not_called()
        mocks["save_optimal_budget_allocation"].assert_not_called()
        mocks["save_optimization_visualization_tables"].assert_not_called()
        self.assertIsNone(result["optimization_path"])

    def test_writes_optimization_csvs_when_enabled(self):
        mocks = _pipeline_mocks()
        config = PipelineConfig(
            optimization=OptimizationConfig(enable_optimization=True)
        )

        with patch.multiple("mmm_saturation.pipeline", **mocks):
            result = _train_and_extract(pd.DataFrame({"raw": [1]}), config)

        expected_paths = {
            "historical_kpi_decomposition.csv",
            "channel_mroi.csv",
            "optimal_budget_allocation.csv",
            "saturation_response_curves.csv",
            "hill_posterior_parameters.csv",
            "model_diagnostics.csv",
            "channel_period_summary.csv",
            "adstock_decay.csv",
            "hill_curves.csv",
            "hill_media_histogram.csv",
            "optimization_channel.csv",
            "optimization_response_curves.csv",
        }
        actual_paths = {
            str(value)
            for key, value in result.items()
            if key.endswith("_path") and value is not None
        }
        self.assertEqual(actual_paths, expected_paths)
        mocks["extract_optimization_outputs"].assert_called_once()
        mocks["save_optimal_budget_allocation"].assert_called_once()
        mocks["save_optimization_visualization_tables"].assert_called_once()

    def test_invalid_optimization_knobs_fail_before_training(self):
        mocks = _pipeline_mocks()
        config = PipelineConfig(
            optimization=OptimizationConfig(
                enable_optimization=True,
                fixed_budget=False,
            )
        )

        with patch.multiple("mmm_saturation.pipeline", **mocks):
            with self.assertRaises(OptimizationConfigError):
                _train_and_extract(pd.DataFrame({"raw": [1]}), config)

        mocks["train_meridian_model"].assert_not_called()
        mocks["extract_optimization_outputs"].assert_not_called()

    def test_convergence_failure_prevents_every_csv_save(self):
        save_names = (
            "save_historical_kpi_decomposition",
            "save_channel_mroi",
            "save_saturation_outputs",
            "save_optimal_budget_allocation",
            "save_diagnostics",
            "save_media_visualization_tables",
            "save_optimization_visualization_tables",
        )
        saves = {name: MagicMock() for name in save_names}
        mocks = {
            "prepare_client_dataframe": MagicMock(
                return_value=pd.DataFrame({"date": ["2024-01-01"], "prepared": [1]})
            ),
            "load_meridian_input_data": MagicMock(return_value="input data"),
            "train_meridian_model": MagicMock(return_value=object()),
            "validate_convergence": MagicMock(
                side_effect=ConvergenceError("not converged")
            ),
            **saves,
        }

        with patch.multiple("mmm_saturation.pipeline", **mocks):
            with self.assertRaises(ConvergenceError):
                _train_and_extract(pd.DataFrame({"raw": [1]}), PipelineConfig())

        for save in saves.values():
            save.assert_not_called()


if __name__ == "__main__":
    unittest.main()
