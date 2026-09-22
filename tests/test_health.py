import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import xarray as xr

from mmm_saturation.config import (
    DataSchema,
    MediaChannel,
    NonMediaChannel,
    PipelineConfig,
)
from mmm_saturation.health import (
    fit_use_kpi,
    write_expected_vs_actual,
    write_model_health,
    write_nuts_divergences,
    write_predictive_accuracy,
)


def _case(name: str, status: str) -> SimpleNamespace:
    return SimpleNamespace(name=name, status=SimpleNamespace(name=status))


class ConvergenceCheckResult:
    def __init__(self, case_name: str):
        self.case = _case(case_name, "FAIL" if case_name != "CONVERGED" else "PASS")
        self.details = {"rhat": 1.15}
        self.recommendation = "convergence line"


class BaselineCheckResult:
    def __init__(self):
        self.case = _case("PASS", "PASS")
        self.details = {"negative_baseline_prob": 0.01}
        self.recommendation = "baseline"
        self.channel_results = [
            SimpleNamespace(
                case=_case("PASS", "PASS"),
                channel_name="Paid",
                details={"spend_share": 0.4},
            )
        ]


class FitTableTest(unittest.TestCase):
    def test_fit_use_kpi_follows_revenue_scale(self):
        self.assertTrue(fit_use_kpi(DataSchema()))
        self.assertFalse(fit_use_kpi(DataSchema(kpi_type="revenue")))
        self.assertFalse(
            fit_use_kpi(DataSchema(revenue_per_kpi="revenue_per_conversion"))
        )

    def test_fit_tables_call_analyzer(self):
        accuracy = pd.DataFrame({"r_squared": [0.2]})
        expected = pd.DataFrame({"actual": [10.0]})
        analysis = SimpleNamespace(
            predictive_accuracy=MagicMock(
                return_value=SimpleNamespace(to_dataframe=lambda: accuracy)
            ),
            expected_vs_actual_data=MagicMock(
                return_value=SimpleNamespace(to_dataframe=lambda: expected)
            ),
        )
        schema = DataSchema(
            controls=(),
            channels=(MediaChannel("Paid", "media", "spend"),),
            non_media_channels=(NonMediaChannel("Promo", "promo", baseline=0.0),),
        )
        with tempfile.TemporaryDirectory() as tmp:
            config = PipelineConfig(schema=schema, output_dir=Path(tmp))
            with patch(
                "mmm_saturation.health.Analyzer",
                return_value=analysis,
            ) as analyzer_cls:
                accuracy_path = write_predictive_accuracy(SimpleNamespace(), config)
                expected_path = write_expected_vs_actual(SimpleNamespace(), config)

            self.assertEqual(analyzer_cls.call_count, 2)
            analysis.predictive_accuracy.assert_called_once_with(use_kpi=True)
            analysis.expected_vs_actual_data.assert_called_once_with(
                aggregate_geos=True,
                aggregate_times=False,
                use_kpi=True,
                confidence_level=0.9,
                non_media_baseline_values=[0.0],
            )
            self.assertEqual(pd.read_csv(accuracy_path)["r_squared"].tolist(), [0.2])
            self.assertEqual(pd.read_csv(expected_path)["actual"].tolist(), [10.0])

    def test_revenue_kpi_requests_revenue_scale(self):
        analysis = SimpleNamespace(
            predictive_accuracy=MagicMock(
                return_value=SimpleNamespace(
                    to_dataframe=lambda: pd.DataFrame({"r_squared": [0.1]})
                )
            ),
        )
        config = PipelineConfig(schema=DataSchema(kpi_type="revenue"))
        with tempfile.TemporaryDirectory() as tmp:
            config.output_dir = Path(tmp)
            with patch("mmm_saturation.health.Analyzer", return_value=analysis):
                write_predictive_accuracy(SimpleNamespace(), config)

        analysis.predictive_accuracy.assert_called_once_with(use_kpi=False)


class ModelHealthTest(unittest.TestCase):
    def _write(self, results):
        summary = SimpleNamespace(
            results=results,
            output_model_health_card=MagicMock(),
        )
        mmm = SimpleNamespace()
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            with patch(
                "mmm_saturation.health.ModelReviewer",
                return_value=SimpleNamespace(run=MagicMock(return_value=summary)),
            ) as reviewer:
                csv_path, card_path = write_model_health(
                    mmm,
                    output_dir,
                    health_csv="model_health.csv",
                    health_card="health_card.html",
                )
            reviewer.assert_called_once_with(mmm)
            reviewer.return_value.run.assert_called_once_with()
            summary.output_model_health_card.assert_called_once_with(
                "health_card.html",
                str(output_dir),
            )
            self.assertEqual(card_path, output_dir / "health_card.html")
            return pd.read_csv(csv_path)

    def test_missing_roi_consistency_is_a_skip_row_after_convergence(self):
        frame = self._write(
            [
                ConvergenceCheckResult("CONVERGED"),
                BaselineCheckResult(),
            ]
        )

        skip = frame.loc[frame["check"].eq("ROIConsistency")]
        self.assertEqual(skip["status"].tolist(), ["SKIPPED"])
        paid = frame.loc[frame["channel"].eq("Paid")]
        self.assertEqual(paid["check"].tolist(), ["Baseline"])
        self.assertEqual(paid["spend_share"].tolist(), [0.4])

    def test_not_converged_does_not_invent_an_roi_skip_row(self):
        frame = self._write([ConvergenceCheckResult("NOT_CONVERGED")])

        self.assertNotIn("ROIConsistency", frame["check"].tolist())
        self.assertEqual(frame["check"].tolist(), ["Convergence"])


class DivergenceTest(unittest.TestCase):
    def test_counts_divergent_draws_by_chain(self):
        sample_stats = xr.Dataset(
            {
                "diverging": (
                    ("chain", "draw"),
                    [[True, False], [False, False]],
                )
            }
        )
        mmm = SimpleNamespace(inference_data=SimpleNamespace(sample_stats=sample_stats))
        with tempfile.TemporaryDirectory() as tmp:
            path = write_nuts_divergences(
                mmm,
                Path(tmp),
                filename="nuts_divergences.csv",
            )
            frame = pd.read_csv(path)

        self.assertEqual(frame["chain"].tolist(), [0, 1])
        self.assertEqual(frame["draws"].tolist(), [2, 2])
        self.assertEqual(frame["divergent_draws"].tolist(), [1, 0])
        self.assertAlmostEqual(frame.loc[0, "share"], 0.5)

    def test_missing_sample_stat_writes_one_unavailable_row(self):
        mmm = SimpleNamespace(
            inference_data=SimpleNamespace(sample_stats=xr.Dataset())
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = write_nuts_divergences(
                mmm,
                Path(tmp),
                filename="nuts_divergences.csv",
            )
            frame = pd.read_csv(path)

        self.assertEqual(len(frame), 1)
        self.assertEqual(frame.loc[0, "note"], "sample stat is unavailable")
