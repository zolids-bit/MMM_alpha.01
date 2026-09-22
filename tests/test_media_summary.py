import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import xarray as xr

from mmm_saturation.config import PipelineConfig
from mmm_saturation.media_summary import (
    extract_adstock_decay,
    extract_channel_period_summary,
    extract_hill_tables,
)


def _summary_dataset(channels, values):
    coordinates = {
        "distribution": ["prior", "posterior"],
        "channel": channels,
        "metric": ["mean", "ci_lo", "ci_hi"],
    }
    return xr.Dataset(
        {
            name: (
                ("distribution", "channel", "metric"),
                np.stack([np.asarray(data), np.asarray(data)]),
            )
            for name, data in values.items()
        },
        coords=coordinates,
    )


class MediaSummaryExportTest(unittest.TestCase):
    def setUp(self):
        self.input_data = SimpleNamespace(
            media_channel=xr.DataArray(["Paid"], dims="media_channel"),
            rf_channel=None,
            organic_media_channel=None,
            organic_rf_channel=None,
            non_media_channel=xr.DataArray(["Promo"], dims="non_media_channel"),
            get_all_channels=lambda: ["Paid", "Promo"],
        )
        self.mmm = SimpleNamespace(input_data=self.input_data)

    def test_period_summary_flattens_baseline_and_paid_metrics(self):
        all_metrics = _summary_dataset(
            ["Paid", "Promo", "All Channels"],
            {
                "incremental_outcome": [
                    [30, 27, 33],
                    [10, 8, 12],
                    [40, 36, 44],
                ],
                "pct_of_contribution": [
                    [30, 27, 33],
                    [10, 8, 12],
                    [40, 36, 44],
                ],
                "effectiveness": [
                    [3, 2.7, 3.3],
                    [2, 1.5, 2.5],
                    [2.5, 2.2, 2.8],
                ],
            },
        )
        paid_metrics = _summary_dataset(
            ["Paid", "All Channels"],
            {
                "incremental_outcome": [[30, 27, 33], [30, 27, 33]],
                "roi": [[1.5, 1.2, 1.8], [1.5, 1.2, 1.8]],
                "mroi": [[0.8, 0.6, 1.0], [np.nan, np.nan, np.nan]],
                "cpik": [[2.0, 1.7, 2.3], [2.0, 1.7, 2.3]],
            },
        )
        paid_metrics["spend"] = ("channel", [20.0, 20.0])
        paid_metrics["pct_of_spend"] = ("channel", [100.0, 100.0])
        paid_metrics["impressions"] = ("channel", [1000.0, 1000.0])
        baseline = xr.Dataset(
            {
                "baseline_outcome": (
                    ("distribution", "metric"),
                    [[60, 55, 65], [60, 55, 65]],
                )
            },
            coords={
                "distribution": ["prior", "posterior"],
                "metric": ["mean", "ci_lo", "ci_hi"],
            },
        )
        analysis = SimpleNamespace(
            summary_metrics=lambda include_non_paid_channels, **_: (
                all_metrics if include_non_paid_channels else paid_metrics
            ),
            baseline_summary_metrics=lambda **_: baseline,
        )

        with patch(
            "mmm_saturation.media_summary.analyzer.Analyzer",
            return_value=analysis,
        ):
            result = extract_channel_period_summary(self.mmm, PipelineConfig())

        self.assertEqual(result["Channel"].tolist(), ["Baseline", "Paid", "Promo"])
        self.assertEqual(result.loc[0, "Spend"], 0)
        self.assertEqual(result.loc[1, "ROI_Mean"], 1.5)
        self.assertTrue(np.isnan(result.loc[2, "ROI_Mean"]))
        self.assertEqual(result.loc[0, "Pct_of_Total_KPI"], 60)
        self.assertEqual(result.loc[1, "Pct_of_Incremental_KPI"], 100)
        self.assertTrue(np.isnan(result.loc[2, "Effectiveness_Mean"]))

    def test_adstock_decay_comes_from_analyzer(self):
        raw = pd.DataFrame(
            {
                "channel": ["Paid"],
                "time_units": [1],
                "distribution": ["posterior"],
                "ci_hi": [0.5],
                "ci_lo": [0.3],
                "mean": [0.4],
            }
        )
        decay = MagicMock(return_value=raw)
        analysis = SimpleNamespace(adstock_decay=decay)

        with patch(
            "mmm_saturation.media_summary.analyzer.Analyzer",
            return_value=analysis,
        ) as analyzer_cls:
            result = extract_adstock_decay(self.mmm, PipelineConfig(max_lag=2))

        analyzer_cls.assert_called_once_with(self.mmm)
        decay.assert_called_once_with(confidence_level=0.9)
        self.assertEqual(
            result.columns.tolist(),
            [
                "channel",
                "time_units",
                "distribution",
                "mean",
                "ci_lo",
                "ci_hi",
                "Channel_Type",
            ],
        )
        self.assertEqual(result.loc[0, "Channel_Type"], "Paid Media")
        self.assertEqual(result.loc[0, "mean"], 0.4)

    def test_hill_curve_half_saturation_and_histogram_counts(self):
        self.input_data.media = xr.DataArray(
            np.array([[[1.0], [2.0], [3.0], [4.0]]]),
            dims=("geo", "time", "media_channel"),
            coords={"media_channel": ["Paid"]},
        )
        raw = pd.DataFrame(
            {
                "channel": ["Paid", "Paid", "Paid"],
                "media_units": [2.0, np.nan, np.nan],
                "distribution": ["posterior", np.nan, np.nan],
                "mean": [0.5, np.nan, np.nan],
                "ci_lo": [0.4, np.nan, np.nan],
                "ci_hi": [0.6, np.nan, np.nan],
                "count_histogram": [np.nan, 0.25, 0.25],
                "start_interval_histogram": [np.nan, 0.0, 2.0],
                "end_interval_histogram": [np.nan, 2.0, 4.0],
            }
        )
        analysis = SimpleNamespace(hill_curves=lambda **_: raw)

        with patch(
            "mmm_saturation.media_summary.analyzer.Analyzer",
            return_value=analysis,
        ):
            curves, histogram = extract_hill_tables(self.mmm, n_bins=2)

        self.assertEqual(curves.loc[0, "Media_Units"], 2.0)
        self.assertEqual(curves.loc[0, "Hill_Mean"], 0.5)
        self.assertEqual(histogram["Count"].sum(), 4)
        self.assertAlmostEqual(histogram["Share"].sum(), 1.0)


if __name__ == "__main__":
    unittest.main()
