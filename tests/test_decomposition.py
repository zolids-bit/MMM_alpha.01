import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import xarray as xr

from mmm_saturation.decomposition import extract_historical_kpi_decomposition


class HistoricalDecompositionTest(unittest.TestCase):
    def test_extracts_baseline_and_dynamic_channels(self):
        times = ["2024-01-01", "2024-01-08"]
        channels = ["Google Ads", "Meta BM"]
        distributions = ["prior", "posterior"]
        metrics = ["mean", "median", "ci_lo", "ci_hi"]

        channel_values = np.zeros((2, 2, 2, 4))
        channel_values[1, :, :, :] = [
            [[10, 10, 8, 12], [20, 20, 17, 23]],
            [[11, 11, 9, 13], [21, 21, 18, 24]],
        ]
        channel_summary = xr.Dataset(
            {
                "incremental_outcome": (
                    ("distribution", "time", "channel", "metric"),
                    channel_values,
                )
            },
            coords={
                "distribution": distributions,
                "time": times,
                "channel": channels,
                "metric": metrics,
            },
        )

        baseline_values = np.zeros((2, 2, 4))
        baseline_values[1, :, :] = [
            [100, 100, 90, 110],
            [105, 105, 95, 115],
        ]
        baseline_summary = xr.Dataset(
            {
                "baseline_outcome": (
                    ("distribution", "time", "metric"),
                    baseline_values,
                )
            },
            coords={
                "distribution": distributions,
                "time": times,
                "metric": metrics,
            },
        )

        analysis = SimpleNamespace(
            summary_metrics=lambda **_: channel_summary,
            baseline_summary_metrics=lambda **_: baseline_summary,
        )
        input_data = SimpleNamespace(get_all_channels=lambda: channels)
        mmm = SimpleNamespace(input_data=input_data)

        with patch(
            "mmm_saturation.decomposition.analyzer.Analyzer",
            return_value=analysis,
        ):
            result = extract_historical_kpi_decomposition(mmm)

        self.assertEqual(len(result), 6)
        self.assertEqual(
            result.groupby("Date")["Component"].apply(list).iloc[0],
            ["Baseline", "Google Ads", "Meta BM"],
        )
        self.assertEqual(result.iloc[0]["Expected_KPI_Contribution_Mean"], 100)
        self.assertEqual(result.iloc[2]["Expected_KPI_Contribution_CI_Hi_90"], 23)


if __name__ == "__main__":
    unittest.main()
