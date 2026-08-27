import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from mmm_saturation.mroi import extract_channel_mroi


class ChannelMroiTest(unittest.TestCase):
    def test_extracts_posterior_mroi_by_paid_channel(self):
        draws = np.array(
            [
                [[1.0, 10.0], [2.0, 20.0]],
                [[3.0, 30.0], [4.0, 40.0]],
            ]
        )
        marginal_roi = MagicMock(return_value=draws)
        analysis = SimpleNamespace(marginal_roi=marginal_roi)
        input_data = SimpleNamespace(
            media_channel=SimpleNamespace(values=["Google Ads"]),
            rf_channel=SimpleNamespace(values=["Connected TV"]),
            get_all_paid_channels=lambda: ["Google Ads", "Connected TV"],
        )
        mmm = SimpleNamespace(input_data=input_data)

        with patch(
            "mmm_saturation.mroi.analyzer.Analyzer",
            return_value=analysis,
        ):
            result = extract_channel_mroi(mmm)

        marginal_roi.assert_called_once_with(
            incremental_increase=0.01,
            use_posterior=True,
            aggregate_geos=True,
            use_kpi=True,
        )
        self.assertEqual(
            result.columns.tolist(),
            [
                "Channel",
                "Channel_Type",
                "mROI_Mean",
                "mROI_CI_Lo_90",
                "mROI_CI_Hi_90",
            ],
        )
        self.assertEqual(
            result["Channel"].tolist(), ["Google Ads", "Connected TV"]
        )
        self.assertEqual(
            result["Channel_Type"].tolist(), ["Paid Media", "Paid RF"]
        )
        self.assertAlmostEqual(result.loc[0, "mROI_Mean"], 2.5)
        self.assertAlmostEqual(result.loc[1, "mROI_CI_Hi_90"], 38.5)

    def test_extracts_geo_level_mroi(self):
        draws = np.array(
            [
                [
                    [[1.0, 10.0], [100.0, 1000.0]],
                    [[2.0, 20.0], [200.0, 2000.0]],
                ],
                [
                    [[3.0, 30.0], [300.0, 3000.0]],
                    [[4.0, 40.0], [400.0, 4000.0]],
                ],
            ]
        )
        marginal_roi = MagicMock(return_value=draws)
        analysis = SimpleNamespace(marginal_roi=marginal_roi)
        input_data = SimpleNamespace(
            media_channel=SimpleNamespace(values=["Google Ads"]),
            rf_channel=SimpleNamespace(values=["Connected TV"]),
            get_all_paid_channels=lambda: ["Google Ads", "Connected TV"],
            geo=SimpleNamespace(values=["Jakarta", "Bali"]),
        )

        with patch(
            "mmm_saturation.mroi.analyzer.Analyzer",
            return_value=analysis,
        ):
            result = extract_channel_mroi(
                SimpleNamespace(input_data=input_data),
                aggregate_geos=False,
            )

        self.assertEqual(result.columns[0], "Geo")
        self.assertEqual(len(result), 4)
        self.assertEqual(result["Geo"].tolist(), ["Jakarta", "Jakarta", "Bali", "Bali"])
        self.assertAlmostEqual(result.loc[3, "mROI_Mean"], 2500.0)
        marginal_roi.assert_called_once_with(
            incremental_increase=0.01,
            use_posterior=True,
            aggregate_geos=False,
            use_kpi=True,
        )


if __name__ == "__main__":
    unittest.main()
