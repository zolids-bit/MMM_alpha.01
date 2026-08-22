import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import xarray as xr

from mmm_saturation.saturation import extract_saturation_response_curves


def _response_dataset(scale: float = 1.0) -> xr.Dataset:
    return xr.Dataset(
        {
            "spend": (
                ("spend_multiplier", "channel"),
                np.array([[0.0], [100.0]]) * scale,
            ),
            "incremental_outcome": (
                ("spend_multiplier", "channel", "metric"),
                np.array([[[0.0, 0.0, 0.0]], [[10.0, 8.0, 12.0]]]) * scale,
            ),
        },
        coords={
            "spend_multiplier": [0.0, 1.0],
            "channel": ["Google Ads"],
            "metric": ["mean", "ci_lo", "ci_hi"],
        },
    )


class SaturationResponseCurveTest(unittest.TestCase):
    def test_national_response_curve_keeps_existing_columns(self):
        analysis = SimpleNamespace(
            response_curves=MagicMock(return_value=_response_dataset())
        )
        mmm = SimpleNamespace(
            input_data=SimpleNamespace(geo=SimpleNamespace(values=["Jakarta", "Bali"]))
        )

        with patch(
            "meridian.analysis.analyzer.Analyzer",
            return_value=analysis,
        ):
            result = extract_saturation_response_curves(
                mmm,
                [0.0, 1.0],
            )

        self.assertNotIn("Geo", result.columns)
        self.assertEqual(len(result), 2)
        self.assertEqual(result.loc[1, "Expected_KPI_Response_P50"], 10.0)

    def test_geo_response_curve_calls_each_geo(self):
        def response_curves(**kwargs):
            scale = 1.0 if kwargs["selected_geos"] == ["Jakarta"] else 2.0
            return _response_dataset(scale)

        analysis = SimpleNamespace(response_curves=MagicMock(side_effect=response_curves))
        mmm = SimpleNamespace(
            input_data=SimpleNamespace(geo=SimpleNamespace(values=["Jakarta", "Bali"]))
        )

        with patch(
            "meridian.analysis.analyzer.Analyzer",
            return_value=analysis,
        ):
            result = extract_saturation_response_curves(
                mmm,
                [0.0, 1.0],
                aggregate_geos=False,
            )

        self.assertEqual(result.columns[0], "Geo")
        self.assertEqual(len(result), 4)
        self.assertEqual(result["Geo"].tolist(), ["Jakarta", "Jakarta", "Bali", "Bali"])
        self.assertEqual(
            [call.kwargs["selected_geos"] for call in analysis.response_curves.call_args_list],
            [["Jakarta"], ["Bali"]],
        )
        self.assertEqual(result.loc[3, "Expected_KPI_Response_P50"], 20.0)


if __name__ == "__main__":
    unittest.main()
