import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from mmm_saturation.config import (
    DataSchema,
    MediaChannel,
    NonMediaChannel,
    OrganicChannel,
    OrganicRFChannel,
    PipelineConfig,
    RFChannel,
)
from mmm_saturation.data_loader import (
    DataValidationError,
    load_meridian_input_data,
    validate_client_dataframe,
)


def _mixed_schema(**overrides) -> DataSchema:
    values = {
        "controls": (),
        "channels": (MediaChannel("Paid", "paid_media", "paid_spend"),),
        "rf_channels": (
            RFChannel("RF", "rf_reach", "rf_frequency", "rf_spend"),
        ),
        "organic_channels": (OrganicChannel("Organic", "organic_media"),),
        "organic_rf_channels": (
            OrganicRFChannel("Organic RF", "organic_reach", "organic_frequency"),
        ),
        "non_media_channels": (NonMediaChannel("Promotion", "promotion"),),
    }
    values.update(overrides)
    return DataSchema(**values)


def _mixed_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-08"],
            "geo": ["National", "National"],
            "kpi_conversions": [100, 110],
            "paid_media": [10, 20],
            "paid_spend": [5, 8],
            "rf_reach": [30, 40],
            "rf_frequency": [2, 3],
            "rf_spend": [7, 9],
            "organic_media": [50, 70],
            "organic_reach": [60, 80],
            "organic_frequency": [1, 2],
            "promotion": [0, 1],
        }
    )


class MeridianDataLoaderTest(unittest.TestCase):
    def test_real_loader_builds_mixed_family_input_data(self):
        input_data = load_meridian_input_data(
            _mixed_frame(),
            PipelineConfig(schema=_mixed_schema()),
        )

        self.assertEqual(input_data.media_channel.values.tolist(), ["Paid"])
        self.assertEqual(input_data.rf_channel.values.tolist(), ["RF"])
        self.assertEqual(
            input_data.organic_media_channel.values.tolist(),
            ["Organic"],
        )
        self.assertEqual(
            input_data.organic_rf_channel.values.tolist(),
            ["Organic RF"],
        )
        self.assertEqual(
            input_data.non_media_channel.values.tolist(),
            ["Promotion"],
        )

    def test_wires_all_channel_families_and_preserves_display_names(self):
        config = PipelineConfig(schema=_mixed_schema())
        input_data = SimpleNamespace(
            geo=SimpleNamespace(values=["National"]),
            time=SimpleNamespace(values=["2024-01-01", "2024-01-08"]),
        )

        with (
            patch("mmm_saturation.data_loader.load.CoordToColumns") as coord_cls,
            patch("mmm_saturation.data_loader.load.DataFrameDataLoader") as loader_cls,
        ):
            coord = SimpleNamespace()
            coord_cls.return_value = coord
            loader_cls.return_value.load.return_value = input_data
            result = load_meridian_input_data(_mixed_frame(), config)

        self.assertIs(result, input_data)
        coord_kwargs = coord_cls.call_args.kwargs
        self.assertEqual(coord_kwargs["media"], ["paid_media"])
        self.assertEqual(coord_kwargs["reach"], ["rf_reach"])
        self.assertEqual(coord_kwargs["frequency"], ["rf_frequency"])
        self.assertEqual(coord_kwargs["rf_spend"], ["rf_spend"])
        self.assertEqual(coord_kwargs["organic_media"], ["Organic"])
        self.assertEqual(coord_kwargs["organic_reach"], ["organic_reach"])
        self.assertEqual(coord_kwargs["non_media_treatments"], ["Promotion"])

        loader_kwargs = loader_cls.call_args.kwargs
        self.assertEqual(loader_kwargs["reach_to_channel"], {"rf_reach": "RF"})
        self.assertEqual(
            loader_kwargs["organic_reach_to_channel"],
            {"organic_reach": "Organic RF"},
        )
        self.assertIn("Organic", loader_kwargs["df"].columns)
        self.assertIn("Promotion", loader_kwargs["df"].columns)
        self.assertNotIn("organic_media", loader_kwargs["df"].columns)

    def test_rf_only_omits_paid_media_arguments(self):
        schema = _mixed_schema(
            channels=(),
            organic_channels=(),
            organic_rf_channels=(),
            non_media_channels=(),
        )
        config = PipelineConfig(schema=schema)
        frame = _mixed_frame().drop(
            columns=[
                "paid_media",
                "paid_spend",
                "organic_media",
                "organic_reach",
                "organic_frequency",
                "promotion",
            ]
        )
        input_data = SimpleNamespace(
            geo=SimpleNamespace(values=["National"]),
            time=SimpleNamespace(values=["2024-01-01", "2024-01-08"]),
        )

        with (
            patch("mmm_saturation.data_loader.load.CoordToColumns") as coord_cls,
            patch("mmm_saturation.data_loader.load.DataFrameDataLoader") as loader_cls,
        ):
            coord_cls.return_value = SimpleNamespace()
            loader_cls.return_value.load.return_value = input_data
            load_meridian_input_data(frame, config)

        self.assertIsNone(coord_cls.call_args.kwargs["media"])
        self.assertIsNone(loader_cls.call_args.kwargs["media_to_channel"])
        self.assertEqual(coord_cls.call_args.kwargs["reach"], ["rf_reach"])

    def test_revenue_per_kpi_passed_only_for_non_revenue(self):
        schema = _mixed_schema(revenue_per_kpi="value_per_kpi")
        frame = _mixed_frame()
        frame["value_per_kpi"] = [1.0, 1.2]
        input_data = SimpleNamespace(
            geo=SimpleNamespace(values=["National"]),
            time=SimpleNamespace(values=["2024-01-01", "2024-01-08"]),
        )

        with (
            patch("mmm_saturation.data_loader.load.CoordToColumns") as coord_cls,
            patch("mmm_saturation.data_loader.load.DataFrameDataLoader") as loader_cls,
        ):
            coord_cls.return_value = SimpleNamespace()
            loader_cls.return_value.load.return_value = input_data
            load_meridian_input_data(frame, PipelineConfig(schema=schema))

        self.assertEqual(
            coord_cls.call_args.kwargs["revenue_per_kpi"],
            "value_per_kpi",
        )

    def test_revenue_kpi_omits_revenue_per_kpi_argument(self):
        schema = _mixed_schema(kpi_type="revenue", revenue_per_kpi="value_per_kpi")
        frame = _mixed_frame()
        frame["value_per_kpi"] = [1.0, 1.2]
        input_data = SimpleNamespace(
            geo=SimpleNamespace(values=["National"]),
            time=SimpleNamespace(values=["2024-01-01", "2024-01-08"]),
        )

        with (
            patch("mmm_saturation.data_loader.load.CoordToColumns") as coord_cls,
            patch("mmm_saturation.data_loader.load.DataFrameDataLoader") as loader_cls,
        ):
            coord_cls.return_value = SimpleNamespace()
            loader_cls.return_value.load.return_value = input_data
            load_meridian_input_data(frame, PipelineConfig(schema=schema))

        self.assertNotIn("revenue_per_kpi", coord_cls.call_args.kwargs)

    def test_named_revenue_per_kpi_rejects_missing_column_and_nulls(self):
        schema = _mixed_schema(revenue_per_kpi="value_per_kpi")
        self.assertIn("value_per_kpi", schema.required_columns)
        with self.assertRaises(DataValidationError):
            validate_client_dataframe(
                _mixed_frame(),
                PipelineConfig(schema=schema),
            )
        frame = _mixed_frame()
        frame["value_per_kpi"] = [1.0, None]
        with self.assertRaises(DataValidationError):
            validate_client_dataframe(frame, PipelineConfig(schema=schema))

    def test_rejects_non_paid_only_and_cross_family_name_duplicates(self):
        frame = _mixed_frame()
        with self.assertRaises(DataValidationError):
            validate_client_dataframe(
                frame,
                PipelineConfig(
                    schema=_mixed_schema(channels=(), rf_channels=())
                ),
            )
        with self.assertRaises(DataValidationError):
            validate_client_dataframe(
                frame,
                PipelineConfig(
                    schema=_mixed_schema(
                        organic_channels=(
                            OrganicChannel("Paid", "organic_media"),
                        )
                    )
                ),
            )


if __name__ == "__main__":
    unittest.main()
