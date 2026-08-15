import unittest

from mmm_saturation.config import PipelineConfig
from mmm_saturation.mock_data import generate_mock_marketing_data


class MockMarketingDataTest(unittest.TestCase):
    def test_panel_is_complete_and_realistic(self):
        config = PipelineConfig(random_seed=7)
        df = generate_mock_marketing_data(config)
        schema = config.schema

        expected_rows = len(config.mock_geos) * config.mock_n_weeks
        self.assertEqual(len(df), expected_rows)
        self.assertFalse(df.duplicated(subset=[schema.date, schema.geo]).any())
        spend_cols = list(schema.media_spend_columns)
        media_cols = list(schema.media_columns)
        self.assertTrue((df[spend_cols] >= 0).to_numpy().all())
        self.assertTrue((df[media_cols] > 0).to_numpy().any())

        # Jakarta should be the largest demand/spend market in the default cast.
        by_geo = df.groupby(schema.geo)[[schema.kpi, "google_ads_spend"]].mean()
        self.assertEqual(by_geo[schema.kpi].idxmax(), "Jakarta")
        self.assertEqual(by_geo["google_ads_spend"].idxmax(), "Jakarta")

        # Event weeks should show deeper promos than soft February weeks.
        feb = df[df[schema.date].dt.month == 2]["control_discount_rate"].mean()
        nov = df[df[schema.date].dt.month == 11]["control_discount_rate"].mean()
        self.assertGreater(nov, feb)


if __name__ == "__main__":
    unittest.main()
